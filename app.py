import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from fuzzy_system import FuzzyHealthRiskSystem
from utils import plot_input_memberships, plot_output_aggregated, draw_risk_gauge


st.set_page_config(
    page_title="Fuzzy Logic Patient Health Risk Assessment",
    page_icon="🩺",
    layout="wide",
)

# Title
st.title("Fuzzy Logic Patient Health Risk Assessment")
st.caption("Mamdani inference with centroid defuzzification. No machine learning used.")

# Instantiate system (singleton)
@st.cache_resource
def get_system():
    return FuzzyHealthRiskSystem()


system = get_system()
universes = system.get_universes_and_mfs()

# Sidebar inputs
with st.sidebar:
    st.header("Inputs")
    st.write("Adjust sliders or use the example button.")
    example = st.button("Load Example Patient", type="secondary")

    if "age" not in st.session_state:
        st.session_state.age = 35.0
        st.session_state.bp = 130.0
        st.session_state.sugar = 150.0

    if example:
        # Example values: moderate-to-high risk scenario
        st.session_state.age = 68.0
        st.session_state.bp = 155.0
        st.session_state.sugar = 195.0

    age = st.slider("Age (years)", min_value=0, max_value=100, value=int(st.session_state.age), step=1)
    bp = st.slider("Systolic BP (mmHg)", min_value=80, max_value=180, value=int(st.session_state.bp), step=1)
    sugar = st.slider("Blood Sugar (mg/dL)", min_value=70, max_value=250, value=int(st.session_state.sugar), step=1)

    st.session_state.age = float(age)
    st.session_state.bp = float(bp)
    st.session_state.sugar = float(sugar)

# Inference
result = system.infer(st.session_state.age, st.session_state.bp, st.session_state.sugar)
risk_score = result["risk_score"]
risk_level = result["risk_level"]
rule_activations = result["rule_activations"]
aggregated = result["aggregated"]
out_mems = result["output_memberships_at_score"]
input_degrees = result["input_degrees"]

# Top KPIs
def level_badge(level: str) -> str:
    if level == "Low":
        return f":green[LOW RISK]"
    if level == "Moderate":
        return f":orange[MODERATE RISK]"
    return f":red[HIGH RISK]"

col1, col2, col3, col4 = st.columns([1, 1, 1, 2])
with col1:
    st.metric("Risk Score", f"{risk_score:.1f}")
with col2:
    st.metric("Risk Level", level_badge(risk_level))
with col3:
    st.metric("Low μ", f"{out_mems['Low']:.3f}")
with col4:
    st.metric("Moderate μ / High μ", f"{out_mems['Moderate']:.3f} / {out_mems['High']:.3f}")

st.divider()

# Membership graphs (inputs)
age_universe, age_mfs = universes["age"]
bp_universe, bp_mfs = universes["bp"]
sugar_universe, sugar_mfs = universes["sugar"]
risk_universe, risk_mfs = universes["risk"]

st.subheader("Input Membership Functions")
ic1, ic2, ic3 = st.columns(3)
with ic1:
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    plot_input_memberships(ax, age_universe, age_mfs, st.session_state.age, "Age")
    st.pyplot(fig, use_container_width=True)
with ic2:
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    plot_input_memberships(ax, bp_universe, bp_mfs, st.session_state.bp, "Systolic Blood Pressure")
    st.pyplot(fig, use_container_width=True)
with ic3:
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    plot_input_memberships(ax, sugar_universe, sugar_mfs, st.session_state.sugar, "Blood Sugar")
    st.pyplot(fig, use_container_width=True)

st.subheader("Rule Firing Strengths")
df_rules = pd.DataFrame(
    [
        {
            "Rule": f"R{r['rule_index']}",
            "Antecedents": " AND ".join(r["antecedents"]),
            "Consequent": r["consequent"],
            "Activation (α)": r["activation"],
        }
        for r in rule_activations
    ]
)
st.dataframe(df_rules.style.format({"Activation (α)": "{:.3f}"}), use_container_width=True, hide_index=True)

st.subheader("Output: Aggregation and Defuzzification")
oc1, oc2 = st.columns([2, 1])
with oc1:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    plot_output_aggregated(ax, risk_universe, risk_mfs, aggregated, risk_score)
    st.pyplot(fig, use_container_width=True)
with oc2:
    fig, ax = plt.subplots(figsize=(4, 3.6))
    draw_risk_gauge(ax, risk_score)
    st.pyplot(fig, use_container_width=True)

st.subheader("Output Explanation")
st.markdown(
    """
    - The system uses fuzzy sets for inputs (Age, BP, Sugar) and output (Risk).
    - Rules are evaluated with AND = min and OR = max. Each fired rule clips the output MF (Mamdani implication).
    - Aggregation across all rules uses max.
    - The final crisp score is obtained using centroid defuzzification.
    """
)

with st.expander("View Input Membership Degrees"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.write("Age μ")
        st.json({k: f"{v:.3f}" for k, v in input_degrees["Age"].items()})
    with c2:
        st.write("BP μ")
        st.json({k: f"{v:.3f}" for k, v in input_degrees["BP"].items()})
    with c3:
        st.write("Sugar μ")
        st.json({k: f"{v:.3f}" for k, v in input_degrees["Sugar"].items()})

st.caption("Built with numpy, matplotlib, scikit-fuzzy, and Streamlit.")

