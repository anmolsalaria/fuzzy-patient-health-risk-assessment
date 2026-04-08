# Fuzzy Logic Patient Health Risk Assessment

A complete Mamdani fuzzy inference system for assessing patient health risk based on:
- **Age** (0–100)
- **Systolic Blood Pressure** (80–180 mmHg)
- **Blood Sugar** (70–250 mg/dL)

Output:
- **Risk Level**: Low, Moderate, High
- **Risk Score**: 0–100 (centroid defuzzification)

This project uses only fuzzy logic (no machine learning).

## Features
- Streamlit UI with sidebar sliders
- Fuzzy membership graphs for all inputs
- Rule activation table (firing strengths)
- Aggregated output and centroid defuzzification plot
- Risk gauge meter with color coding
- Final risk score and risk level with memberships
- Example patient button

## Fuzzy Configuration
Inputs
- Age:
  - Young = triangular (0, 0, 30)
  - Middle = triangular (25, 45, 60)
  - Old = triangular (55, 80, 100)
- Blood Pressure:
  - Normal = trapezoidal (80, 90, 110, 120)
  - Elevated = trapezoidal (110, 120, 135, 145)
  - High = trapezoidal (140, 150, 180, 180)
- Blood Sugar:
  - Normal = triangular (70, 90, 110)
  - Prediabetic = triangular (100, 130, 160)
  - Diabetic = triangular (150, 200, 250)

Output
- Risk:
  - Low = triangular (0, 0, 40)
  - Moderate = triangular (30, 50, 70)
  - High = triangular (60, 100, 100)

Inference
- AND = min, OR = max
- Implication = clipping (min)
- Aggregation = max
- Defuzzification = centroid

## Quickstart

1) Install dependencies (ideally in a virtual environment):
```bash
pip install -r requirements.txt
```

2) Run the app:
```bash
streamlit run app.py
```

3) Open the provided local URL in your browser and adjust sliders in the sidebar.

## Project Structure
```
.
├── app.py               # Streamlit UI
├── fuzzy_system.py      # Core fuzzy logic system (Mamdani + centroid)
├── utils.py             # Plotting utilities (memberships, defuzz, gauge)
├── requirements.txt     # Dependencies
└── README.md            # This file
```

## Notes
- The risk level is derived from the crisp score by evaluating memberships of the output fuzzy sets at the centroid and choosing the maximum.
- Colors:
  - Low: green
  - Moderate: orange
  - High: red

