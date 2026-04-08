import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple


def plot_input_memberships(ax: plt.Axes, universe: np.ndarray, mfs: Dict[str, np.ndarray], value: float, title: str) -> None:
    """Plot input membership functions with a vertical line at the input value."""
    colors = {"Young": "#2ca02c", "Middle": "#ff7f0e", "Old": "#d62728",
              "Normal": "#2ca02c", "Elevated": "#ff7f0e", "High": "#d62728",
              "Prediabetic": "#ff7f0e", "Diabetic": "#d62728"}
    for name, mf in mfs.items():
        ax.plot(universe, mf, label=name, linewidth=2, color=colors.get(name, None))
    ax.axvline(value, color="#1f77b4", linestyle="--", linewidth=2, alpha=0.8)
    ax.set_title(title)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(np.min(universe), np.max(universe))
    ax.set_xlabel("Value")
    ax.set_ylabel("Membership")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", frameon=False, ncol=3 if len(mfs) > 3 else 1)


def plot_output_aggregated(ax: plt.Axes, universe: np.ndarray, mfs: Dict[str, np.ndarray], aggregated: np.ndarray, crisp_value: float) -> None:
    """Plot output MFs with aggregated result shaded and centroid line."""
    colors = {"Low": "#2ca02c", "Moderate": "#ff7f0e", "High": "#d62728"}
    for name, mf in mfs.items():
        ax.plot(universe, mf, label=name, linewidth=2, color=colors.get(name, None))
    ax.fill_between(universe, 0, aggregated, color="#1f77b4", alpha=0.25, label="Aggregated")
    ax.axvline(crisp_value, color="#1f77b4", linestyle="--", linewidth=2, label=f"Centroid = {crisp_value:.1f}")
    ax.set_title("Defuzzification (Centroid) and Aggregated Output")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(np.min(universe), np.max(universe))
    ax.set_xlabel("Risk Score")
    ax.set_ylabel("Membership")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", frameon=False)


def draw_risk_gauge(ax: plt.Axes, score: float) -> None:
    """
    Draw a semicircular gauge (0-100) with colored risk zones:
    - Low (0-40) green
    - Moderate (30-70) orange
    - High (60-100) red
    Needle points to the score.
    """
    # Basic semicircle
    ax.set_aspect("equal")
    ax.axis("off")

    # Helper to draw colored arc sectors
    def arc(theta_start: float, theta_end: float, radius: float, color: str, lw: float = 20.0):
        theta = np.linspace(np.radians(theta_start), np.radians(theta_end), 200)
        x = radius * np.cos(theta)
        y = radius * np.sin(theta)
        ax.plot(x, y, color=color, linewidth=lw, solid_capstyle="butt")

    # Map score [0,100] to angle [180,0] (left to right)
    def score_to_angle(s: float) -> float:
        s_clamped = max(0.0, min(100.0, s))
        return 180.0 - (s_clamped * 1.8)

    # Colored zones with slight overlaps
    arc(180, score_to_angle(40), 1.0, "#2ca02c", lw=18)  # Green 0-40
    arc(score_to_angle(30), score_to_angle(70), 1.0, "#ff7f0e", lw=18)  # Orange 30-70
    arc(score_to_angle(60), 0, 1.0, "#d62728", lw=18)  # Red 60-100

    # Ticks and labels
    for t, label in zip([0, 20, 40, 60, 80, 100], ["0", "20", "40", "60", "80", "100"]):
        ang = score_to_angle(t)
        rad = np.radians(ang)
        x0, y0 = 0.9 * np.cos(rad), 0.9 * np.sin(rad)
        x1, y1 = 1.05 * np.cos(rad), 1.05 * np.sin(rad)
        ax.plot([x0, x1], [y0, y1], color="#444", linewidth=2)
        xl, yl = 1.15 * np.cos(rad), 1.15 * np.sin(rad)
        ax.text(xl, yl, label, ha="center", va="center", fontsize=10, color="#444")

    # Needle
    ang_score = score_to_angle(score)
    rad_score = np.radians(ang_score)
    x_end, y_end = 0.85 * np.cos(rad_score), 0.85 * np.sin(rad_score)
    ax.plot([0, x_end], [0, y_end], color="#1f77b4", linewidth=4)
    ax.add_patch(plt.Circle((0, 0), 0.03, color="#1f77b4"))

    # Title centered below
    ax.text(0, -0.25, f"Risk Score: {score:.1f}", ha="center", va="center", fontsize=12, fontweight="bold")


def format_rule_activation(idx: int, antecedents: Tuple[str, ...], consequent: str, activation: float) -> str:
    """Utility to format a human-readable rule firing string."""
    ant_str = " AND ".join(antecedents)
    return f"R{idx}: IF {ant_str} THEN {consequent} (α = {activation:.3f})"

