import numpy as np
import skfuzzy as fuzz
from typing import Dict, List, Tuple


class FuzzyHealthRiskSystem:
    """
    Fuzzy Logic Based Patient Health Risk Assessment System
    - Inputs: Age (0–100), Systolic BP (80–180), Blood Sugar (70–250)
    - Output: Risk (0–100)
    - Inference: Mamdani (AND=min, OR=max), Aggregation=max, Defuzzification=centroid
    """

    def __init__(self) -> None:
        # Universes
        self.age_universe = np.linspace(0, 100, 1001)
        self.bp_universe = np.linspace(80, 180, 1001)
        self.sugar_universe = np.linspace(70, 250, 1001)
        self.risk_universe = np.linspace(0, 100, 1001)

        # Input MFs
        self.age_mfs = {
            "Young": fuzz.trimf(self.age_universe, [0, 0, 30]),
            "Middle": fuzz.trimf(self.age_universe, [25, 45, 60]),
            "Old": fuzz.trimf(self.age_universe, [55, 80, 100]),
        }
        self.bp_mfs = {
            "Normal": fuzz.trapmf(self.bp_universe, [80, 90, 110, 120]),
            "Elevated": fuzz.trapmf(self.bp_universe, [110, 120, 135, 145]),
            "High": fuzz.trapmf(self.bp_universe, [140, 150, 180, 180]),
        }
        self.sugar_mfs = {
            "Normal": fuzz.trimf(self.sugar_universe, [70, 90, 110]),
            "Prediabetic": fuzz.trimf(self.sugar_universe, [100, 130, 160]),
            "Diabetic": fuzz.trimf(self.sugar_universe, [150, 200, 250]),
        }

        # Output MFs
        self.risk_mfs = {
            "Low": fuzz.trimf(self.risk_universe, [0, 0, 40]),
            "Moderate": fuzz.trimf(self.risk_universe, [30, 50, 70]),
            "High": fuzz.trimf(self.risk_universe, [60, 100, 100]),
        }

        # Rule base specification for reference and reporting
        self.rules_spec: List[Tuple[str, List[str]]] = [
            ("Low", ["Young", "BP:Normal", "Sugar:Normal"]),
            ("Low", ["Young", "BP:Normal"]),
            ("Low", ["BP:Normal", "Sugar:Normal"]),
            ("Low", ["Middle", "BP:Normal", "Sugar:Normal"]),
            ("Moderate", ["Middle", "BP:Elevated"]),
            ("Moderate", ["BP:Elevated", "Sugar:Prediabetic"]),
            ("Moderate", ["Young", "Sugar:Prediabetic"]),
            ("Moderate", ["Middle", "Sugar:Prediabetic"]),
            ("Moderate", ["Old", "BP:Normal"]),
            ("High", ["Old", "BP:High"]),
            ("High", ["Sugar:Diabetic"]),
            ("High", ["BP:High", "Sugar:Diabetic"]),
            ("High", ["Old", "Sugar:Diabetic"]),
            ("High", ["Old", "BP:Elevated", "Sugar:Prediabetic"]),
            ("High", ["BP:High"]),
        ]

    def _interp_membership(self, universe: np.ndarray, mf: np.ndarray, x: float) -> float:
        """Interpolate membership degree for scalar x on a discrete MF."""
        return float(np.interp(x, universe, mf))

    def fuzzify(self, age: float, bp: float, sugar: float) -> Dict[str, Dict[str, float]]:
        """Compute membership degrees for all input linguistic terms."""
        age_deg = {k: self._interp_membership(self.age_universe, v, age) for k, v in self.age_mfs.items()}
        bp_deg = {k: self._interp_membership(self.bp_universe, v, bp) for k, v in self.bp_mfs.items()}
        sugar_deg = {k: self._interp_membership(self.sugar_universe, v, sugar) for k, v in self.sugar_mfs.items()}
        return {"Age": age_deg, "BP": bp_deg, "Sugar": sugar_deg}

    def _antecedent_degree(self, antecedents: List[str], degrees: Dict[str, Dict[str, float]]) -> float:
        """Compute AND=min across present antecedent terms."""
        vals: List[float] = []
        for ant in antecedents:
            if ant in degrees["Age"]:
                vals.append(degrees["Age"][ant])
            elif ant.startswith("BP:"):
                term = ant.split(":", 1)[1]
                vals.append(degrees["BP"][term])
            elif ant.startswith("Sugar:"):
                term = ant.split(":", 1)[1]
                vals.append(degrees["Sugar"][term])
            else:
                # If shorthand like "Young"/"Middle"/"Old" for age was used already handled above
                pass
        if not vals:
            return 0.0
        return float(np.min(vals))

    def infer(self, age: float, bp: float, sugar: float) -> Dict[str, object]:
        """
        Execute Mamdani inference and centroid defuzzification.
        Returns a dictionary with:
          - risk_score (float)
          - risk_level (str)
          - rule_activations (List[Dict])
          - aggregated (np.ndarray) over risk_universe
          - output_memberships_at_score (Dict[str, float])
          - input_degrees (Dict) of fuzzified inputs
        """
        # Fuzzification
        input_degrees = self.fuzzify(age, bp, sugar)

        # Rule evaluation (AND=min), implication via clipping (min with output MF)
        clipped_segments: List[np.ndarray] = []
        rule_activations: List[Dict[str, object]] = []
        for idx, (consequent, antecedents) in enumerate(self.rules_spec, start=1):
            activation = self._antecedent_degree(antecedents, input_degrees)
            rule_activations.append(
                {
                    "rule_index": idx,
                    "consequent": consequent,
                    "antecedents": antecedents,
                    "activation": activation,
                }
            )
            if activation > 0.0:
                mf_out = self.risk_mfs[consequent]
                clipped = np.fmin(activation, mf_out)
                clipped_segments.append(clipped)

        # Aggregation (OR=max across all clipped outputs)
        if clipped_segments:
            aggregated = np.fmax.reduce(clipped_segments)
        else:
            aggregated = np.zeros_like(self.risk_universe)

        # Defuzzification (centroid)
        if np.sum(aggregated) == 0.0:
            # No activation -> neutral score (define as 0)
            risk_score = 0.0
        else:
            risk_score = float(fuzz.defuzz(self.risk_universe, aggregated, "centroid"))

        # Determine risk level by evaluating membership at crisp score
        low_at = self._interp_membership(self.risk_universe, self.risk_mfs["Low"], risk_score)
        mod_at = self._interp_membership(self.risk_universe, self.risk_mfs["Moderate"], risk_score)
        high_at = self._interp_membership(self.risk_universe, self.risk_mfs["High"], risk_score)
        memberships_at_score = {"Low": low_at, "Moderate": mod_at, "High": high_at}
        risk_level = max(memberships_at_score.items(), key=lambda kv: kv[1])[0]

        return {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "rule_activations": rule_activations,
            "aggregated": aggregated,
            "output_memberships_at_score": memberships_at_score,
            "input_degrees": input_degrees,
        }

    def get_universes_and_mfs(self):
        """Helper for plotting: returns universes and membership dicts."""
        return {
            "age": (self.age_universe, self.age_mfs),
            "bp": (self.bp_universe, self.bp_mfs),
            "sugar": (self.sugar_universe, self.sugar_mfs),
            "risk": (self.risk_universe, self.risk_mfs),
        }

