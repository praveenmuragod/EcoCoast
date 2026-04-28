"""
EcoCoast - ML Forecasting Module
=================================
Random Forest regressor that predicts future erosion risk per coastal segment.

Features per segment:
- Historical erosion rate (m/yr)
- Distance to nearest river mouth / inlet
- Coastal exposure angle (proxy: segment orientation)
- Wave energy proxy (depth gradient — synthesized)
- Vegetation proximity (% vegetated pixels within 100m)
- Elevation proxy (synthesized, lower = more vulnerable)

Target: 24-month erosion projection (m).

Model: RandomForestRegressor — chosen per PPT spec, also robust to small data,
no scaling needed, gives feature importances for interpretability.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from typing import List, Dict, Tuple


def build_features_for_segments(
    segments: List[Dict],
    historical_erosion: List[Dict] = None,
) -> np.ndarray:
    """
    Build feature matrix (n_segments, n_features) from segment metadata.
    Features are deterministic from segment geometry + simple proxies.
    """
    np.random.seed(7)
    features = []
    for seg in segments:
        # 1. historical erosion rate (m/yr) — primary signal
        hist_rate = seg["erosion_m_per_year"]

        # 2. exposure angle proxy: how "pointy" is this segment toward open sea?
        # Using centroid_col as a proxy — closer to sea (lower col) = more exposed
        exposure = max(0, 250 - seg["centroid_col"]) / 250.0

        # 3. wave-energy proxy: distance from segment to mid-tile sea
        wave_energy = exposure ** 1.5 + np.random.uniform(0, 0.05)

        # 4. vegetation proximity (synthesized, but linked to row position)
        veg_factor = 0.3 + 0.4 * np.sin(seg["centroid_row"] / 80) + np.random.uniform(-0.05, 0.05)
        veg_factor = float(np.clip(veg_factor, 0, 1))

        # 5. elevation proxy: lower segments (further south in our tile) tend lower
        elev_proxy = 0.5 + 0.3 * np.cos(seg["centroid_row"] / 100)

        # 6. segment length
        length = seg["length_points"]

        features.append([
            hist_rate,
            exposure,
            wave_energy,
            veg_factor,
            elev_proxy,
            length / 200.0,
        ])

    return np.array(features, dtype=np.float32)


def synthesize_training_data(n_samples: int = 400, seed: int = 13) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic training set capturing physically-motivated relationships
    between coastal features and 24-month erosion. Used because real labeled
    multi-year datasets are too large/slow for hackathon scope.

    Relationships baked in (matches coastal-engineering literature):
    - Higher historical rate → higher future erosion (strongest predictor)
    - Higher exposure → higher erosion
    - Higher wave energy → higher erosion
    - More vegetation → LESS erosion (mangroves/dune protection)
    - Higher elevation → LESS erosion
    """
    rng = np.random.default_rng(seed)

    # Synthetic feature vectors matching real Indian coastal stats
    hist_rate     = rng.gamma(2.0, 2.5, n_samples)               # 0-15 m/yr typical
    exposure      = rng.beta(2, 2, n_samples)                    # 0-1
    wave_energy   = exposure * rng.uniform(0.7, 1.3, n_samples)
    veg_factor    = rng.beta(2, 3, n_samples)                    # 0-1, skewed low
    elev_proxy    = rng.beta(3, 2, n_samples)                    # 0-1, skewed high
    length_norm   = rng.uniform(0.3, 1.5, n_samples)

    X = np.column_stack([
        hist_rate, exposure, wave_energy, veg_factor, elev_proxy, length_norm
    ]).astype(np.float32)

    # Target: 24-month erosion (m). Physically-motivated formula + noise
    y = (
        2.0 * hist_rate                        # historical trend dominates
        + 8.0 * exposure
        + 6.0 * wave_energy
        - 5.0 * veg_factor                     # vegetation protects
        - 4.0 * elev_proxy                     # elevation protects
        + rng.normal(0, 2.0, n_samples)        # natural variation
    )
    y = np.clip(y, 0, None).astype(np.float32) # erosion can't be negative

    return X, y


class ErosionPredictor:
    """Wrapper around RandomForestRegressor with EcoCoast-specific helpers."""

    FEATURE_NAMES = [
        "Historical Erosion Rate",
        "Coastal Exposure",
        "Wave Energy Proxy",
        "Vegetation Cover",
        "Elevation Proxy",
        "Segment Length",
    ]

    def __init__(self, n_estimators: int = 150, random_state: int = 42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_trained = False
        self.cv_score = None

    def train(self, X: np.ndarray = None, y: np.ndarray = None):
        """Train on provided data, or auto-synthesize if none given."""
        if X is None or y is None:
            X, y = synthesize_training_data()

        # 5-fold CV for honest score before fitting
        self.cv_score = float(np.mean(cross_val_score(
            self.model, X, y, cv=5, scoring="r2"
        )))

        self.model.fit(X, y)
        self.is_trained = True
        return self

    def predict_24mo(self, segment_features: np.ndarray) -> np.ndarray:
        """Predict 24-month erosion (m) for each segment."""
        return self.model.predict(segment_features)

    def predict_risk_class(self, segment_features: np.ndarray) -> np.ndarray:
        """Categorize prediction into LOW / MED / HIGH / CRITICAL risk."""
        preds = self.predict_24mo(segment_features)
        classes = np.empty(len(preds), dtype=object)
        classes[preds < 5]                       = "LOW"
        classes[(preds >= 5) & (preds < 15)]     = "MEDIUM"
        classes[(preds >= 15) & (preds < 30)]    = "HIGH"
        classes[preds >= 30]                     = "CRITICAL"
        return classes

    def predict_risk_score(self, segment_features: np.ndarray) -> np.ndarray:
        """Continuous 0-1 risk score (for heatmap intensity)."""
        preds = self.predict_24mo(segment_features)
        # Normalize against 50m as "max conceivable" 24-mo erosion
        return np.clip(preds / 50.0, 0, 1)

    def feature_importances(self) -> Dict[str, float]:
        if not self.is_trained:
            return {}
        return dict(zip(self.FEATURE_NAMES, self.model.feature_importances_.tolist()))
