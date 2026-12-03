"""Modèles du notebook principal : deux références simples et un gradient boosting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


class ProfilMoyen:
    """Référence naïve : moyenne historique de la cible pour chaque couple (type de jour, heure)."""

    def fit(self, X, y):
        self.table_ = y.groupby([X["type_jour"], X["heure"]]).mean()
        self.global_ = y.mean()
        return self

    def predict(self, X):
        cle = pd.MultiIndex.from_arrays([X["type_jour"], X["heure"]])
        return self.table_.reindex(cle).fillna(self.global_).to_numpy()


def estimer_points_equilibre(y: pd.Series, temp: pd.Series) -> tuple[float, float]:
    """Températures d'équilibre chauffage / climatisation, par recherche sur grille.

    Jours ouvrés lun-jeu : kWh/jour ~ degrés-jours de chauffage + degrés-jours de froid.
    """
    j = pd.DataFrame({"y": y, "t": temp}).resample("D").agg({"y": "sum", "t": "mean"})
    j = j[(j.index.day_of_week <= 3)].dropna()
    meilleur = None
    for tc in np.arange(10, 20.5, 0.5):
        for tf in np.arange(16, 27.5, 0.5):
            if tf <= tc:
                continue
            A = np.column_stack([np.ones(len(j)), np.clip(tc - j["t"], 0, None), np.clip(j["t"] - tf, 0, None)])
            coef, *_ = np.linalg.lstsq(A, j["y"], rcond=None)
            sse = np.sum((j["y"] - A @ coef) ** 2)
            if meilleur is None or sse < meilleur[0]:
                meilleur = (sse, tc, tf)
    return float(meilleur[1]), float(meilleur[2])


def variables_lineaires(X: pd.DataFrame, t_chauff: float, t_clim: float, capacite: float) -> pd.DataFrame:
    """Variables de la régression degrés-heures : profil (type de jour × heure) + degrés-heures."""
    taux_occ = X["occupancy"] / capacite
    dhc = np.clip(t_chauff - X["temp_moy_6h"], 0, None)
    dhf = np.clip(X["temp_moy_6h"] - t_clim, 0, None)
    profil = pd.get_dummies(X["type_jour"].astype(str) + "_" + X["heure"].astype(str), dtype=float)
    profil = profil.reindex(columns=[f"{t}_{h}" for t in range(5) for h in range(24)], fill_value=0.0)
    num = pd.DataFrame({
        "dhc": dhc, "dhf": dhf, "dhc_x_occ": dhc * taux_occ, "dhf_x_occ": dhf * taux_occ,
        "occupancy": X["occupancy"], "irradiance": X["irradiance"],
    }, index=X.index)
    return pd.concat([num, profil], axis=1)


def ridge(alpha: float = 1.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def gbm(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, max_iter=300):
    """Gradient boosting d'histogrammes, sans arrêt précoce (qui tirerait une validation au hasard)."""
    return HistGradientBoostingRegressor(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
        max_iter=max_iter, early_stopping=False, categorical_features=["type_jour"], random_state=SEED)
