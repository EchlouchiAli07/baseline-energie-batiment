"""Explication du modèle hybride : décomposition exacte de chaque prédiction en contributions.

- partie physique (régression linéaire standardisée) : contribution exacte coef × (x − moyenne) ;
- correctif LightGBM : valeurs SHAP exactes, calculées par l'algorithme TreeSHAP de LightGBM
  (``pred_contrib=True``, le même algorithme que la bibliothèque ``shap``).

La somme des contributions plus la valeur de base redonne exactement la prédiction.
"""

from __future__ import annotations

import pandas as pd

from .avances import variables_physiques

GROUPES_PHYSIQUE = {
    "chauffage": ["dhc", "dhc_x_prog"],
    "climatisation": ["dhf", "dhf2", "dhf_x_prog", "dhf2_x_prog"],
    "occupation": ["occupancy"],
    "rayonnement": ["irradiance", "irradiance_x_prog"],
}
GROUPES_CORRECTIF = {
    "température": ["temp", "temp_moy_6h", "temp_moy_24h", "temp_inertie", "dhc", "dhf", "dhf2", "temp_manquante"],
    "occupation": ["occupancy"],
    "rayonnement": ["irradiance"],
    "calendrier et programmation": ["heure", "type_jour", "programme_cvc"],
}


def contributions(hybride, Z: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Renvoie (contributions de la partie physique, valeurs SHAP du correctif, valeur de base)."""
    P = variables_physiques(Z)
    scaler, ridge = hybride.physique_[0], hybride.physique_[-1]
    phys = (P - scaler.mean_) / scaler.scale_ * ridge.coef_
    shap = hybride.correctif_.predict(Z[hybride.cols_residu], pred_contrib=True)
    corr = pd.DataFrame(shap[:, :-1], columns=hybride.cols_residu, index=Z.index)
    base = float(ridge.intercept_ + shap[0, -1])
    return phys, corr, base


def contributions_groupees(hybride, Z: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Contributions regroupées par grande cause, physique et correctif séparés."""
    phys, corr, base = contributions(hybride, Z)
    profil = [c for c in phys.columns if c.split("_")[0].isdigit()]
    g = {f"{nom} (physique)": phys[cols].sum(axis=1) for nom, cols in GROUPES_PHYSIQUE.items()}
    g["profil horaire (physique)"] = phys[profil].sum(axis=1)
    g.update({f"{nom} (correctif)": corr[cols].sum(axis=1) for nom, cols in GROUPES_CORRECTIF.items()})
    return pd.DataFrame(g), base
