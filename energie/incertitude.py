"""Intervalles de prédiction : prédiction conforme (simple, par régime, adaptative en ligne)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_conforme(scores, alpha: float) -> float:
    """Quantile conforme : le ⌈(n+1)(1−α)⌉-ième plus petit score de calibration."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    rang = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(scores[rang - 1])


def conforme_par_groupe(residus_calib: pd.Series, groupes_calib: pd.Series, groupes: pd.Series,
                        alpha: float = 0.1) -> pd.Series:
    """Demi-largeur d'intervalle par groupe (« conforme de Mondrian »).

    Avec un seul groupe, c'est la prédiction conforme simple : prédiction ± quantile des |résidus|.
    """
    q = {g: quantile_conforme(np.abs(residus_calib[groupes_calib == g]), alpha) for g in np.unique(groupes_calib)}
    return groupes.map(q).astype(float)


def conforme_adaptatif(residus: pd.Series, residus_calib: pd.Series, groupes_calib: pd.Series,
                       groupes: pd.Series, alpha: float = 0.1, gamma: float = 0.005) -> pd.Series:
    """Prédiction conforme adaptative en ligne (ACI, Gibbs et Candès, 2021).

    Heure après heure, le niveau α_t est corrigé selon l'erreur de couverture qui vient d'être
    observée : α_{t+1} = α_t + γ (α − erreur_t). Si les intervalles ratent trop souvent
    (par exemple en été, plus incertain que la période de calibration), ils s'élargissent.
    Seul le passé est utilisé : la demi-largeur de l'heure t est fixée avant d'observer y_t.
    """
    calib = {g: np.abs(residus_calib[groupes_calib == g]).to_numpy() for g in np.unique(groupes_calib)}
    a, largeurs = alpha, []
    for r, g in zip(residus.to_numpy(), groupes.to_numpy()):
        niveau = min(max(a, 1e-4), 0.999)
        w = quantile_conforme(calib[g], niveau)
        largeurs.append(w)
        a += gamma * (alpha - float(abs(r) > w))
    return pd.Series(largeurs, index=residus.index)


def bilan_intervalles(y: pd.Series, bas, haut, groupes: pd.Series | None = None) -> dict:
    """Couverture (part des heures dans l'intervalle) et largeur moyenne, au total et par groupe."""
    bas, haut = pd.Series(bas, index=y.index), pd.Series(haut, index=y.index)
    dedans = (y >= bas) & (y <= haut)
    bilan = {"couverture": dedans.mean(), "largeur moyenne (kWh)": (haut - bas).mean(),
             "couverture du pire mois": dedans.groupby(y.index.month).mean().min()}
    if groupes is not None:
        for g, nom in [(1, "jour (CVC occupé)"), (0, "nuit et week-end")]:
            bilan[f"couverture {nom}"] = dedans[groupes == g].mean()
    return bilan
