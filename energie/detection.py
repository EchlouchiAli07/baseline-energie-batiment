"""Détection de dérives à partir des résidus (réel − prédit) du modèle de référence."""

from __future__ import annotations

import numpy as np
import pandas as pd

HEURES_NUIT = 5   # le talon de nuit est mesuré de 0 h à 5 h


def indicateurs(residus: pd.Series) -> pd.DataFrame:
    """Écart journalier (somme sur la journée) et écart de talon de nuit (moyenne 0 h-5 h)."""
    nuit = residus[residus.index.hour <= HEURES_NUIT]
    return pd.DataFrame({"jour": residus.resample("D").sum(), "nuit": nuit.resample("D").mean()})


def sigma_robuste(x: pd.Series) -> float:
    """Écart-type robuste : MAD × 1,4826 (insensible à quelques journées atypiques)."""
    x = x.dropna()
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def calibrer_seuils(residus_validation: pd.Series, k: float = 3.0) -> dict:
    """Seuils = k écarts-types robustes des indicateurs, calculés sur une période de validation."""
    ind = indicateurs(residus_validation)
    return {c: k * sigma_robuste(ind[c]) for c in ["jour", "nuit"]}


def persistant(depasse: pd.Series) -> pd.Series:
    """Règle **causale** : alerte le jour J si le seuil est dépassé le jour J **et** le jour J−1.

    L'alerte est donc levée à la fin du 2e jour consécutif de dépassement : elle n'utilise
    jamais l'information du lendemain et peut tourner en temps réel.
    """
    return depasse & depasse.shift(1, fill_value=False)


def alertes(residus: pd.Series, seuils: dict) -> pd.DataFrame:
    """Alertes journalières par indicateur, et ``une_alerte`` si l'un des deux est en alerte."""
    ind = indicateurs(residus)
    a = pd.DataFrame({c: persistant(ind[c] > seuils[c]) for c in ["jour", "nuit"]})
    a["une_alerte"] = a.any(axis=1)
    return a


def scores_standardises(residus: pd.Series, sigmas: dict) -> pd.DataFrame:
    """Indicateurs journaliers divisés par leur écart-type robuste de validation (scores « z »)."""
    ind = indicateurs(residus)
    return pd.DataFrame({c: ind[c] / sigmas[c] for c in ["jour", "nuit"]})


def regle_seuil(z: pd.Series, seuil: float = 3.0, avec_persistance: bool = True) -> pd.Series:
    """Règle de seuil sur un score z, avec ou sans la persistance causale de deux jours."""
    depasse = z.fillna(0) > seuil
    return persistant(depasse) if avec_persistance else depasse


def cusum(z: pd.Series, k: float = 0.5, h: float = 5.0) -> pd.Series:
    """Carte CUSUM unilatérale (dérive vers le haut) sur un score z journalier.

    S_t = max(0, S_{t-1} + z_t − k) ; alerte quand S_t > h, puis remise à zéro
    (après une alerte, l'exploitant intervient). k ≈ moitié du décalage à détecter,
    en écarts-types : la CUSUM accumule les petits écarts persistants.
    """
    s, alertes_ = 0.0, []
    for v in z.fillna(0).to_numpy():
        s = max(0.0, s + v - k)
        alerte = s > h
        alertes_.append(alerte)
        if alerte:
            s = 0.0
    return pd.Series(alertes_, index=z.index)


def ewma(z: pd.Series, lam: float = 0.3, L: float = 3.0) -> pd.Series:
    """Carte EWMA : moyenne exponentielle des scores z, alerte au-delà de L écarts-types de la carte.

    Remise à zéro après une alerte, comme pour la CUSUM.
    """
    limite = L * np.sqrt(lam / (2 - lam))
    e, alertes_ = 0.0, []
    for v in z.fillna(0).to_numpy():
        e = lam * v + (1 - lam) * e
        alerte = e > limite
        alertes_.append(alerte)
        if alerte:
            e = 0.0
    return pd.Series(alertes_, index=z.index)
