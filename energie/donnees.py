"""Chargement des données, nettoyage du compteur et imputation de la température."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def charger(dossier: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (données vues par l'exploitant, vérité cachée), indexées par l'heure.

    La vérité cachée (``ground_truth.csv``) ne sert jamais à l'apprentissage :
    seulement à vérifier l'analyse des erreurs.
    """
    dossier = Path(dossier)
    lire = lambda nom: pd.read_csv(dossier / nom, parse_dates=["timestamp"], index_col="timestamp")
    return lire("building_energy.csv"), lire("ground_truth.csv")


def cible_invalide(energie: pd.Series) -> pd.Series:
    """Règle physique pour les pertes de communication du compteur.

    - une heure à 0 kWh est invalide (la charge de base ne descend jamais à zéro) ;
    - la première heure non nulle après une série de 0 contient le rattrapage cumulé :
      elle est invalide aussi.

    Les heures invalides sont exclues de l'apprentissage et de l'évaluation, sans correction.
    """
    zero = energie == 0
    rattrapage = (~zero) & zero.shift(1, fill_value=False)
    return zero | rattrapage


def imputer_veille(serie: pd.Series, n_jours: int = 3) -> pd.Series:
    """Comble les trous par la valeur de la même heure la veille (causal).

    Répété jusqu'à ``n_jours`` fois si la coupure dépasse 24 h, puis dernière valeur connue.
    """
    s = serie.copy()
    for _ in range(n_jours):
        s = s.fillna(s.shift(24))
    return s.ffill()


def imputer_interpolation(serie: pd.Series) -> pd.Series:
    """Interpolation linéaire dans le temps (non causale : utilise la valeur après la coupure)."""
    return serie.interpolate(method="time")
