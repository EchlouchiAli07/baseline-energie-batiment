"""Métriques, découpage chronologique, validation croisée temporelle et bootstrap par jours."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

# Découpage : 18 mois d'apprentissage, 6 mois de test utilisés une seule fois
FIN_APPRENTISSAGE = "2025-06-30 23:00"
DEBUT_TEST = "2025-07-01"
# Plis à fenêtre croissante : (fin apprentissage, début validation, fin validation)
PLIS = [("2024-12-31 23:00", "2025-01-01", "2025-03-31 23:00"),
        ("2025-03-31 23:00", "2025-04-01", "2025-06-30 23:00")]
NOMS_PLIS = ["pli 1 (janv.-mars 2025)", "pli 2 (avr.-juin 2025)"]


def metriques(y, y_pred) -> dict:
    """MAE (métrique principale), RMSE, CV(RMSE) et NMBE (ASHRAE Guideline 14)."""
    y, y_pred = np.asarray(y, dtype=float), np.asarray(y_pred, dtype=float)
    err = y - y_pred
    return {
        "MAE (kWh)": np.mean(np.abs(err)),
        "RMSE (kWh)": np.sqrt(np.mean(err ** 2)),
        "CV(RMSE) %": 100 * np.sqrt(np.mean(err ** 2)) / np.mean(y),
        "NMBE %": 100 * err.sum() / (len(y) * np.mean(y)),
    }


def masque(index: pd.DatetimeIndex, valide=None, debut=None, fin=None) -> pd.Series:
    """Heures entre ``debut`` et ``fin`` (bornes incluses), restreintes aux heures valides."""
    m = pd.Series(True, index=index)
    if debut:
        m &= index >= pd.Timestamp(debut)
    if fin:
        m &= index <= pd.Timestamp(fin)
    return m if valide is None else m & valide


def validation_temporelle(fabrique_modele: Callable, X: pd.DataFrame, y: pd.Series, valide: pd.Series,
                          preparer: Callable = lambda X: X, detail: bool = False):
    """Validation croisée à fenêtre croissante sur ``PLIS``.

    ``fabrique_modele`` renvoie un modèle neuf (méthodes fit / predict) ;
    ``preparer`` transforme les variables avant le modèle.
    Renvoie la moyenne des métriques, ou le détail pli par pli si ``detail=True``.
    """
    scores = []
    for fin_app, deb_val, fin_val in PLIS:
        m_app = masque(X.index, valide, fin=fin_app)
        m_val = masque(X.index, valide, deb_val, fin_val)
        modele = fabrique_modele()
        modele.fit(preparer(X[m_app]), y[m_app])
        scores.append(metriques(y[m_val], modele.predict(preparer(X[m_val]))))
    scores = pd.DataFrame(scores, index=NOMS_PLIS)
    return scores if detail else scores.mean()


def predictions_validation(fabrique_modele: Callable, X: pd.DataFrame, y: pd.Series, valide: pd.Series,
                           preparer: Callable = lambda X: X) -> pd.Series:
    """Prédictions hors échantillon sur les heures de validation des deux plis (pour l'ensemble)."""
    morceaux = []
    for fin_app, deb_val, fin_val in PLIS:
        m_app = masque(X.index, valide, fin=fin_app)
        m_val = masque(X.index, valide, deb_val, fin_val)
        modele = fabrique_modele().fit(preparer(X[m_app]), y[m_app])
        morceaux.append(pd.Series(modele.predict(preparer(X[m_val])), index=X.index[m_val]))
    return pd.concat(morceaux)


def bootstrap_ecart_mae(y, pred_a, pred_b, n: int = 2000, graine: int = 42) -> dict:
    """Intervalle de confiance de MAE(a) − MAE(b) par bootstrap **par journées**.

    Les erreurs d'une même journée sont corrélées : on tire des journées entières
    (et non des heures isolées) pour ne pas sous-estimer l'incertitude.
    """
    y, pred_a, pred_b = (pd.Series(v, index=y.index) for v in (y, pred_a, pred_b))
    ecart = ((y - pred_a).abs() - (y - pred_b).abs())
    par_jour = ecart.groupby(ecart.index.normalize()).agg(["sum", "count"])
    rng = np.random.default_rng(graine)
    tirages = rng.integers(0, len(par_jour), size=(n, len(par_jour)))
    sommes, comptes = par_jour["sum"].to_numpy(), par_jour["count"].to_numpy()
    stats = sommes[tirages].sum(axis=1) / comptes[tirages].sum(axis=1)
    return {"écart MAE (kWh)": ecart.mean(),
            "IC 95 % bas": np.percentile(stats, 2.5), "IC 95 % haut": np.percentile(stats, 97.5),
            "P(a meilleur)": np.mean(stats < 0)}
