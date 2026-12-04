"""Prévision de la consommation du lendemain (J+1) : entrées prévues et retards de consommation.

La prévision est faite à minuit pour les 24 heures du jour suivant. À ce moment, on connaît :
- la consommation jusqu'à la fin du jour J (retards d'au moins 24 h) ;
- une prévision météo pour J+1 (imparfaite) ;
- le calendrier, donc une occupation prévue à partir de l'historique.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .variables import construire_variables, variables_enrichies


def simuler_prevision_meteo(temp: pd.Series, irradiance: pd.Series, sigma_temp: float = 1.5, phi: float = 0.9,
                            sigma_nuages: float = 0.25, graine: int = 2025) -> tuple[pd.Series, pd.Series]:
    """Prévisions météo « archivées » simulées à partir des mesures.

    - température : mesure + erreur AR(1) horaire (persistance φ, écart-type stationnaire ``sigma_temp``),
      ce qui donne une erreur absolue moyenne d'environ 1,2 °C, ordre de grandeur d'une prévision à J+1 ;
    - rayonnement : mesure × un facteur de nébulosité mal prévu, tiré une fois par jour.
    """
    rng = np.random.default_rng(graine)
    n = len(temp)
    eps = rng.normal(0, sigma_temp * np.sqrt(1 - phi ** 2), n)
    erreur = np.zeros(n)
    for i in range(1, n):
        erreur[i] = phi * erreur[i - 1] + eps[i]
    jours = temp.index.normalize()
    facteur = pd.Series(np.clip(rng.normal(1, sigma_nuages, jours.nunique()), 0.3, 1.6),
                        index=jours.unique()).reindex(jours).to_numpy()
    return temp + erreur, pd.Series(np.clip(irradiance.to_numpy() * facteur, 0, 1100), index=temp.index)


def occupation_prevue(occupation: pd.Series, X: pd.DataFrame, m_apprentissage: pd.Series) -> pd.Series:
    """Occupation prévue : moyenne historique par (type de jour, heure, mois d'août ou non)."""
    aout = pd.Series((X.index.month == 8).astype(int), index=X.index)
    cles = [X["type_jour"], X["heure"], aout]
    profil = occupation[m_apprentissage].groupby([c[m_apprentissage] for c in cles]).mean()
    prevue = profil.reindex(pd.MultiIndex.from_arrays(cles)).to_numpy()
    return pd.Series(prevue, index=X.index).fillna(occupation[m_apprentissage].mean())


def variables_prevues(data: pd.DataFrame, temp, irradiance, occupation, t_chauff: float, t_clim: float,
                      tau: float = 6.0) -> pd.DataFrame:
    """Mêmes variables que le modèle de référence, calculées sur les entrées prévues."""
    d = data.copy()
    d["temp_ext_c"], d["irradiance_wm2"], d["occupancy"] = temp, irradiance, occupation
    return variables_enrichies(construire_variables(d), t_chauff, t_clim, tau)


def variables_retards(y: pd.Series) -> pd.DataFrame:
    """Retards de consommation connus à minuit pour toutes les heures du lendemain.

    ``y`` doit avoir des NaN aux heures invalides (pertes du compteur) : LightGBM les gère.
    """
    jours = y.index.normalize()
    moyenne_jour = y.groupby(jours).mean()
    return pd.DataFrame({
        "conso_veille_meme_heure": y.shift(24),
        "conso_semaine_meme_heure": y.shift(168),
        "conso_moyenne_veille": moyenne_jour.shift(1).reindex(jours).to_numpy(),
        "conso_moyenne_7j_meme_heure": pd.concat([y.shift(24 * k) for k in range(1, 8)], axis=1).mean(axis=1),
    }, index=y.index)
