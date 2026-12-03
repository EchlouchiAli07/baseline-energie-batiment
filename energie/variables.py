"""Variables explicatives. Toutes sont calculées à partir du passé et du présent uniquement."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .donnees import imputer_veille

REGIMES = ["lun-jeu", "vendredi", "ramadan", "samedi", "dimanche/férié"]

# Variables utilisées par les modèles d'arbres (gradient boosting et modèles avancés)
COLS_MODELE = ["temp", "temp_moy_6h", "temp_moy_24h", "temp_manquante",
               "irradiance", "occupancy", "heure", "type_jour"]


def type_jour(index: pd.DatetimeIndex, ferie, ramadan) -> pd.Series:
    """Régime horaire du bâtiment : détermine l'occupation et la programmation du CVC."""
    dow = index.day_of_week
    t = np.select([dow <= 3, dow == 4, dow == 5], ["lun-jeu", "vendredi", "samedi"], "dimanche/férié")
    t = np.where(np.asarray(ferie) == 1, "dimanche/férié", t)
    t = np.where((np.asarray(ramadan) == 1) & (dow <= 4) & (np.asarray(ferie) == 0), "ramadan", t)
    return pd.Series(t, index=index)


def construire_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Variables de base, calculées sur la série complète (fenêtres glissantes continues)."""
    X = pd.DataFrame(index=data.index)
    temp = imputer_veille(data["temp_ext_c"])
    X["temp"] = temp
    X["temp_moy_6h"] = temp.rolling(6, min_periods=1).mean()
    X["temp_moy_24h"] = temp.rolling(24, min_periods=1).mean()
    X["temp_manquante"] = data["temp_ext_c"].isna().astype(int)
    X["irradiance"] = data["irradiance_wm2"]
    X["occupancy"] = data["occupancy"]
    X["heure"] = data.index.hour
    tj = type_jour(data.index, data["is_holiday"], data["is_ramadan"])
    X["type_jour"] = pd.Categorical(tj, categories=REGIMES).codes   # code entier 0..4
    return X


def programme_cvc(X: pd.DataFrame) -> pd.Series:
    """Programmation horaire théorique du CVC, telle que l'exploitant l'a déclarée dans la GTB.

    1 = mode occupé : 6 h-19 h du lundi au vendredi (8 h-16 h pendant le Ramadan),
    8 h-13 h le samedi ; 0 sinon (nuits, dimanches, jours fériés). C'est une information
    de consigne, connue à l'avance : elle ne dit rien de ce que le CVC fait réellement.
    """
    h, tj = X["heure"], X["type_jour"].map(dict(enumerate(REGIMES)))
    occupe = ((tj.isin(["lun-jeu", "vendredi"]) & (h >= 6) & (h < 19))
              | ((tj == "ramadan") & (h >= 8) & (h < 16))
              | ((tj == "samedi") & (h >= 8) & (h < 13)))
    return occupe.astype(int)


def variables_enrichies(X: pd.DataFrame, t_chauff: float, t_clim: float, tau: float = 6.0) -> pd.DataFrame:
    """Variables physiques supplémentaires (notebook des modèles avancés).

    - ``temp_inertie`` : moyenne exponentielle causale de la température, de constante de temps
      ``tau`` heures (choisie par validation, pas imposée) ;
    - ``dhc`` / ``dhf``: degrés-heures de chauffage et de froid calculés sur ``temp_inertie``,
      avec les températures d'équilibre estimées sur les données ;
    - ``dhf2``         : carré des degrés-heures de froid, pour la courbure de la clim aux fortes chaleurs ;
    - ``programme_cvc``: consigne horaire du CVC (voir ``programme_cvc``) ;
    - ``heure_sin`` / ``heure_cos``: encodage cyclique de l'heure (23 h est proche de 0 h).
    """
    Z = X.copy()
    Z["temp_inertie"] = X["temp"].ewm(alpha=1 / tau, adjust=False).mean()
    Z["dhc"] = np.clip(t_chauff - Z["temp_inertie"], 0, None)
    Z["dhf"] = np.clip(Z["temp_inertie"] - t_clim, 0, None)
    Z["dhf2"] = Z["dhf"] ** 2
    Z["programme_cvc"] = programme_cvc(X)
    Z["heure_sin"] = np.sin(2 * np.pi * X["heure"] / 24)
    Z["heure_cos"] = np.cos(2 * np.pi * X["heure"] / 24)
    return Z
