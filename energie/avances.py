"""Modèles avancés : forêt aléatoire, LightGBM, XGBoost, réseau de neurones,
modèle hybride physique + boosting et moyenne de modèles.

Tous respectent l'interface fit(X, y) / predict(X) et reçoivent les variables de
``variables.variables_enrichies``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .modeles import SEED
from .variables import COLS_MODELE

# Variables des modèles d'arbres avancés : variables de base + variables physiques enrichies
COLS_AVANCES = COLS_MODELE + ["temp_inertie", "dhc", "dhf", "dhf2", "programme_cvc"]

# Réseau de neurones : variables numériques standardisées + catégorielles en one-hot
COLS_RESEAU_NUM = ["temp", "temp_moy_6h", "temp_moy_24h", "temp_inertie", "dhc", "dhf", "dhf2",
                   "irradiance", "occupancy", "programme_cvc", "heure_sin", "heure_cos"]
COLS_RESEAU_CAT = ["type_jour", "heure"]
COLS_RESEAU = COLS_RESEAU_NUM + COLS_RESEAU_CAT


def foret(n_arbres=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1):
    """Forêt aléatoire (bagging d'arbres profonds) : réduit la variance par moyenne."""
    return RandomForestRegressor(n_estimators=n_arbres, min_samples_leaf=min_samples_leaf,
                                 max_features=max_features, n_jobs=n_jobs, random_state=SEED)


def lgbm(**params):
    """LightGBM, paramètres par défaut proches du gradient boosting du notebook principal."""
    import lightgbm as lgb
    p = dict(n_estimators=600, learning_rate=0.05, num_leaves=15, min_child_samples=20,
             random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1)
    p.update(params)
    if p.get("subsample", 1.0) < 1.0:
        p.setdefault("subsample_freq", 1)        # sinon LightGBM ignore le sous-échantillonnage
    return lgb.LGBMRegressor(**p)


def xgboost(**params):
    import xgboost as xgb
    p = dict(n_estimators=600, learning_rate=0.05, max_depth=6, tree_method="hist", random_state=SEED)
    p.update(params)
    return xgb.XGBRegressor(**p)


def reseau(couches=(32,), alpha=1e-2, graine=SEED, max_iter=300):
    """Perceptron multicouche : variables standardisées, cible standardisée.

    Pas d'arrêt précoce de scikit-learn : il tirerait sa validation interne au hasard
    (fuite temporelle). L'apprentissage s'arrête quand la perte ne baisse plus.
    """
    prep = ColumnTransformer([("num", StandardScaler(), COLS_RESEAU_NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), COLS_RESEAU_CAT)])
    net = MLPRegressor(hidden_layer_sizes=tuple(couches), alpha=alpha, learning_rate_init=1e-3, max_iter=max_iter,
                       batch_size=256, early_stopping=False, n_iter_no_change=20, tol=1e-5, random_state=graine)
    return TransformedTargetRegressor(make_pipeline(prep, net), transformer=StandardScaler())


def variables_physiques(Z: pd.DataFrame) -> pd.DataFrame:
    """Variables de la partie physique du modèle hybride (régression linéaire).

    Profil horaire par type de jour, degrés-heures de chauffage et de froid, avec leur
    interaction avec la programmation du CVC (le CVC pèse plus en mode occupé), courbure
    de la clim (``dhf2``), occupation et rayonnement.
    """
    prog = Z["programme_cvc"]
    profil = pd.get_dummies(Z["type_jour"].astype(str) + "_" + Z["heure"].astype(str), dtype=float)
    profil = profil.reindex(columns=[f"{t}_{h}" for t in range(5) for h in range(24)], fill_value=0.0)
    num = pd.DataFrame({
        "dhc": Z["dhc"], "dhf": Z["dhf"], "dhf2": Z["dhf2"],
        "dhc_x_prog": Z["dhc"] * prog, "dhf_x_prog": Z["dhf"] * prog, "dhf2_x_prog": Z["dhf2"] * prog,
        "occupancy": Z["occupancy"], "irradiance": Z["irradiance"], "irradiance_x_prog": Z["irradiance"] * prog,
    }, index=Z.index)
    return pd.concat([num, profil], axis=1)


class Hybride:
    """Modèle hybride : régression physique + boosting appris sur son résidu.

    La partie physique porte la tendance et **l'extrapolation** (une droite ou une parabole
    se prolonge au-delà des températures vues). Le boosting corrige seulement ce que la
    physique simplifiée ne capte pas, à l'intérieur du domaine connu : en dehors, son
    correctif reste borné, au lieu de plafonner toute la prédiction.
    """

    def __init__(self, residuel=None, alpha=1.0, cols_residu=None):
        self.residuel, self.alpha = residuel, alpha
        self.cols_residu = cols_residu or COLS_AVANCES

    def fit(self, Z, y):
        self.physique_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(variables_physiques(Z), y)
        residu = y - self.physique_.predict(variables_physiques(Z))
        self.correctif_ = (self.residuel if self.residuel is not None else lgbm()).fit(Z[self.cols_residu], residu)
        return self

    def predict_physique(self, Z):
        return self.physique_.predict(variables_physiques(Z))

    def predict(self, Z):
        return self.predict_physique(Z) + self.correctif_.predict(Z[self.cols_residu])

    def coefficients(self) -> pd.Series:
        """Coefficients de la partie physique, ramenés en unités d'origine (kWh par unité)."""
        scaler, ridge = self.physique_[0], self.physique_[-1]
        return pd.Series(ridge.coef_ / scaler.scale_, index=scaler.feature_names_in_)


class Moyenne:
    """Moyenne simple des prédictions de plusieurs modèles.

    ``composants`` : liste de (fabrique_modele, preparer). Une moyenne simple est plus robuste
    que des poids optimisés sur la validation, qui sur-ajusteraient deux plis seulement.
    """

    def __init__(self, composants):
        self.composants = composants

    def fit(self, Z, y):
        self.modeles_ = [(fabrique().fit(preparer(Z), y), preparer) for fabrique, preparer in self.composants]
        return self

    def predict(self, Z):
        return np.mean([m.predict(preparer(Z)) for m, preparer in self.modeles_], axis=0)


def colonnes(cols):
    """Préparation : sélection de colonnes (fonction nommée, utilisable dans Moyenne)."""
    return lambda Z: Z[cols]


def identite(Z):
    return Z
