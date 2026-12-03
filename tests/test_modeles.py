import numpy as np
import pandas as pd

import generate_data
from conftest import RACINE
from energie.avances import Hybride, Moyenne, colonnes, lgbm
from energie.modeles import ProfilMoyen
from energie.variables import construire_variables, variables_enrichies


def test_donnees_reproductibles(tmp_path):
    """Les CSV du dépôt sont exactement ceux que produit generate_data.py avec la graine 42."""
    d, v = generate_data.generer(generate_data.PARAMS, seed=42)
    d.to_csv(tmp_path / "building_energy.csv")
    v.to_csv(tmp_path / "ground_truth.csv")
    for nom in ["building_energy.csv", "ground_truth.csv"]:
        assert pd.read_csv(tmp_path / nom).equals(pd.read_csv(RACINE / "data" / nom)), nom


def test_profil_moyen():
    X = pd.DataFrame({"type_jour": [0, 0, 1, 1], "heure": [8, 8, 8, 9]})
    y = pd.Series([10.0, 20.0, 30.0, 40.0])
    assert ProfilMoyen().fit(X, y).predict(X).tolist() == [15.0, 15.0, 30.0, 40.0]


def _donnees_reduites(donnees):
    df, _ = donnees
    d = df.loc["2024-05-01":"2024-09-30"]
    d = d[d["energy_kwh"] > 0]
    return variables_enrichies(construire_variables(d), 15.0, 20.0), d["energy_kwh"]


def test_hybride_extrapole_au_dela_des_temperatures_vues(donnees):
    """Sur des heures plus chaudes que tout l'apprentissage, l'hybride suit la tendance physique,
    alors qu'un modèle d'arbres seul plafonne."""
    X, y = _donnees_reduites(donnees)
    froid = X["temp"] < X["temp"].quantile(0.9)
    modele = Hybride(residuel=lgbm(n_estimators=100)).fit(X[froid], y[froid])
    arbres = lgbm(n_estimators=100).fit(X.loc[froid, Hybride().cols_residu], y[froid])
    chaud = X[~froid & (X["programme_cvc"] == 1)]
    biais_hybride = (y[chaud.index] - modele.predict(chaud)).mean()
    biais_arbres = (y[chaud.index] - arbres.predict(chaud[Hybride().cols_residu])).mean()
    assert abs(biais_hybride) < abs(biais_arbres)


def test_moyenne_de_modeles(donnees):
    X, y = _donnees_reduites(donnees)
    cols = ["temp", "occupancy", "heure"]
    m1, m2 = lgbm(n_estimators=50), lgbm(n_estimators=50, learning_rate=0.1)
    moyenne = Moyenne([(lambda: lgbm(n_estimators=50), colonnes(cols)),
                       (lambda: lgbm(n_estimators=50, learning_rate=0.1), colonnes(cols))]).fit(X, y)
    attendu = (m1.fit(X[cols], y).predict(X[cols]) + m2.fit(X[cols], y).predict(X[cols])) / 2
    assert np.allclose(moyenne.predict(X), attendu)
