import numpy as np
import pandas as pd

from energie.detection import alertes, indicateurs, persistant, sigma_robuste


def test_persistance_causale():
    depasse = pd.Series([False, True, True, False, True, True, True])
    assert persistant(depasse).tolist() == [False, False, True, False, False, True, True]


def test_alerte_ne_depend_pas_du_lendemain():
    idx = pd.date_range("2025-07-01", periods=24 * 10, freq="h")
    residus = pd.Series(0.0, index=idx)
    residus["2025-07-04":"2025-07-05"] = 20.0          # deux jours de surconsommation
    seuils = {"jour": 100.0, "nuit": 5.0}
    complet = alertes(residus, seuils)
    tronque = alertes(residus[:"2025-07-04 23:00"], seuils)
    assert not complet.loc["2025-07-04", "une_alerte"]   # 1er jour : pas encore d'alerte
    assert complet.loc["2025-07-05", "une_alerte"]       # alerte à la fin du 2e jour
    pd.testing.assert_frame_equal(complet.loc[:"2025-07-04"], tronque)


def test_indicateurs():
    idx = pd.date_range("2025-07-01", periods=48, freq="h")
    residus = pd.Series(1.0, index=idx)
    ind = indicateurs(residus)
    assert ind["jour"].tolist() == [24.0, 24.0] and ind["nuit"].tolist() == [1.0, 1.0]


def test_sigma_robuste_resiste_aux_valeurs_aberrantes():
    x = pd.Series(np.random.default_rng(0).normal(0, 2, 5000))
    assert abs(sigma_robuste(x) - 2) < 0.1
    x.iloc[:50] = 1000                                 # 1 % de valeurs aberrantes
    assert abs(sigma_robuste(x) - 2) < 0.15
