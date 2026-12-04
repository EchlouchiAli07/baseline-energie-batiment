import numpy as np
import pandas as pd
import pytest

from energie import detection, incertitude, prevision
from energie.avances import Hybride, lgbm
from energie.explication import contributions_groupees
from energie.variables import construire_variables, variables_enrichies


def test_quantile_conforme():
    scores = np.arange(1, 100)                       # 99 scores : 1, 2, ..., 99
    assert incertitude.quantile_conforme(scores, 0.1) == 90    # rang ⌈100 × 0,9⌉ = 90


def test_conforme_couvre_des_erreurs_echangeables():
    rng = np.random.default_rng(0)
    calib = pd.Series(rng.normal(0, 1, 2000))
    nouveaux = pd.Series(rng.normal(0, 1, 20000))
    g_cal, g_new = pd.Series(0, index=calib.index), pd.Series(0, index=nouveaux.index)
    q = incertitude.conforme_par_groupe(calib, g_cal, g_new, alpha=0.1)
    assert (nouveaux.abs() <= q).mean() == pytest.approx(0.9, abs=0.01)


def test_aci_corrige_un_changement_de_distribution():
    """Calibré sur des erreurs d'écart-type 1, testé sur des erreurs d'écart-type 2 : l'ACI s'élargit."""
    rng = np.random.default_rng(1)
    calib = pd.Series(rng.normal(0, 1, 2000))
    test = pd.Series(rng.normal(0, 2, 5000))
    g_cal, g_test = pd.Series(0, index=calib.index), pd.Series(0, index=test.index)
    fixe = incertitude.conforme_par_groupe(calib, g_cal, g_test, 0.1)
    adaptatif = incertitude.conforme_adaptatif(test, calib, g_cal, g_test, alpha=0.1, gamma=0.01)
    assert (test.abs() <= fixe).mean() < 0.7
    assert (test.abs() <= adaptatif).iloc[1000:].mean() == pytest.approx(0.9, abs=0.03)


def test_cusum_detecte_un_petit_decalage_persistant():
    idx = pd.date_range("2025-01-01", periods=120, freq="D")
    z = pd.Series(np.random.default_rng(2).normal(0, 1, 120), index=idx)
    assert not detection.cusum(z.iloc[:60], k=0.5, h=9.5).any()
    z.iloc[60:] += 1.0                               # décalage d'un écart-type : sous le seuil 3σ chaque jour
    assert detection.cusum(z, k=0.5, h=9.5).iloc[60:].any()


def test_ewma_alerte_sur_un_saut():
    z = pd.Series([0.0] * 20 + [5.0] * 5, index=pd.date_range("2025-01-01", periods=25, freq="D"))
    a = detection.ewma(z, lam=0.3, L=3.0)
    assert not a.iloc[:20].any() and a.iloc[20:].any()


def test_explication_exacte(donnees):
    df, _ = donnees
    d = df.loc["2024-05-01":"2024-09-30"]
    d = d[d["energy_kwh"] > 0]
    X = variables_enrichies(construire_variables(d), 15.0, 20.0)
    modele = Hybride(residuel=lgbm(n_estimators=50)).fit(X, d["energy_kwh"])
    contrib, base = contributions_groupees(modele, X)
    assert np.allclose(base + contrib.sum(axis=1), modele.predict(X), atol=1e-8)


def test_retards_connus_a_minuit(donnees):
    """Pour chaque heure du jour J+1, les retards n'utilisent que des consommations jusqu'à la fin du jour J."""
    df, _ = donnees
    y = df["energy_kwh"]
    complet = prevision.variables_retards(y)
    for jour in ["2025-03-10", "2025-08-05"]:
        veille_fin = pd.Timestamp(jour) - pd.Timedelta(hours=1)
        tronque = prevision.variables_retards(y.loc[:veille_fin].reindex(y.index))   # futur inconnu
        pd.testing.assert_frame_equal(complet.loc[jour], tronque.loc[jour])


def test_prevision_meteo_reproductible(donnees):
    df, _ = donnees
    t1, i1 = prevision.simuler_prevision_meteo(df["temp_ext_c"], df["irradiance_wm2"])
    t2, i2 = prevision.simuler_prevision_meteo(df["temp_ext_c"], df["irradiance_wm2"])
    pd.testing.assert_series_equal(t1, t2)
    erreur = (t1 - df["temp_ext_c"]).abs().mean()
    assert 0.8 < erreur < 1.6
