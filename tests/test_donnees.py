import numpy as np
import pandas as pd

from energie.donnees import cible_invalide, imputer_veille


def test_regle_compteur_exclut_les_zeros_et_le_rattrapage():
    energie = pd.Series([50.0, 0.0, 0.0, 150.0, 52.0, 0.0, 104.0, 51.0])
    attendu = [False, True, True, True, False, True, True, False]
    assert cible_invalide(energie).tolist() == attendu


def test_regle_compteur_retrouve_les_vraies_pertes(donnees):
    df, verite = donnees
    assert (cible_invalide(df["energy_kwh"]) == verite["flag_perte_compteur"].astype(bool)).all()


def test_imputation_par_la_veille():
    idx = pd.date_range("2025-01-01", periods=72, freq="h")
    serie = pd.Series(np.arange(72, dtype=float), index=idx)
    trouee = serie.copy()
    trouee.iloc[30:40] = np.nan
    imputee = imputer_veille(trouee)
    assert imputee.isna().sum() == 0
    assert (imputee.iloc[30:40].to_numpy() == serie.iloc[6:16].to_numpy()).all()   # même heure, 24 h avant


def test_imputation_causale():
    """Modifier le futur ne doit pas changer les valeurs imputées du passé."""
    idx = pd.date_range("2025-01-01", periods=96, freq="h")
    serie = pd.Series(np.sin(np.arange(96) / 4), index=idx)
    serie.iloc[40:60] = np.nan
    autre_futur = serie.copy()
    autre_futur.iloc[70:] = 99.0
    pd.testing.assert_series_equal(imputer_veille(serie).iloc[:70], imputer_veille(autre_futur).iloc[:70])
