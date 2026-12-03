import numpy as np
import pandas as pd
import pytest

from energie.evaluation import (DEBUT_TEST, FIN_APPRENTISSAGE, PLIS, bootstrap_ecart_mae, metriques,
                                validation_temporelle)


def test_metriques():
    y = np.array([100.0, 100.0, 100.0, 100.0])
    assert metriques(y, y)["MAE (kWh)"] == 0
    m = metriques(y, y - 10)                 # le modèle sous-estime : NMBE positif
    assert m["MAE (kWh)"] == pytest.approx(10)
    assert m["NMBE %"] == pytest.approx(10)
    assert m["CV(RMSE) %"] == pytest.approx(10)


def test_decoupage_chronologique():
    for fin_app, deb_val, fin_val in PLIS:
        assert pd.Timestamp(fin_app) < pd.Timestamp(deb_val) < pd.Timestamp(fin_val)
        assert pd.Timestamp(fin_val) <= pd.Timestamp(FIN_APPRENTISSAGE)
    assert pd.Timestamp(FIN_APPRENTISSAGE) < pd.Timestamp(DEBUT_TEST)
    # chaque pli apprend sur au moins 12 mois : un cycle saisonnier complet
    assert pd.Timestamp(PLIS[0][0]) - pd.Timestamp("2024-01-01") >= pd.Timedelta(days=364)


class ModeleEspion:
    """Vérifie que la validation n'apprend jamais sur des heures postérieures à celles qu'elle évalue."""
    def fit(self, X, y):
        self.fin_ = X.index.max()
        return self

    def predict(self, X):
        assert X.index.min() > self.fin_
        return np.zeros(len(X))


def test_validation_sans_fuite(donnees):
    df, _ = donnees
    X = pd.DataFrame({"a": 0.0}, index=df.index)
    valide = pd.Series(True, index=df.index)
    scores = validation_temporelle(ModeleEspion, X, df["energy_kwh"], valide, detail=True)
    assert len(scores) == len(PLIS)


def test_bootstrap_modeles_identiques():
    idx = pd.date_range("2025-01-01", periods=24 * 20, freq="h")
    y = pd.Series(np.random.default_rng(0).normal(80, 10, len(idx)), index=idx)
    r = bootstrap_ecart_mae(y, y + 1, y + 1, n=200)
    assert r["écart MAE (kWh)"] == 0 and r["IC 95 % bas"] == 0 and r["IC 95 % haut"] == 0


def test_bootstrap_detecte_un_meilleur_modele():
    idx = pd.date_range("2025-01-01", periods=24 * 60, freq="h")
    rng = np.random.default_rng(0)
    y = pd.Series(rng.normal(80, 10, len(idx)), index=idx)
    r = bootstrap_ecart_mae(y, y + rng.normal(0, 2, len(idx)), y + rng.normal(0, 6, len(idx)), n=500)
    assert r["IC 95 % haut"] < 0 and r["P(a meilleur)"] == 1
