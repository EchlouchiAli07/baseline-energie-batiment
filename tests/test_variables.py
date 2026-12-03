import pandas as pd
import pytest

from energie.variables import REGIMES, construire_variables, programme_cvc, type_jour, variables_enrichies


@pytest.mark.parametrize("coupure", ["2024-03-15 10:00", "2025-08-06 14:00"])
def test_aucune_fuite_du_futur(donnees, coupure):
    """Les variables d'une heure ne doivent pas changer quand on retire tout ce qui la suit."""
    df, _ = donnees
    complet = variables_enrichies(construire_variables(df), 15.0, 20.0)
    tronque = variables_enrichies(construire_variables(df.loc[:coupure]), 15.0, 20.0)
    pd.testing.assert_frame_equal(complet.loc[:coupure], tronque)


def test_type_jour():
    idx = pd.DatetimeIndex(["2025-03-03 10:00",   # lundi de Ramadan
                            "2025-03-07 10:00",   # vendredi de Ramadan
                            "2025-03-08 10:00",   # samedi de Ramadan : reste un samedi
                            "2025-05-01 10:00",   # jeudi férié
                            "2025-05-02 10:00"])  # vendredi ordinaire
    t = type_jour(idx, ferie=[0, 0, 0, 1, 0], ramadan=[1, 1, 1, 0, 0])
    assert t.tolist() == ["ramadan", "ramadan", "samedi", "dimanche/férié", "vendredi"]


def test_programme_cvc():
    idx = pd.DatetimeIndex(["2025-05-05 05:00", "2025-05-05 06:00", "2025-05-05 18:00", "2025-05-05 19:00",
                            "2025-05-10 12:00", "2025-05-10 13:00", "2025-05-11 10:00"])
    X = pd.DataFrame({"heure": idx.hour, "type_jour": [0, 0, 0, 0, 3, 3, 4]}, index=idx)
    assert REGIMES[3] == "samedi" and REGIMES[4] == "dimanche/férié"
    assert programme_cvc(X).tolist() == [0, 1, 1, 0, 1, 0, 0]
