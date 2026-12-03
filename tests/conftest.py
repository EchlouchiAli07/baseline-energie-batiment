import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))


@pytest.fixture(scope="session")
def donnees():
    from energie.donnees import charger
    return charger(RACINE / "data")
