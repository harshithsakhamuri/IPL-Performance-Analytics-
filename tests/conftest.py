import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def raw():
    from src.data.load import load_raw
    return load_raw()


@pytest.fixture(scope="session")
def tables(raw):
    from src.data.clean import build_tables
    return build_tables(*raw)
