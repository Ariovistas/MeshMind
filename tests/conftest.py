import pytest

from meshmind import fixtures
from meshmind.store import Workspace


@pytest.fixture(scope="session")
def small_crate():
    return fixtures.crate(n=8)


@pytest.fixture
def ws(tmp_path):
    return Workspace.open(tmp_path / "ws")
