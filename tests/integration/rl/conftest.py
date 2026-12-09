import pytest

from tests.helpers.rl import isolate_registries


@pytest.fixture(autouse=True)
def isolated_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate global registries and start every test with an empty logp cache."""
    isolate_registries(monkeypatch)
