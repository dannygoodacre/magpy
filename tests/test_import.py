"""Stage 1 smoke test: every stub module imports cleanly and every public name exists."""

import importlib

import pytest

MODULES = [
    "magpy",
    "magpy._config",
    "magpy.pauli",
    "magpy.coeff",
    "magpy.operators",
    "magpy.qinfo",
    "magpy.magnus",
    "magpy.splitting",
    "magpy.states",
    "magpy.solver",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_public_names_exist():
    import magpy

    assert [n for n in magpy.__all__ if not hasattr(magpy, n)] == []
