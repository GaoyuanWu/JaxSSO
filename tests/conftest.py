import gc
import os
import sys

import jax
import pytest

# Allow tests to import the local JaxSSO package and helper modules in tests/ regardless of working directory
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TESTS_DIR)
for _p in (REPO_DIR, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.fixture(autouse=True, scope="module")
def _cleanup_jax_module_caches():
    yield
    jax.clear_caches()
    gc.collect()

