import os
import sys

# Allow tests to import helper modules in tests/ regardless of working directory
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
