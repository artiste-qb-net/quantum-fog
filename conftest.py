"""pytest bootstrap: put the repo root on sys.path so the flat top-level packages
(nodes, graphs, potentials, inference, examples_*) import, and silence the harmless
invalid-escape-sequence SyntaxWarnings in some 2019-era docstrings."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore", category=SyntaxWarning)
