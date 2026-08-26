"""pytest bootstrap: put the repo root on sys.path so the flat top-level packages
(nodes, graphs, potentials, inference, examples_*) import."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
