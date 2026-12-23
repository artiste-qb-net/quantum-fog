# Reviving Quantum Fog on Python 3.14 (2026-08)

Quantum Fog was last touched in **February 2019**. This note records a revival pass
that brought the core back to life on **Python 3.14** with current scientific
libraries. Headline: the core needed **no source changes** — only modern dependencies.
The code was already Python-3 (no `print`-statement / `xrange` / `iteritems` cruft).

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run examples from *inside* their directory (they use relative paths for the `.bif`/
`.dot`/`.csv` files they read and write), with the repo root on `PYTHONPATH`:

```bash
cd examples_cbnets && PYTHONPATH=.. ../.venv/bin/python WetGrass.py     # classical
cd examples_qbnets && PYTHONPATH=.. ../.venv/bin/python QuWetGrass.py   # quantum
cd learning       && PYTHONPATH=.. ../.venv/bin/python ChowLiuTreeLner.py
```

## Tests

A regression suite pins the deterministic engines (enumeration + join-tree) on the
WetGrass / QuWetGrass nets — both classical and quantum — plus import guards for the
clean `learning/` modules. MCMC is stochastic and intentionally not pinned.

```bash
.venv/bin/python -m pytest tests/ -q
```

## Status after revival

### ✅ Core engine — works, unchanged
`nodes/`, `graphs/`, `potentials/`, `inference/` import and run on numpy 2.5 /
pandas 3.0 / networkx 3.6.

- **`examples_cbnets/WetGrass.py`** (classical Bayesian net): all three inference
  engines — enumeration (brute), MCMC, and join-tree — agree on the marginals; `.bif`
  and `.dot` are written correctly.
- **`examples_qbnets/QuWetGrass.py`** (quantum Bayesian net): runs end-to-end; brute
  and join-tree agree, and the quantum marginals genuinely differ from the classical
  ones (complex-amplitude "quantum potentials"). This is the density-matrix-as-graph
  feature — the reason QB-nets are interesting alongside the superoperator work.

### ✅ Learning subsystem — works (needs `scipy`)
`learning/` has **no** dead dependencies (pure numpy/pandas/scipy). Verified running:
Chow–Liu tree, naive Bayes, structure learner, hill-climbing, and `NetParamsLner`
(parameter learning) for both classical and quantum nets.

- **Fixed:** `learning/NetParamsLner.py`'s **quantum** parameter-learning branch used to
  fail with `KeyError: 'last_col_with_vals'`. The cause was a pre-existing unfilled
  placeholder at line 216 — `reset_index(name='"...')` where every sibling line uses
  `'last_col_with_vals'`. With the correct name, the quantum branch runs and the learned
  conditional amplitudes are properly normalized (Σ|A|² = 1), as the module's own
  `main()` check confirms. Guarded by a regression test.

### ✅ pbnt/ — vendored legacy toolkit, now imports
The bundled Python Bayes Net Toolbox imports itself as lowercase `pbnt`, but the
directory was `PBNT`; Python's import finder is case-sensitive, so `import pbnt` failed
even on macOS. **Fixed:** the directory was renamed `PBNT` → `pbnt`, and its two
Python-2 `from __init__ import *` implicit-relative imports (in `pbnt/Inference.py` and
`pbnt/Utilities/Utilities.py`) were made explicit. `pbnt` now imports cleanly (guarded by
a test). It remains **off the QFog core path** (only PBNT-internal files import it); the
live engine is the homegrown `inference/` package.

### ❌ jupyter-notebooks/inference_via_ext_software/ — quarantined (dead deps)
The *only* dead-dependency surface in the whole repo. 10 auto-generated bridge files
(`ModelMaker_Edward.py`, `ModelMaker_PyMC3.py`, and their `WetGrass_*_{edward,pymc3}.py`
outputs) depend on **theano, edward, pymc3, tensorflow 1.x** — all abandoned years ago
and unshippable on Python 3.14. Reviving this means porting to modern
**PyMC (v5+) / TensorFlow-Probability / PyTorch**, a separate project. Left as-is.

## Minor, non-blocking
- ~~Several docstrings contained invalid escape sequences (`\s`, `\|`, `\ `) that raised
  `SyntaxWarning` under 3.14.~~ **Fixed** — the 7 offending docstrings are now raw strings
  (`r"""..."""`); a compile scan of the live code reports zero SyntaxWarnings.

## Suggested next steps
1. ~~Fix the `NetParamsLner` quantum branch.~~ **Done** — was an unfilled `reset_index(name=)`
   placeholder; quantum parameter learning now normalized and tested. (`NetStrucScorer.py:451`
   uses the same `reset_index(name='last_col_with_vals')` pattern and is fine.)
2. ~~Rename `PBNT` → `pbnt` (or drop it, since it is off the core path).~~ **Done** — dir renamed + py2 imports fixed; imports guarded by a test.
3. ~~Add a small `pytest` suite pinning the WetGrass / QuWetGrass marginals.~~ **Done** — see `tests/`.
4. ~~Silence the docstring `SyntaxWarning`s.~~ **Done.**
5. (Bigger) port the external-software inference bridge to modern PyMC/TFP.
