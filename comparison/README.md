# Historical comparison implementations

This directory preserves the paper project's local comparison-method scripts for source transparency. The Python files were copied from the original `DDSCM/Comparison/` directory without modification; SHA-256 checksums are recorded in [`manifest.json`](manifest.json).

## Included modules

| File | Method / role |
|---|---|
| `RandomUn.py` | `uniform(data, m)`: uniform random sampling without replacement. |
| `Lightweight.py` | `lightweight(data, m)`: lightweight-coreset sampling with a mixture of uniform and squared-distance probabilities. |
| `Adaptive.py` | `adaptive(data, m)`: local historical adaptive-coreset procedure. It is the historical local method named `Adaptive` in the experiment scripts, not the distinct 2023 Adaptive Drilling algorithm. |
| `Protras.py` | `farthestfirst(data, m)`: the local farthest-first/ProTraS-labelled candidate implementation. Do not cite it as a validated implementation of the published iProTras/ProTraS algorithm without further verification. |
| `P.py` | Supporting farthest-first / prototype selection routines. |
| `Evaluate.py` | Historical RI, ARI, hitrate, misrate, and PCA evaluation helpers used by the old comparison drivers. |

## Important reproducibility caveat

The historical drivers (`test-*.py`) were dataset-specific, wrote results to local output folders, and contain old path and run-aggregation assumptions. They are intentionally not included as turnkey experiment commands. Several method implementations also have quirks or differing semantics (for example, different selected columns and different sampling behavior); the fact that a script is included does **not** establish algorithmic equivalence to the cited paper or validate a comparison result.

The paper's reported comparison should be interpreted from the methods and results described in the manuscript. In particular, the local ProTras-labelled code has not been verified as a faithful implementation of the published algorithm; the manuscript already states that no valid ProTraS runtime is claimed.

Datasets are not included. Use only datasets you are entitled to share, and document preprocessing, seeds, sample-size policy, clustering parameters, and metric definitions before reproducing an experiment.
