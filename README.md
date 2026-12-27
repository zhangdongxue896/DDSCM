# DDSCM: Dynamic Drilling Sampling Clustering Method

Reference implementation for the paper **"A Dynamic Drilling Sampling Clustering Method for Class Exploration in Big Data"**.

DDSCM explores the classes of a large data set without scanning all of it. It starts from a small set of *wells*, samples densely and sparsely represented regions inside the accessed wells with class-aware density weights, detects class-boundary points, and uses boundary distance and k-nearest-neighbour information to place new wells. The result is a class-balanced sample set that keeps both interior structure and class-boundary information.

- Repository: <https://github.com/zhangdongxue896/DDSCM>
- Archived version: a Zenodo DOI will be added here after the first archived release.

## Repository contents

| Path | Role |
|---|---|
| `src/Drilling.py` | **Core.** `well_sampling()`, `density_bias_sampling()`, `adjust_interval()`, `returnDk()`, `returnDkAverage()`: initial drilling, class-weighted density-biased sampling, boundary-point sampling, new-well selection and the expansion loop. |
| `src/Boundary_Detection.py` | **Core dependency.** `mark_boundary_objects()` (pinch-angle boundary test and local-density IQR test), `getDistanceMatrix()`, `select_dc()`, `calculate_rho()`, `calculate_deltas()`, `calculate_nv()`. |
| `src/Evaluate.py` | **Core evaluation.** `get_RI()`, `ARI()`, `calculate_hit_rates()`, `calculate_average_class_rate()`, `PCA_DimRed()`. |
| `src/Kmeans.py` | Optional small example of comparing K-means partitions of the full and sampled data with RI/ARI. |
| `examples/run_ddscm.py` | Minimal runnable command-line example for the core sampler. |
| `data/README.md` | Notes on the datasets used in the paper; datasets are not redistributed in this repository. |

The four files in `src/` are the four core modules of the original `DDSCM/Drilling-sampling/` research code, kept unchanged. The `Drilling-sampling-ratio` variant, downstream MLP/Transformer scripts, comparison baselines (SDDS, ProTraS, lightweight coresets, etc.) and the large local datasets are not part of this release.

## Installation

Python 3.10 was used for the checks in this repository.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `openpyxl`.

## Input format

The example reads a headerless CSV with the same layout as the original experiment files:

```text
id, feature_1, feature_2, ..., feature_d, reference_label
```

- Column 0 is the row identifier.
- Columns 1..d are the features used by the sampler.
- The last column is the reference class/noise label. It is **not** passed to the sampler; it is used only for later evaluation.
- The D1 data set, for example, is a 100,000 x 4 file (`id`, two features, label) with `-1` for noise.

The original sampler expects the first column to be the ID and operates on every remaining column as a feature. Accordingly, `examples/run_ddscm.py` passes `data.iloc[:, :-1].values` to `well_sampling`, exactly as the original `Drilling-sampling/well-*.py` drivers do.

## Quick start

```bash
python examples/run_ddscm.py ^
  --data path/to/dataset.csv ^
  --max-samples 2000 ^
  --interval 100 ^
  --wells 10 ^
  --k1 0.1 ^
  --dmax 10 ^
  --seed 0 ^
  --work-dir runs/example
```

(On Linux/macOS use `\` instead of `^` for line continuation, or put the command on one line.)

The example computes the initial well size as `int(k1 * sqrt(N))`, seeds NumPy's legacy global RNG, calls `well_sampling`, and writes:

- `well_samples.csv`: sampled points with their original ID column and features.
- `sampled_data.csv`: rows collected from the accessed wells.
- `Drill/*.csv`: intermediate per-well files written by the original `Drilling.py`.

`max_samples` is a target (`int(p * N)` in the experiment drivers). Because DDSCM adds whole wells and boundary points, the returned sample can slightly exceed the target.

## Core API

```python
import sys
sys.path.insert(0, "src")
from Drilling import well_sampling

# input_data: NumPy array, column 0 = ID, columns 1.. = features
sampled_data, well_samples = well_sampling(
    input_data,
    initial_interval=100,
    initial_well_size=31,   # int(0.1 * sqrt(N)) for N = 100000
    num_wells=10,
    dmax=10,
    max_samples=2000,
)
```

The original function signature is positional:

```python
well_sampling(data, initial_interval, initial_well_size, num_wells, dmax, max_samples)
```

## Implementation notes

The files in `src/` are the original research code and were deliberately not rewritten. In particular:

- Random choices use NumPy's legacy global RNG (`np.random`), so call `np.random.seed(...)` before `well_sampling` if a fixed seed is required.
- `well_sampling` writes intermediate CSV files to `./Drill/` relative to the current working directory; the example creates that directory and runs inside `--work-dir`.
- `dmax` is accepted by `well_sampling`/`adjust_interval`; in this main version the expansion loop stops when `len(well_samples) >= max_samples` (the `d < dmax` condition is commented out in the original code).
- If no boundary point is found (possible on very small toy inputs), the untouched original `density_bias_sampling` fails when concatenating the empty boundary array. Use an input with enough local structure, or handle that case in a derived version.
- `src/Kmeans.py` is a top-level demonstration script with hard-coded relative paths to the original data layout; it is not imported by `Drilling.py`.
- The separate `Drilling-sampling-ratio/Drilling.py` experiment variant has a different `well_sampling` signature and is not included here.

## Data

The datasets are not included. See [`data/README.md`](data/README.md) for the data used in the paper and where local files were expected.

## Citation

If you use this code, please cite the paper and the archived software release. See [`CITATION.cff`](CITATION.cff); the Zenodo DOI will be added after archiving.

## License

This code is released under the MIT License; see [`LICENSE`](LICENSE).
