# Data

No dataset is redistributed in this repository. The original experiment scripts expected CSV files under `data/idData/` (relative to a parent folder of the script directory).

The four data sets used in the paper are:

| ID | Rows | Features | Data set | Original local file (not committed) |
|---|---:|---:|---|---|
| D1 | 100,000 | 2 | Synthetic | `data/idData/merge.csv` |
| R1 | 245,057 | 3 | Skin segmentation | `data/idData/Skin_NonSkin-24w.csv` |
| R2 | 360,177 | 2 | UrbanGB | `data/idData/urbanGB-36w.csv` |
| R3 | 581,021 | 54 | Covertype | `data/idData/58w.csv` |

All files are headerless CSV with the layout:

```text
id, feature_1, ..., feature_d, reference_label
```

- Column 0 is the row identifier used by the well searches.
- The middle columns are the feature values.
- The last column is the reference class label (or `-1` for noise in the synthetic D1 data).

The original research directory also contained processed copies of these files under `SDDS/idData/`. They were duplicates and are intentionally not part of this release.

Place a dataset outside version control (for example under `data/`; the `.gitignore` excludes CSV files in that folder) and pass its path with `--data` to `examples/run_ddscm.py`.
