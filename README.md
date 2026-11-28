# HAA-MSTB

**Hierarchical Attentive Aggregation with a Multi-Scale Token Backbone for Flow-Based Intrusion Detection**

HAA-MSTB classifies a single network flow from its recorded traffic statistics. This repository contains the PyTorch model, the preprocessing pipeline, the experiment scripts and the archived results.

## Installation

Use Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

The experiments were run with Python 3.13, PyTorch 2.11 and an NVIDIA GeForce RTX 5070 Ti. Add `--device cpu` to run without CUDA.

## Data

Place the original flow CSVs under `--data-root`:

| Folder | Files | Source |
|---|---|---|
| `cicids2017/` | MachineLearningCVE CSVs, and `GeneratedLabelledFlows.zip` for the within-family windows | [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) |
| `cicids2018/` | TrafficForML CSVs | [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html) |
| `unsw_nb15/` | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |
| `rt_iot2022/` | `RT_IOT2022` CSV or `rt-iot2022.zip` | [UCI RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022) |

The schemas in [manifests](manifests/) define the input columns and label rules, and [manifests/splits](manifests/splits/) holds the row lists of the CICIDS partitions and of the within-family windows.

## Usage

```sh
# HAA-MSTB on the duplicate-disjoint (group) and random (iid) splits and the UNSW-NB15 controls
python scripts/run_main_benchmarks.py --data-root ./data --results-dir ./runs/main

# Random Forest, XGBoost and the six neural baselines of the benchmark table (needs TensorFlow)
python scripts/run_historical_baselines.py --data-root ./data --results-dir ./runs/baselines

# XGBoost on the official UNSW-NB15 training and testing files
python scripts/run_unsw_official_xgboost.py --data-root ./data --results-dir ./runs/unsw_official

# comparison with the re-implemented flow detectors on four datasets
python scripts/run_sota_comparison.py --data-root ./data --results-dir ./runs/sota

# unseen attack-family shift on CICIDS2017 and CICIDS2018, component and placement ablations
python scripts/run_shift_and_ablation.py --data-root ./data --results-dir ./runs/shift

# chronological windows within single attack families of CICIDS2017
python scripts/run_within_family.py --data-root ./data --results-dir ./runs/within_family

# column-order check
python scripts/run_permutation_check.py --data-root ./data --results-dir ./runs/order

# latency, throughput and model size
python scripts/run_deployment_profile.py --data-root ./data --results-dir ./runs/deployment --mode paper

# figures from result CSVs
python scripts/plot_figures.py --results-dir ./results --figures-dir ./figures
```

All experiments use training seeds 42, 43 and 44. The archived per-seed results are in [results](results/).

## Citation

```bibtex
@unpublished{li2026haamstb,
  author = {Tong Li and Wencheng Yang and Yan Li},
  title  = {{HAA-MSTB}: Hierarchical Attentive Aggregation with a Multi-Scale Token Backbone for Flow-Based Intrusion Detection},
  year   = {2026},
  note   = {Manuscript under revision at Computer Networks}
}
```

Released under the [MIT License](LICENSE). Please also cite the dataset providers.
