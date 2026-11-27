# HAA-MSTB

**Hierarchical Attentive Aggregation with a Multi-Scale Token Backbone for Flow-Based Intrusion Detection**

HAA-MSTB classifies a single network flow from its recorded traffic statistics. This repository includes the PyTorch model, CSV preprocessing, benchmark and deployment drivers, and 16 original result tables from the *Computer Networks* major revision. See [Reproduction coverage](#reproduction-coverage) before comparing a new run against an archived score.

## Quick start

Use Python 3.10 or later. From the repository root, install the dependencies and run the offline checks.

```sh
python -m pip install -r requirements.txt
python scripts/smoke_test.py
python scripts/plot_figures.py --results-dir ./results --figures-dir ./figures/archive
```

The smoke test fits quantile bins, checks gradients for every ablation, permutes the encoder and mixer together, verifies model sizes and invokes every script with `--help`. Plotting the archive requires no dataset or trained weights. The recorded experiments used Python 3.13, PyTorch 2.11 and an NVIDIA GeForce RTX 5070 Ti. Use `--device cpu` to run without CUDA.

## Architecture

Each feature has its own learned 12-channel embedding of its scaled value and 12 train-fitted quantile ramps. A learned projection across feature columns produces 32 latent tokens. Three parallel 1D convolutions with kernel widths 3, 5 and 7 feed a 64-channel fusion layer.

1. Residual channel and spatial attention refines the convolutional features before the bidirectional LSTM. The channel reduction is 8 and the spatial kernel width is 7.
2. Four-head self-attention mixes the contextual token states through a residual connection and layer normalization.
3. A linear scorer pools the tokens with weights `0.75 / 32 + 0.25 × softmax(score / 8)`. The pooled vector feeds a classifier.

For the full model, the number of trainable parameters is `84,720 + 200 × input_width + 65 × classes`. Moving CBAM after the BiLSTM preserves this count.

| Configuration | Inputs | Classes | Trainable parameters |
|---|---:|---:|---:|
| CICIDS2017 | 101 | 11 | 105,635 |
| CICIDS2018 | 101 | 12 | 105,700 |
| UNSW-NB15 | 79 | 9 | 101,105 |
| UNSW-NB15 official control | 69 | 10 | 99,170 |
| RT-IoT2022 archived run | 92 | 2 | 103,250 |
| RT-IoT2022 reduced configuration | 44 | 2 | 93,650 |
| CICIDS2017 binary shift, pre- or post-BiLSTM CBAM | 101 | 2 | 105,050 |

## Dataset setup

Supply the original flow CSVs under the following folders. Preserve CICIDS2017 weekday filenames for the shift study. Keep a single copy of each capture in its dataset directory.

| Folder under `--data-root` | Files | Source |
|---|---|---|
| `cicids2017/` | MachineLearningCVE per-capture CSVs | [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) |
| `cicids2018/` | TrafficForML CICFlowMeter CSVs | [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html) |
| `unsw_nb15/` | `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` | [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |
| `rt_iot2022/` | UCI’s extensionless `RT_IOT2022` CSV, `RT_IOT2022.csv`, or the original `rt-iot2022.zip` | [UCI RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022) |

The four JSON files in [manifests](manifests/) specify the input columns, label rules, categorical encoding and descriptor order. Numerical measurements enter the pipeline as float64. The loader fits medians on training flows, computes the directional descriptors, applies signed `log1p`, fits per-feature min–max bounds on the training partition and clips the final float32 inputs to [0, 1]. UNSW indicator vocabularies use training counts of at least 100 and a per-field other bucket. The archived RT protocol includes all training categories and encodes unseen values as zeros. PLE edges are fitted again for each training run.

## Run Tables 4–8

Run from the repository root. Outputs go to a separate directory per experiment. The commands use training seeds 42, 43 and 44. Most data partitions stay fixed across these seeds. The temporal experiment draws its per-capture sample and its training/validation partition separately for each seed.

| Analysis | Command |
|---|---|
| Tables 4–5, grouped benchmarks | `python scripts/run_main_benchmarks.py --data-root ./data --results-dir ./runs/main --device cuda --datasets cic17 cic18 unsw --splits group` |
| Tables 4–5, random-split controls | `python scripts/run_main_benchmarks.py --data-root ./data --results-dir ./runs/main --device cuda --datasets cic17 cic18 unsw --splits iid` |
| UNSW direct-binary and official 10-class controls | `python scripts/run_main_benchmarks.py --data-root ./data --results-dir ./runs/main --device cuda --datasets unsw --splits binary official --models haa` |
| Table 6, six flow-based comparators and HAA on four datasets | `python scripts/run_sota_comparison.py --data-root ./data --results-dir ./runs/sota --device cuda` |
| Table 7 and Figs. 8–9, shift and placement ablations | `python scripts/run_shift_and_ablation.py --data-root ./data --results-dir ./runs/shift --device cuda --splits temporal_id temporal` |
| Five column layouts | `python scripts/run_permutation_check.py --data-root ./data --results-dir ./runs/order --device cuda` |
| Table 8, latency, throughput and model size | `python scripts/run_deployment_profile.py --data-root ./data --results-dir ./runs/deployment --device cuda --mode paper` |

The main driver includes Random Forest, XGBoost and seven neural baselines. The SOTA driver supplies base features to six flow-adapted comparators and the full feature vector to HAA. The UNSW direct-binary control fits a two-class model. The derived binary metrics collapse a multiclass prediction to normal or attack. The official control preserves the published training/testing boundary and fits the 69-column base representation using a validation holdout within the training file.

For temporal shift, Monday through Wednesday supply training and validation flows. Thursday and Friday supply the shifted test set. `temporal_id` also reserves an in-domain holdout before fitting preprocessing. The reference driver fitted preprocessing before reserving that extra holdout. `temporal` uses the full training allocation. Both protocols record 10-bin ECE, AUROC, AUPRC, interpolated FAR at target TPR and shifted-test performance at the validation cutoff for 90% TPR. Compare models within a named protocol.

Five-layout retraining uses the canonical order, semantic grouping and three random layouts (11, 23, 47). The separate smoke test checks the algebraic reindexing identity on the same fitted parameters.

The deployment driver times model inference plus host output materialization and GPU synchronization. Input preparation occurs outside the timer. It uses actual flows for tabular workloads and synthetic, representation-shaped tensors for the image and text workloads. Batch 1 is reported in milliseconds, batches 64 and 256 in flows/s. Neural model size counts parameter bytes. RF and XGBoost size use serialized fitted estimators. `paper` measures eager and traced HAA, traced neural sequence baselines, CPU classical baselines and MLP, and eager representation-specific comparators. Hardware and execution mode appear in the CSV.

## Figures and result files

```sh
python scripts/plot_figures.py --results-dir ./runs/main --figures-dir ./figures/main
python scripts/plot_figures.py --results-dir ./runs/shift --figures-dir ./figures/shift
```

The plots use CSV inputs. The CICIDS2017 iid HAA run at seed 42 writes the 32-step Integrated Gradients and per-flow SAP entropy inputs. The attribution target is the attack logit margin over the benign logit, with a zero baseline. The SAP plot shows raw and smoothed entropy in nats. The archive contains the top-15 attribution CSV. Generate the entropy observations by running the iid HAA command with `--datasets cic17 --models haa --seeds 42`.

| Archived files under [results](results/) | Contents |
|---|---|
| `extra_benchmarks_per_seed.csv`, `sota_4datasets_per_seed.csv`, `sota_group_cic17_unsw.csv` | Main HAA benchmarks, UNSW controls and flow-comparator scores |
| `final_shift_ablation_and_sota.csv`, `shift_100tr_8variants.csv`, `shift_reliability_bins.csv` | Distinct shift protocols and calibration-bin counts |
| `final_perm_5orders.csv` | Accuracy by layout and training seed |
| `final_efficiency.csv`, `sota_deployment_table8.csv` | Original model-side measurements |
| `cm_*_3seed_mean.csv`, `cm_*_s42.csv`, `ig_top15.csv` | Mean and single-seed confusion matrices, plus CICIDS2017 attributions |

Recomputed classification summaries report arithmetic means and sample standard deviations. Per-seed records include the input width, split sizes, model, and training settings. Supply a new results directory when changing an experiment configuration.

## Reproduction coverage

- **CICIDS partitions.** The grouped and random-split CICIDS cohorts of Tables 4–6 are read from the archived row lists in [manifests/splits](manifests/splits/). Each list gives the capture file, the 0-based data row and the split role of every sampled flow (16,577 for CICIDS2017 and 20,760 for CICIDS2018), so the loaders rebuild the archived partitions: 11,688 / 1,738 / 3,151 and 13,665 / 3,268 / 3,827 training, validation and test flows. Without these files the loaders fall back to a deterministic reconstruction with different membership. CICIDS2018 TrafficForML exposes 77 distinct retained measurements after identifier removal. The release aligns it to the 78-column CIC schema by repeating the forward header length at the recorded duplicate coordinate; this alignment remains unverified against the archived feature arrays. The archived mean confusion matrices total 3,316, 4,152 and 23,271 flows for CICIDS2017, CICIDS2018 and UNSW, respectively. These totals correspond to the random-split controls.
- **UNSW-NB15.** On the public CSVs the nine-class grouped loader produced 80,135 training, 12,757 validation and 23,460 test flows with 79 features. The iid and direct-binary tests have 23,271 flows. The official test has 82,332 flows and 69 features. The training/validation subdivision is reconstructed. Matching the reported train–test overlap count does not establish individual row membership. The archive has placeholder zeros for some control precision/F1 fields and stores binary accuracy in the official control’s `prec_w` column. New runs compute weighted precision, weighted F1 and binary accuracy independently.
- **RT-IoT2022.** The archived three-seed scores use an unrestricted train-fitted vocabulary with 79 numeric measurements and 13 indicators, giving 92 inputs. The reduced specification uses 37 measurements plus seven indicators. The reference sources did not identify the ordered 37-column selection. To evaluate that specification, supply the verified list in `data/rt_iot2022/standardized_numeric_columns.json` and run the SOTA driver with `--datasets rt_iot2022 --splits standardized --models haa`. The loader checks the resulting width. The smoke test verifies both model sizes independently of the data.
- **Table 4–5 baselines.** The revision sources specify HAA training and provide classical and neural profiling configurations. Exact historical classification settings for every conventional baseline were unavailable. The release labels these comparisons as common-schedule baselines, including the independently implemented single-scale CNN-BiLSTM control.
- **Table 8 backbones.** The deployment scripts referenced two unavailable modules. The independent FLSPPMRXt image workload has 26,645,195 parameters versus 33,483,467 in the archived row. FNet+MAF has 88,445,966 versus 86,087,439. The profiler marks both as independent reconstructions. The Table 6 flow-adapted FLSPPMRXt and MAF-Flow have their own implementations. Absolute timing depends on hardware, software and warm-up.

## Citation

```bibtex
@unpublished{li2026haamstb,
  author = {Tong Li and Wencheng Yang and Yan Li},
  title  = {{HAA-MSTB}: Hierarchical Attentive Aggregation with a Multi-Scale Token Backbone for Flow-Based Intrusion Detection},
  year   = {2026},
  note   = {Manuscript under revision at Computer Networks}
}
```

Code is distributed under the [MIT License](LICENSE). Cite the corresponding dataset providers when using their data.
