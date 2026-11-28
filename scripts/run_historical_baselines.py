"""Classical and neural baselines of the multi-class benchmark table (requires TensorFlow)."""

import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import load_dataset
from haamstb.experiments import common_parser, save_csv
from haamstb.historical_baselines import (
    CLASSICAL, NEURAL, deterministic_backend, fit_classical, minmax_inputs, signed_log_inputs,
    train_neural,
)


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("cic17", "cic18", "unsw"),
                        default=["cic17", "cic18", "unsw"])
    parser.add_argument("--splits", nargs="+", choices=("group", "iid"), default=["group"])
    parser.add_argument("--models", nargs="+", choices=(*CLASSICAL, *NEURAL), default=[*CLASSICAL, *NEURAL])
    args = parser.parse_args()
    device = torch.device(args.device)
    deterministic_backend(device)
    rows = []
    for dataset in args.datasets:
        for split in args.splits:
            data = load_dataset(args.data_root, dataset, split, keep_raw=dataset != "unsw")
            train = data.roles["train"]
            if dataset == "unsw":
                neural_x = classical_x = data.x_base
            else:
                neural_x, classical_x = minmax_inputs(data.raw, train), signed_log_inputs(data.raw, train)
            test_y = data.y[data.roles["test"]]
            for name in args.models:
                for seed in args.seeds:
                    params = best_epoch = None
                    if name in NEURAL:
                        proba, params, best_epoch = train_neural(NEURAL[name], seed, neural_x, data.y,
                                                                 data.roles, device)
                    else:
                        proba = fit_classical(name, seed, classical_x, data.y, data.roles)
                    pred = proba.argmax(1)
                    prec, rec, f1, _ = precision_recall_fscore_support(test_y, pred, average="weighted",
                                                                       zero_division=0)
                    rows.append(dict(dataset=dataset, split=split, model=name, seed=seed, n_test=len(test_y),
                                     input_dim=neural_x.shape[1], params=params, best_epoch=best_epoch,
                                     acc=100 * (pred == test_y).mean(), prec_w=100 * prec, rec_w=100 * rec,
                                     f1_w=100 * f1))
                    print(f"{dataset} {split} {name} seed={seed} acc={rows[-1]['acc']:.2f}%", flush=True)
                    save_csv(pd.DataFrame(rows), args.results_dir / "historical_baselines_per_seed.csv")
    frame = pd.DataFrame(rows)
    stats = frame.groupby(["dataset", "split", "model"], sort=False)[["acc", "prec_w", "rec_w", "f1_w"]]
    summary = stats.agg(["mean", "std"])
    summary.columns = [f"{field}_{stat}" for field, stat in summary.columns]
    save_csv(summary.reset_index(), args.results_dir / "historical_baselines_summary.csv")


if __name__ == "__main__":
    main()
