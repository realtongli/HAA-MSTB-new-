"""XGBoost reference on the official UNSW-NB15 training and testing files (ten classes)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import load_dataset
from haamstb.experiments import common_parser, save_csv


def main():
    args = common_parser(__doc__).parse_args()
    from xgboost import XGBClassifier

    data = load_dataset(args.data_root, "unsw", "official")
    x, y, roles = data.x_base, data.y, data.roles
    rows = []
    for seed in args.seeds:
        model = XGBClassifier(n_estimators=200, learning_rate=.1, max_depth=6, subsample=.85,
                              colsample_bytree=.85, tree_method="hist", max_bin=128, n_jobs=3,
                              objective="multi:softprob", eval_metric="mlogloss",
                              early_stopping_rounds=15, random_state=seed)
        model.fit(x[roles["train"]], y[roles["train"]], eval_set=[(x[roles["val"]], y[roles["val"]])],
                  verbose=False)
        pred = model.predict_proba(x[roles["test"]]).argmax(1)
        rows.append(dict(dataset="unsw", split="official", model="XGBoost", seed=seed, input_dim=x.shape[1],
                         n_test=len(pred), acc=100 * np.mean(pred == y[roles["test"]])))
        print(f"unsw official XGBoost seed={seed} acc={rows[-1]['acc']:.2f}%", flush=True)
    save_csv(pd.DataFrame(rows), args.results_dir / "unsw_official_xgboost_per_seed.csv")


if __name__ == "__main__":
    main()
