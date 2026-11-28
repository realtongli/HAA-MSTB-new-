"""Unseen attack-family shift on CICIDS2017 and CICIDS2018: ablations, comparators and calibration."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import load_dataset
from haamstb.experiments import VARIANTS, common_parser, run_one, summarize


SHIFT_SOTA = ("MLP-Mixer", "CNN-LSTM", "FLSPPMRXt", "MAF-Flow")
# The CICIDS2017 XGBoost reference was fitted on the full Monday-Wednesday training allocation.
DEFAULT_MODELS = {
    ("cic17", "temporal_id"): (*VARIANTS, *SHIFT_SOTA),
    ("cic17", "temporal"): (*VARIANTS, "XGBoost"),
    ("cic18", "temporal"): ("haa", "post_cbam", *SHIFT_SOTA, "XGBoost"),
}


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("cic17", "cic18"), default=["cic17", "cic18"])
    parser.add_argument("--splits", nargs="+", choices=("temporal_id", "temporal"),
                        default=["temporal_id", "temporal"],
                        help="temporal_id reserves a 10%% in-domain test set (CICIDS2017 only); "
                             "temporal uses the full training allocation")
    parser.add_argument("--models", nargs="+", choices=(*VARIANTS, *SHIFT_SOTA, "XGBoost"),
                        help="default: the models reported for each dataset and split")
    args = parser.parse_args()
    for seed in args.seeds:
        for dataset in args.datasets:
            for split in args.splits:
                if (dataset, split) not in DEFAULT_MODELS:
                    continue
                data = load_dataset(args.data_root, dataset, split, seed=seed)
                for name in args.models or DEFAULT_MODELS[dataset, split]:
                    run_one(args, "shift", dataset, split, data, name, seed)
    summarize(args.results_dir, "shift")


if __name__ == "__main__":
    main()
