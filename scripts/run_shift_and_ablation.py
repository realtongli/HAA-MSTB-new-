"""CICIDS2017 temporal and attack-family shift, ablations and calibration (Table 7)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import load_dataset
from haamstb.experiments import VARIANTS, common_parser, run_one, summarize


SHIFT_SOTA = ("MLP-Mixer", "CNN-LSTM", "FLSPPMRXt", "MAF-Flow")


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--splits", nargs="+", choices=("temporal_id", "temporal"),
                        default=["temporal_id", "temporal"],
                        help="temporal_id reserves a 10%% in-domain test set; temporal uses full training")
    parser.add_argument("--models", nargs="+", choices=(*VARIANTS, *SHIFT_SOTA),
                        help="default: eight ablations on both splits and four SOTA models on temporal_id")
    args = parser.parse_args()
    for seed in args.seeds:
        for split in args.splits:
            data = load_dataset(args.data_root, "cic17", split, seed=seed)
            models = args.models or ((*VARIANTS, *SHIFT_SOTA) if split == "temporal_id" else VARIANTS)
            for name in models:
                run_one(args, "shift", "cic17", split, data, name, seed)
    summarize(args.results_dir, "shift")


if __name__ == "__main__":
    main()
