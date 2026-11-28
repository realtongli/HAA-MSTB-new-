"""Within-family chronological windows of CICIDS2017: false alarms under a pure time gap."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import WITHIN_FAMILY_WINDOWS, load_within_family
from haamstb.experiments import VARIANTS, common_parser, run_one, summarize


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--windows", nargs="+", choices=WITHIN_FAMILY_WINDOWS, default=list(WITHIN_FAMILY_WINDOWS))
    parser.add_argument("--models", nargs="+", choices=(*VARIANTS, "XGBoost"),
                        default=["haa", "post_cbam", "gap", "XGBoost"])
    args = parser.parse_args()
    for window in args.windows:
        data = load_within_family(args.data_root, window)
        for seed in args.seeds:
            for name in args.models:
                # The training, validation, holdout and test windows follow capture time.
                run_one(args, "within_family", "cic17", f"temporal_within_{window}", data, name, seed)
    summarize(args.results_dir, "within_family")


if __name__ == "__main__":
    main()
