"""Main multiclass benchmarks and direct-binary/official UNSW-NB15 controls."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import load_dataset
from haamstb.experiments import BASELINES, common_parser, run_one, summarize


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("cic17", "cic18", "unsw"),
                        default=["cic17", "cic18", "unsw"])
    parser.add_argument("--splits", nargs="+", choices=("group", "iid", "binary", "official"),
                        default=["group", "iid", "binary", "official"])
    parser.add_argument("--models", nargs="+", choices=("haa", *BASELINES), default=["haa"],
                        help="default: HAA; the baselines of the benchmark table are produced by "
                             "run_historical_baselines.py, and the listed common-schedule baselines "
                             "are optional")
    parser.add_argument("--skip-interpretability", action="store_true",
                        help="skip CICIDS2017 iid seed-42 Integrated Gradients and SAP diagnostics")
    args = parser.parse_args()
    tasks = [(dataset, split) for dataset in args.datasets for split in args.splits
             if dataset == "unsw" or split in ("group", "iid")]
    if not tasks:
        parser.error("binary and official controls require --datasets unsw")
    for dataset, split in tasks:
        data = load_dataset(args.data_root, dataset, split)
        for name in args.models:
            for seed in args.seeds:
                explain = (dataset, split, name, seed) == ("cic17", "iid", "haa", 42)
                run_one(args, "main", dataset, split, data, name, seed,
                        interpret=explain and not args.skip_interpretability)
    summarize(args.results_dir, "main")


if __name__ == "__main__":
    main()
