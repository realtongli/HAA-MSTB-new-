"""Evaluate six flow-based comparators and HAA-MSTB on four datasets (Table 6)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import load_dataset
from haamstb.experiments import SOTA, common_parser, run_one, summarize


def main():
    parser = common_parser(__doc__)
    datasets = ("cic17", "cic18", "unsw", "rt_iot2022")
    parser.add_argument("--datasets", nargs="+", choices=datasets, default=datasets)
    parser.add_argument("--splits", nargs="+", choices=("group", "iid", "standardized"),
                        default=["group", "iid"],
                        help="RT supports group and the separate 44-column standardized protocol")
    parser.add_argument("--models", nargs="+", choices=(*SOTA, "haa"), default=(*SOTA, "haa"))
    args = parser.parse_args()
    tasks = [(dataset, split) for dataset in args.datasets for split in args.splits
             if (dataset == "rt_iot2022" and split in ("group", "standardized"))
             or (dataset != "rt_iot2022" and split in ("group", "iid"))]
    if not tasks:
        parser.error("no matching protocols: RT uses group/standardized; CIC and UNSW use group/iid")
    for dataset, split in tasks:
        data = load_dataset(args.data_root, dataset, split)
        for name in args.models:
            for seed in args.seeds:
                run_one(args, "sota", dataset, split, data, name, seed)
    summarize(args.results_dir, "sota")


if __name__ == "__main__":
    main()
