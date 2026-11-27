"""Retrain with five fixed layouts of the CICIDS2017 iid features."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from haamstb.datasets import load_dataset
from haamstb.experiments import cic17_display_names, common_parser, run_one, summarize


def semantic_order(names):
    families = [("port",), ("iat", "duration", "active", "idle"),
                ("flag", "psh", "urg", "syn", "ack", "rst", "cwe", "ece", "fin"),
                ("/s", "rate", "bulk", "subflow", "ratio", "asymmetry", "share", "fraction"),
                ("win", "header", "seg", "act_data"), ("len", "size", "byte", "packet", "pkt")]

    def group(name):
        lower = name.lower()
        return next((i for i, terms in enumerate(families) if any(term in lower for term in terms)),
                    len(families))

    return np.argsort([group(name) for name in names], kind="stable")


def main():
    parser = common_parser(__doc__)
    args = parser.parse_args()
    data = load_dataset(args.data_root, "cic17", "iid")
    width = data.x.shape[1]
    study_names = cic17_display_names(data.feature_names)
    layouts = [("Canonical", np.arange(width)), ("Semantic", semantic_order(study_names))]
    layouts.extend((f"Random_{s}", np.random.default_rng(s).permutation(width)) for s in (11, 23, 47))
    for layout in layouts:
        for seed in args.seeds:
            run_one(args, "permutation", "cic17", "iid", data, "haa", seed, layout=layout)
    summarize(args.results_dir, "permutation")


if __name__ == "__main__":
    main()
