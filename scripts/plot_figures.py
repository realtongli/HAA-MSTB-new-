"""Render benchmark figures from archived summaries or a new experiment directory."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def matrix_plot(table):
    fig, ax = plt.subplots(figsize=(max(4.5, len(table) * .85), max(3.8, len(table) * .7)))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(table)), table.index)
    ax.set(xlabel="Predicted class", ylabel="True class")
    mid = table.to_numpy().max() / 2
    for (i, j), val in np.ndenumerate(table.to_numpy()):
        label = f"{val:.1f}".removesuffix(".0")
        ax.text(j, i, label, ha="center", va="center", fontsize=8,
                color="white" if val > mid else "black")
    fig.colorbar(image, ax=ax, label="Flow count")
    return fig


def calibration(frame):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name, group in frame.groupby("model", sort=False):
        means = group.groupby("bin")[["conf", "emp"]].mean()
        ax.plot(means.conf, means.emp, marker="o", ms=4, label=name)
    ax.set(xlabel="Mean predicted attack probability", ylabel="Observed attack fraction",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)
    return fig


def attribution(frame):
    if "mean_abs_ig" in frame:
        frame = frame.nlargest(15, "mean_abs_ig")
    frame = frame.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.8))
    y = np.arange(len(frame))
    ax.barh(y + .19, frame.atk_ig, .38, color="#a54d3d", label="Attack")
    ax.barh(y - .19, frame.ben_ig, .38, color="#477f81", label="Benign")
    ax.set_yticks(y, frame.feature)
    ax.set_xlabel("Mean absolute integrated gradient")
    ax.legend(frameon=False)
    return fig


def entropy(frame):
    panels = [("entropy", "Learned"), ("smoothed_entropy", "After smoothing")]
    if "selective_entropy" in frame:
        # Softmax of the SAP scores without the temperature, as in the manuscript figure.
        panels.insert(0, ("selective_entropy", "Selective scores"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4), sharex=True)
    for ax, (col, title) in zip(axes, panels):
        edges = np.linspace(max(0, frame[col].min() - .01), np.log(32) + .01, 30)
        for group, sub in frame.groupby("class_group"):
            ax.hist(sub[col], bins=edges, density=True, alpha=.55, label=group)
        ax.set(title=title, xlabel="Attention entropy (nats)", ylabel="Density")
        ax.axvline(np.log(32), color="gray", ls="--", lw=1)
        ax.legend(frameon=False)
    return fig


def shift_plot(frame):
    fig, ax = plt.subplots(figsize=(8, max(3.8, .46 * frame.model.nunique())))
    g = frame.groupby("model", sort=False)[["auroc", "auprc"]]
    mean, sd = g.mean(), g.std().fillna(0)
    y = np.arange(len(mean))
    for offset, metric, color in [(-.18, "auroc", "#46758a"), (.18, "auprc", "#a54d3d")]:
        ax.barh(y + offset, mean[metric], .34, xerr=sd[metric], capsize=2,
                color=color, label=metric.upper())
    ax.set_yticks(y, mean.index)
    ax.set_xlabel("Score (%) · mean and sample standard deviation across seeds")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.15), ncols=2, frameon=False)
    return fig


def render(source, out, fmt):
    written = 0

    def save(fig, stem):
        nonlocal written
        target = out / stem
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(target.with_suffix("." + fmt), dpi=220, bbox_inches="tight")
        plt.close(fig)
        written += 1

    for path in sorted(source.glob("cm_*.csv")):
        save(matrix_plot(pd.read_csv(path, index_col=0)), path.stem)
    for filename, plot in [("shift_reliability_bins.csv", calibration), ("ig_top15.csv", attribution),
                           ("shift_100tr_8variants.csv", shift_plot)]:
        path = source / filename
        if path.is_file():
            save(plot(pd.read_csv(path)), path.stem)
    path = source / "final_shift_ablation_and_sota.csv"
    if path.is_file():
        for block, df in pd.read_csv(path).groupby("block"):
            save(shift_plot(df), "shift_id_" + block)
    path = source / "shift_per_seed.csv"
    if path.is_file():
        df = pd.read_csv(path)
        for split, sub in df.groupby("split"):
            save(shift_plot(sub), "shift_" + split)

    grouped_matrices = {}
    for path in sorted((source / "diagnostics").rglob("*.csv")):
        if path.name not in {"confusion.csv", "confusion_binary.csv", "calibration.csv", "sap.csv", "ig.csv"}:
            continue
        df = pd.read_csv(path)
        if path.name.startswith("confusion"):
            labels = df["true_label"].drop_duplicates()
            counts = df.pivot(index="true_label", columns="pred_label", values="count")
            matrix = counts.reindex(index=labels, columns=labels).fillna(0)
            group = path.parent.parent.relative_to(source) / path.stem
            grouped_matrices.setdefault(group, []).append(matrix)
            fig = matrix_plot(matrix)
        elif path.name == "calibration.csv":
            fig = calibration(df.assign(model=path.parent.parent.name))
        elif path.name == "ig.csv":
            fig = attribution(df)
        else:
            fig = entropy(df)
        save(fig, path.relative_to(source).with_suffix(""))
    for stem, matrices in grouped_matrices.items():
        if len(matrices) > 1:
            mean = sum(matrices[1:], matrices[0].copy()) / len(matrices)
            save(matrix_plot(mean), stem.with_name(f"{stem.name}_{len(matrices)}seed_mean"))
    if not written:
        raise SystemExit(f"No figure inputs found under {source}.")
    print(f"Wrote {written} {fmt.upper()} figures to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    args = parser.parse_args()
    render(args.results_dir, args.figures_dir, args.format)
