"""Check the unified architecture, feature reindexing, CLI imports and reported parameter counts."""
import argparse
import copy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from haamstb.model import HAAMSTB
from haamstb.preprocessing import FlowPreprocessor, feature_fingerprints, split_rows


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def exercise_preprocessing():
    train = pd.DataFrame({"count": [0, 2, np.inf, 4], "service": ["web", "web", "dns", "web"]})
    encoder = FlowPreprocessor(["count"], ["service"], min_frequency=2).fit(train)
    values = encoder.transform(pd.DataFrame({"count": [np.nan, 1e6], "service": ["new", "web"]}))
    np.testing.assert_allclose(values[:, 0], [np.log1p(2) / np.log1p(4), 1], rtol=1e-6)
    np.testing.assert_array_equal(values[:, 1:], [[0, 1], [1, 0]])
    duplicated = np.repeat(np.arange(120), 3)
    groups = feature_fingerprints(pd.DataFrame({"f": duplicated}), ["f"])
    roles = split_rows(duplicated % 2, "group", groups)
    all_rows = np.concatenate(list(roles.values()))
    np.testing.assert_array_equal(np.sort(all_rows), np.arange(len(duplicated)))
    ownership = [set(groups[ix]) for ix in roles.values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(ownership) for b in ownership[i+1:])
    print("Train-only imputation, scaling, unknown categories and disjoint groups passed.", flush=True)


def exercise_model():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    train = torch.rand(41, 101)
    train[:, 0] = 0.4
    test = torch.rand(6, 101)
    for variant in HAAMSTB.VARIANTS:
        model = HAAMSTB(101, 2, variant).fit_bins(train)
        torch.testing.assert_close(model.enc.edges[:, 0], train.amin(0))
        assert model.enc.active[0].count_nonzero() == 0
        logits = model(test)
        assert logits.shape == (6, 2)
        F.cross_entropy(logits, torch.arange(6) % 2).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print("Forward, backward and fitted quantiles passed for all variants.", flush=True)

    model = HAAMSTB(101, 2).fit_bins(train).eval()
    order = torch.randperm(101)
    swapped = copy.deepcopy(model)
    with torch.no_grad():
        for field in ("weight", "edges", "inv_widths", "active"):
            getattr(swapped.enc, field).copy_(getattr(model.enc, field)[order])
        swapped.enc.bias.copy_(model.enc.bias[:, order])
        mixer = model.enc.token_mixer
        swapped.enc.token_mixer.weight.copy_(mixer.weight[:, order])
        embeddings = model.enc.feature_embeddings(test)
        torch.testing.assert_close(mixer(embeddings), swapped.enc.token_mixer(embeddings[:, :, order]),
                                   rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(model(test), swapped(test[:, order]), rtol=1e-5, atol=2e-6)
        raw, smooth = model.attention_weights(test)
        torch.testing.assert_close(smooth, 0.75 / 32 + 0.25 * raw)
        torch.testing.assert_close(smooth.sum(1), torch.ones(len(test)))
    print("Mixer reindexing, end-to-end reindexing and SAP normalization passed.", flush=True)


def entry_points():
    for script in sorted((ROOT / "scripts").glob("*.py")):
        result = subprocess.run([sys.executable, "-I", "-B", str(script), "--help"],
                                cwd=ROOT, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"{script.name} --help failed\n{result.stderr}")
        assert "--help" in result.stdout
    print("Every script imports and displays --help in isolated Python.", flush=True)


def reported_counts():
    cases = [
        (101, 11, "haa", 105635),
        (101, 12, "haa", 105700),
        (79, 9, "haa", 101105),
        (69, 10, "haa", 99170),
        (101, 2, "haa", 105050),
        (101, 2, "post_cbam", 105050),
        (92, 2, "haa", 103250),
        (44, 2, "haa", 93650),
    ]
    failures = []
    for width, classes, variant, expected in cases:
        actual = count(HAAMSTB(width, classes, variant))
        print(f"d={width:3} K={classes:2} {variant:10} {actual:,} parameters", flush=True)
        if actual != expected:
            failures.append(f"d={width}, K={classes}, {variant}: expected {expected:,}, measured {actual:,}")
    if failures:
        raise AssertionError("Reported parameter counts differ:\n" + "\n".join(failures))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    exercise_preprocessing()
    exercise_model()
    entry_points()
    reported_counts()
    print("All offline checks passed.")
