"""Training-fitted transforms and duplicate-disjoint holdouts for flow tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def cic_ratios(values):
    """The 23 descriptors in the order recorded in the CIC manifests."""
    f, b = values["Tot Fwd Pkts"], values["Tot Bwd Pkts"]
    fb, bb = values["TotLen Fwd Pkts"], values["TotLen Bwd Pkts"]
    duration = values["Flow Duration"]
    packets, size = f + b, fb + bb

    def div(a, denominator):
        return a / np.maximum(denominator, 1.0)

    features = [div(f - b, packets), div(fb - bb, size), div(size, packets)]
    for side, count, opposite, payload in (("Fwd", f, b, fb), ("Bwd", b, f, bb)):
        smallest = values[f"{side} Pkt Len Min"]
        largest = values[f"{side} Pkt Len Max"]
        header = values[f"{side} Header Len"]
        interval = values[f"{side} IAT Tot"]
        features.extend([
            div(header, count), div(header, payload + header),
            div(payload - largest - smallest, count - 2), div(largest, payload),
            div(interval, duration), duration - interval,
            interval - values[f"{side} IAT Max"], div(count, opposite),
        ])
    features.extend([
        values["Pkt Len Mean"] * (packets + 1) - size,
        values["Pkt Size Avg"] * packets - size,
        values["Fwd Pkt Len Max"] - values["Bwd Pkt Len Max"],
        div(values["Flow IAT Max"], duration),
    ])
    return np.column_stack(features)


def unsw_ratios(values):
    """Fourteen paired-direction quantities, eight side statistics, two flow rates."""
    values = {name: np.maximum(x, 0) for name, x in values.items()}

    def div(a, denominator):
        return np.divide(a, denominator, out=np.zeros_like(a), where=denominator > 0)

    features = []
    for suffix in ("pkts", "bytes", "load", "loss", "inpkt", "jit", "mean"):
        source, destination = values["s" + suffix], values["d" + suffix]
        total = source + destination
        features.extend([total, div(source - destination, total)])
    for side in ("s", "d"):
        size = values[side + "bytes"]
        mean = div(size, values[side + "pkts"])
        load = div(8 * size, values["dur"])
        features.extend([
            mean, mean - values[side + "mean"], load,
            np.log1p(load) - np.log1p(values[side + "load"]),
        ])
    rate = div(values["spkts"] + values["dpkts"], values["dur"])
    features.extend([rate, np.log1p(rate) - np.log1p(values["rate"])])
    return np.column_stack(features)


def numeric_frame(frame, columns):
    clean = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    return clean.astype("float64").replace([np.inf, -np.inf], np.nan)


def category_values(series):
    return series.astype("string").str.strip().fillna("<missing>")


def feature_fingerprints(frame, numeric, categorical=()):
    """Hash rounded signed-log predictors and literal categories, excluding the target."""
    key = signed_log(numeric_frame(frame, numeric)).round(2)
    key = key.mask(key.eq(0), 0.0)  # Both signs of zero represent the same value.
    for col in categorical:
        key[col] = category_values(frame[col])
    return pd.util.hash_pandas_object(key, index=False).to_numpy()


def split_rows(y, split, groups=None, validation_folds=8):
    """Use fixed outer/inner seeds and reserve the first fold of each grouped split."""
    rows = np.arange(len(y))
    if split == "group":
        if groups is None:
            raise ValueError("Group splitting requires a fingerprint for every row")
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=20261104)
        pool, test = next(outer.split(rows, y, groups))
        inner = StratifiedGroupKFold(validation_folds, shuffle=True, random_state=20261105)
        train_rel, val_rel = next(inner.split(pool, y[pool], groups[pool]))
        train, val = pool[train_rel], pool[val_rel]
    elif split == "iid":
        pool, test = train_test_split(rows, test_size=.2, stratify=y, random_state=20261104)
        train, val = train_test_split(pool, test_size=1 / validation_folds,
                                     stratify=y[pool], random_state=20261105)
    else:
        raise ValueError(f"Unknown split {split!r}")
    return {"train": train, "val": val, "test": test}


class FlowPreprocessor:
    """Retain fitted statistics so exactly the same transform can be used on new flows."""

    def __init__(self, numeric, categorical=(), ratio_kind=None, ratio_names=(),
                 min_frequency=100, other_bucket=True):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.ratio_kind = ratio_kind
        self.ratio_names = list(ratio_names)
        self.min_frequency = min_frequency
        self.other_bucket = other_bucket

    def _continuous(self, raw):
        x = raw.fillna(self.medians_).to_numpy(dtype=np.float64)
        if self.ratio_kind is None:
            return signed_log(x)
        calculators = {"cic": cic_ratios, "unsw": unsw_ratios}
        columns = {name: x[:, i] for i, name in enumerate(self.numeric)}
        extra = calculators[self.ratio_kind](columns)
        if extra.shape[1] != len(self.ratio_names):
            raise ValueError("Ratio schema does not match the descriptors")
        continuous = signed_log(np.column_stack((x, extra)))
        if self.ratio_kind == "cic":
            # The reported CICIDS runs stored the signed-log features as float32 before scaling.
            continuous = continuous.astype(np.float32).astype(np.float64)
        return continuous

    def fit(self, training):
        if training.empty:
            raise ValueError("Training rows are required")
        raw = numeric_frame(training, self.numeric)
        self.medians_ = raw.median().fillna(0.0)
        continuous = self._continuous(raw)
        self.low_ = continuous.min(axis=0)
        span = continuous.max(axis=0) - self.low_
        self.span_ = np.where(span > 0, span, 1.0)
        self.vocabularies_ = {}
        names = list(self.numeric)
        for column in self.categorical:
            counts = category_values(training[column]).value_counts()
            kept = sorted(counts[counts >= self.min_frequency].index.tolist())
            if self.other_bucket:
                kept = [v for v in kept if v != "<other>"] + ["<other>"]
            self.vocabularies_[column] = kept
            names.extend(f"{column}={value}" for value in kept)
        self.base_width_ = len(names)
        self.feature_names_ = names + self.ratio_names
        return self

    def transform(self, frame):
        continuous = self._continuous(numeric_frame(frame, self.numeric))
        scaled = np.clip((continuous - self.low_) / self.span_, 0, 1).astype(np.float32)
        base_width = len(self.numeric)
        blocks = [scaled[:, :base_width]]
        for column, categories in self.vocabularies_.items():
            codes = pd.Categorical(category_values(frame[column]), categories=categories).codes
            block = np.zeros((len(frame), len(categories)), dtype=np.float32)
            if self.other_bucket:
                block[np.arange(len(frame)), np.where(codes < 0, len(categories) - 1, codes)] = 1
            else:
                known = np.flatnonzero(codes >= 0)
                block[known, codes[known]] = 1
            blocks.append(block)
        blocks.append(scaled[:, base_width:])
        return np.column_stack(blocks)
