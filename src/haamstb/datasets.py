"""Read the public CSV distributions and construct fixed benchmark partitions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .preprocessing import FlowPreprocessor, feature_fingerprints, split_rows


_MANIFESTS = Path(__file__).resolve().parents[2] / "manifests"
_FOLDERS = {
    "cic17": ("cicids2017", "CIC-IDS2017"),
    "cic18": ("cicids2018", "CIC-IDS2018"),
    "unsw": ("unsw_nb15", "UNSW CSV Files"),
    "rt_iot2022": ("rt_iot2022", "RT-IoT2022"),
}
_CHUNK = 50_000


@dataclass
class FlowDataset:
    x: np.ndarray
    y: np.ndarray
    roles: dict
    labels: list
    normal_idx: int
    preprocessor: FlowPreprocessor

    @property
    def x_base(self):
        return self.x[:, :self.preprocessor.base_width_]

    @property
    def feature_names(self):
        return self.preprocessor.feature_names_


def _prepare(frame, y, roles, labels, normal, numeric, categorical=(), kind=None,
             descriptors=(), min_frequency=100, other_bucket=True):
    encoder = FlowPreprocessor(numeric, categorical, kind, descriptors, min_frequency, other_bucket)
    encoder.fit(frame.iloc[roles["train"]])
    x = np.empty((len(y), len(encoder.feature_names_)), dtype=np.float32)
    for start in range(0, len(y), _CHUNK):
        x[start:start + _CHUNK] = encoder.transform(frame.iloc[start:start + _CHUNK])
    return FlowDataset(x, y, roles, labels, labels.index(normal), encoder)


_CIC_LABELS = {
    "BENIGN": "Benign", "DDOS attack-HOIC": "DDoS HOIC", "DDOS attack-LOIC-UDP": "DDoS LOIC-UDP",
    "DDoS attacks-LOIC-HTTP": "DDoS LOIC-HTTP", "DoS attacks-Hulk": "DoS Hulk",
    "DoS attacks-GoldenEye": "DoS GoldenEye", "DoS attacks-SlowHTTPTest": "DoS Slowhttptest",
    "DoS attacks-Slowloris": "DoS slowloris", "SSH-Bruteforce": "SSH-BruteForce",
    "Infilteration": "Infiltration",
}


def _cic_labels(path):
    header = pd.read_csv(path, nrows=0, encoding="latin1").columns
    col = next((c for c in header if c.strip() == "Label"), None)
    if col is None:
        raise ValueError(f"{path.name} has no CIC label column")
    raw = pd.read_csv(path, usecols=[col], encoding="latin1", dtype=str)[col]
    # Normalize unique strings once. Older exports use several encodings for the dash.
    replacements = {}
    for v in raw.dropna().unique():
        stripped = v.strip()
        if stripped.lower().startswith("web attack") and stripped.lower().endswith("brute force"):
            replacements[v] = "Web Attack-Brute Force"
        else:
            replacements[v] = _CIC_LABELS.get(stripped, stripped)
    return pd.Categorical(raw.map(replacements))


def _read_selected(path, selected, schema):
    """Read only selected rows into memory, retaining the random draw order."""
    ordered = np.sort(selected)
    pieces = []
    for block in pd.read_csv(path, chunksize=_CHUNK, encoding="latin1", low_memory=False):
        lo, hi = ordered.searchsorted([block.index[0], block.index[-1] + 1])
        if lo < hi:
            pieces.append(block.loc[ordered[lo:hi]])
    frame = pd.concat(pieces).loc[selected]
    frame.columns = frame.columns.str.strip()
    frame = frame.rename(columns=schema["input_aliases"])
    if schema["dataset"] == "CICIDS2018":
        frame["Fwd Header Len (dup)"] = frame["Fwd Header Len"]
    missing = set(schema["numeric_columns"]) - set(frame)
    if missing:
        raise ValueError(f"{path.name}: missing CIC predictors {sorted(missing)}")
    return frame[schema["numeric_columns"]].reset_index(drop=True)


def _cic(folder, schema, split, seed):
    files = sorted(folder.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CICFlowMeter CSV files in {folder}")
    numeric = schema["numeric_columns"]
    descriptors = schema["derived_columns"]
    if split in ("temporal", "temporal_id"):
        if schema["dataset"] != "CICIDS2017":
            raise ValueError("Temporal capture splits require CICIDS2017")
        rng = np.random.default_rng(seed)
        frames, targets, day_masks = [], [], []
        early = ("monday", "tuesday", "wednesday")
        late = ("thursday", "friday")
        for path in files:
            name = path.name.lower()
            if not name.startswith(early + late):
                raise ValueError(f"Missing weekday at start of capture filename {path.name}")
            strings = _cic_labels(path)
            rows = np.arange(len(strings))
            if len(rows) > 40_000:
                rows = rng.choice(rows, 40_000, replace=False)
            selected_labels = np.asarray(strings[rows], dtype=object)
            valid = pd.notna(selected_labels) & (selected_labels != "Label")
            rows = rows[valid]
            if len(rows):
                frames.append(_read_selected(path, rows, schema))
                targets.append((selected_labels[valid] != "Benign").astype(np.int64))
                day_masks.append(np.full(len(rows), name.startswith(early)))
        frame = pd.concat(frames, ignore_index=True)
        y = np.concatenate(targets)
        is_early = np.concatenate(day_masks)
        pool = np.flatnonzero(is_early)
        train, val = train_test_split(pool, test_size=.15, stratify=y[pool], random_state=seed)
        roles = {"train": train, "val": val, "test": np.flatnonzero(~is_early)}
        if not len(roles["test"]):
            raise ValueError("The temporal evaluation requires Thursday or Friday captures")
        if split == "temporal_id":
            roles["train"], roles["id_test"] = train_test_split(
                train, test_size=.10, stratify=y[train], random_state=seed)
        return _prepare(frame, y, roles, ["Benign", "Attack"], "Benign", numeric,
                        kind="cic", descriptors=descriptors)

    if split not in ("group", "iid"):
        raise ValueError("CIC multiclass split must be group or iid")
    labels = schema["labels"]
    archived = _MANIFESTS / "splits" / f"{schema['dataset'].lower()}_rows.csv.gz"
    if archived.is_file():
        # Archived cohort of the manuscript tables: capture file, 0-based data row and role.
        plan = pd.read_csv(archived)
        by_name = {p.name: p for p in files}
        missing = sorted(set(plan["capture"]) - set(by_name))
        if missing:
            raise FileNotFoundError(f"Capture files required by {archived.name}: {missing}")
        frames, targets = [], []
        for capture, block in plan.groupby("capture", sort=False):
            rows = block["row"].to_numpy()
            part = _read_selected(by_name[capture], rows, schema)
            part.index = block.index
            frames.append(part)
            strings = np.asarray(_cic_labels(by_name[capture])[rows], dtype=object)
            targets.append(pd.Series(pd.Categorical(strings, categories=labels).codes, index=block.index))
        frame = pd.concat(frames).loc[plan.index].reset_index(drop=True)
        y = pd.concat(targets).loc[plan.index].to_numpy(np.int64)
        if (y < 0).any():
            raise ValueError("Archived rows carry labels outside the manifest label space")
        role = plan[split].to_numpy()
        roles = {k: np.flatnonzero(role == k) for k in ("train", "val", "test")}
        return _prepare(frame, y, roles, labels, "Benign", numeric,
                        kind="cic", descriptors=descriptors)
    codes = [pd.Categorical(_cic_labels(path), categories=labels).codes for path in files]
    offsets = np.cumsum([0] + [len(c) for c in codes])
    all_codes = np.concatenate(codes)
    rng = np.random.default_rng(42)
    n_min = schema["n_min"]
    draws = []
    for index, label in enumerate(labels):
        members = np.flatnonzero(all_codes == index)
        if len(members) < n_min:
            raise ValueError(f"{label}: found {len(members)} rows; benchmark needs {n_min}")
        draws.append(rng.choice(members, n_min, replace=False))
    selected = np.sort(np.concatenate(draws))
    y = all_codes[selected].astype(np.int64)
    frames = []
    for path, start, stop in zip(files, offsets[:-1], offsets[1:]):
        lo, hi = selected.searchsorted([start, stop])
        if lo < hi:
            frames.append(_read_selected(path, selected[lo:hi] - start, schema))
    frame = pd.concat(frames, ignore_index=True)
    groups = feature_fingerprints(frame, numeric) if split == "group" else None
    roles = split_rows(y, split, groups)
    return _prepare(frame, y, roles, labels, "Benign", numeric,
                    kind="cic", descriptors=descriptors)


def _one_file(folder, name):
    files = [p for p in folder.rglob("*") if p.is_file() and p.name.lower() == name.lower()]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one {name} in {folder}; found {len(files)}")
    return files[0]


def _unsw(folder, schema, split):
    blocks = [pd.read_csv(_one_file(folder, f"UNSW_NB15_{role}-set.csv"))
              for role in ("training", "testing")]
    frame = pd.concat(blocks, ignore_index=True)
    numeric, categories = schema["numeric_columns"], schema["categorical_columns"]
    target = "attack_cat"
    if split == "official":
        labels = sorted(frame[target].str.strip().unique().tolist())
        y = pd.Categorical(frame[target].str.strip(), categories=labels).codes.astype(np.int64)
        official_train = np.arange(len(blocks[0]))
        train, val = train_test_split(official_train, test_size=.125,
                                      stratify=y[official_train], random_state=20261104)
        roles = {"train": train, "val": val, "test": np.arange(len(blocks[0]), len(frame))}
        return _prepare(frame, y, roles, labels, "Normal", numeric, categories)
    if split not in ("group", "iid", "binary"):
        raise ValueError("UNSW split must be group, iid, binary or official")
    frame = frame.dropna().loc[lambda f: f.service.astype(str).str.strip().ne("-")].reset_index(drop=True)
    labels = schema["labels"]
    y = pd.Categorical(frame[target].str.strip(), categories=labels).codes.astype(np.int64)
    if (y < 0).any():
        raise ValueError("Unexpected attack category in the service-verified cohort")
    groups = feature_fingerprints(frame, numeric, categories) if split == "group" else None
    roles = split_rows(y, "iid" if split == "binary" else split, groups, validation_folds=7)
    normal = "Normal"
    if split == "binary":
        y = (y != labels.index(normal)).astype(np.int64)
        labels = [normal, "Attack"]
    return _prepare(frame, y, roles, labels, normal, numeric, categories,
                    "unsw", schema["derived_columns"])


def _rt(folder, schema, split):
    if split not in ("group", "standardized"):
        raise ValueError("RT-IoT2022 split must be group or standardized")
    files = [p for p in folder.rglob("*") if p.is_file()
             and p.name.lower() in {"rt_iot2022", "rt_iot2022.csv", "rt-iot2022.csv"}]
    if len(files) == 1:
        frame = pd.read_csv(files[0])
    elif not files:
        with ZipFile(_one_file(folder, "rt-iot2022.zip")) as source:
            [member] = [n for n in source.namelist() if Path(n).name == "RT_IOT2022"]
            with source.open(member) as f:
                frame = pd.read_csv(f)
    else:
        raise ValueError("More than one RT-IoT2022 CSV found")
    target = frame.pop("Attack_type").str.strip()
    frame = frame.drop(columns=["id.orig_p", "id.resp_p"])
    frame = frame.loc[:, ~frame.columns.str.startswith("Unnamed:")]
    categories = schema["categorical_columns"]
    numeric = schema["numeric_columns"]
    if set(frame.columns) != set(numeric + categories):
        raise ValueError("Unexpected RT-IoT2022 fields; compare the CSV with the manifest")
    y = (~target.isin(schema["benign_labels"])).to_numpy(dtype=np.int64)
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=2026)
    fold_id = np.empty(len(frame), dtype=np.int8)
    for i, (_, ix) in enumerate(folds.split(frame, y, groups)):
        fold_id[ix] = i
    pool = np.flatnonzero(fold_id >= 2)
    train, _ = train_test_split(pool, train_size=12000, stratify=target.iloc[pool], random_state=2026)
    roles = {"train": np.sort(train), "val": np.flatnonzero(fold_id == 1), "test": np.flatnonzero(fold_id == 0)}
    if split == "standardized":
        selection = folder / schema["standardized"]["projection_file"]
        if not selection.is_file():
            raise FileNotFoundError(f"The 37-column standardized protocol requires {selection}")
        selected = json.loads(selection.read_text(encoding="utf8"))
        if (not isinstance(selected, list) or len(selected) != 37 or
                len(set(selected)) != 37 or not set(selected) <= set(numeric)):
            raise ValueError("Supply an ordered JSON list of 37 distinct public numeric predictors")
        data = _prepare(frame, y, roles, ["Benign", "Attack"], "Benign", selected, categories)
        if data.x.shape[1] != 44:
            raise ValueError(f"Fitted standardized RT encoding has {data.x.shape[1]} columns; expected 44")
        return data
    return _prepare(frame, y, roles, ["Benign", "Attack"], "Benign", numeric, categories,
                    min_frequency=1, other_bucket=False)


def load_dataset(data_root, dataset, split="group", seed=2026):
    """Read a dataset from its distribution folder. Only temporal draws vary by seed."""
    aliases = {"cicids2017": "cic17", "cicids2018": "cic18", "unsw_nb15": "unsw",
               "rt-iot2022": "rt_iot2022"}
    key = aliases.get(dataset.lower(), dataset.lower())
    if key not in _FOLDERS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {list(_FOLDERS)}")
    names = _FOLDERS[key]
    root = Path(data_root)
    candidates = [root / name for name in names]
    folder = next((p for p in candidates if p.is_dir()), None)
    if folder is None:
        raise FileNotFoundError(f"Expected {names[0]}/ under {root}")
    schema = json.loads((_MANIFESTS / (names[0] + "_schema.json")).read_text(encoding="utf8"))
    if key.startswith("cic"):
        return _cic(folder, schema, split, seed)
    if key == "unsw":
        return _unsw(folder, schema, split)
    return _rt(folder, schema, split)
