"""Read the public CSV distributions and construct fixed benchmark partitions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .preprocessing import FlowPreprocessor, feature_fingerprints, numeric_frame, split_rows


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
    raw: np.ndarray | None = None  # numeric fields before imputation, kept on request
    base: np.ndarray | None = None  # comparator inputs of the CICIDS benchmark tables

    @property
    def x_base(self):
        if self.base is not None:
            return self.base
        return self.x[:, :self.preprocessor.base_width_]

    @property
    def feature_names(self):
        return self.preprocessor.feature_names_


def _prepare(frame, y, roles, labels, normal, numeric, categorical=(), kind=None,
             descriptors=(), min_frequency=100, other_bucket=True, fit_rows=None, keep_raw=False,
             plain_base=False):
    fit = frame.iloc[roles["train"] if fit_rows is None else fit_rows]
    encoder = FlowPreprocessor(numeric, categorical, kind, descriptors, min_frequency, other_bucket).fit(fit)
    x = np.empty((len(y), len(encoder.feature_names_)), dtype=np.float32)
    for start in range(0, len(y), _CHUNK):
        x[start:start + _CHUNK] = encoder.transform(frame.iloc[start:start + _CHUNK])
    raw = numeric_frame(frame, numeric).to_numpy() if keep_raw else None
    base = None
    if plain_base:
        # The comparators of the CICIDS benchmark tables received the signed-log fields scaled
        # in float64, without the descriptors and the float32 storage step of the HAA front end.
        plain = FlowPreprocessor(numeric).fit(fit)
        base = np.concatenate([plain.transform(frame.iloc[s:s + _CHUNK]) for s in range(0, len(y), _CHUNK)])
    return FlowDataset(x, y, roles, labels, labels.index(normal), encoder, raw, base)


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
    missing = set(schema["numeric_columns"]) - set(frame)
    if missing:
        raise ValueError(f"{path.name}: missing CIC predictors {sorted(missing)}")
    return frame[schema["numeric_columns"]].reset_index(drop=True)


_CIC18_EARLY = ("Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018")
_CIC18_LATE = ("Wednesday-21-02-2018", "Thursday-22-02-2018", "Friday-23-02-2018",
               "Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018")


def _cic18_unseen(files, schema, seed, cap=35_000):
    """Week 1 (brute force and DoS) for training, Weeks 2-3 (DDoS, web, infiltration, bot) for test."""
    by_day = {path.name.split("_")[0]: path for path in files}
    missing = [day for day in _CIC18_EARLY + _CIC18_LATE if day not in by_day]
    if missing:
        raise FileNotFoundError(f"CICIDS2018 captures required by the unseen-family split: {missing}")
    rng = np.random.default_rng(seed)
    frames, targets, early = [], [], []
    for days, is_early in ((_CIC18_EARLY, True), (_CIC18_LATE, False)):
        for day in days:
            path = by_day[day]
            strings = np.asarray(_cic_labels(path), dtype=object)
            rows = np.flatnonzero(strings != "Label")
            if len(rows) > cap:
                rows = rows[rng.choice(len(rows), cap, replace=False)]
            frames.append(_read_selected(path, rows, schema))
            targets.append((strings[rows] != "Benign").astype(np.int64))
            early.append(np.full(len(rows), is_early))
    frame = pd.concat(frames, ignore_index=True)
    y = np.concatenate(targets)
    is_early = np.concatenate(early)
    pool = np.flatnonzero(is_early)
    train, val = train_test_split(pool, test_size=.15, stratify=y[pool], random_state=seed)
    roles = {"train": train, "val": val, "test": np.flatnonzero(~is_early)}
    return _prepare(frame, y, roles, ["Benign", "Attack"], "Benign", schema["numeric_columns"],
                    kind="cic", descriptors=schema["derived_columns"])


def _cic(folder, schema, split, seed, keep_raw=False):
    files = sorted(folder.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CICFlowMeter CSV files in {folder}")
    numeric = schema["numeric_columns"]
    descriptors = schema["derived_columns"]
    if split in ("temporal", "temporal_id") and schema["dataset"] == "CICIDS2018":
        if split != "temporal":
            raise ValueError("The CICIDS2018 unseen-family split has no in-domain holdout; use temporal")
        return _cic18_unseen(files, schema, seed)
    if split in ("temporal", "temporal_id"):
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
        # Medians and min-max bounds come from the whole Monday-Wednesday training pool, before
        # the in-domain holdout is reserved, as in the reported runs.
        return _prepare(frame, y, roles, ["Benign", "Attack"], "Benign", numeric,
                        kind="cic", descriptors=descriptors, fit_rows=train)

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
        if split == "iid" and "iid_order" in plan:
            # Keep the within-role order of the recorded random split; it fixes the minibatches.
            rank = plan["iid_order"].to_numpy()
            roles = {k: v[np.argsort(rank[v], kind="stable")] for k, v in roles.items()}
        return _prepare(frame, y, roles, labels, "Benign", numeric,
                        kind="cic", descriptors=descriptors, keep_raw=keep_raw, plain_base=True)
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
                    kind="cic", descriptors=descriptors, keep_raw=keep_raw, plain_base=True)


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
        # Stratified 15% of the official training file for validation at seed 202604.
        train, val = map(np.sort, train_test_split(official_train, test_size=.15,
                                                   stratify=y[official_train], random_state=202604))
        roles = {"train": train, "val": val, "test": np.arange(len(blocks[0]), len(frame))}
        return _prepare(frame, y, roles, labels, "Normal", numeric, categories)
    if split not in ("group", "iid", "binary"):
        raise ValueError("UNSW split must be group, iid, binary or official")
    frame = frame.dropna().loc[lambda f: f.service.astype(str).str.strip().ne("-")].reset_index(drop=True)
    labels = schema["labels"]
    y = pd.Categorical(frame[target].str.strip(), categories=labels).codes.astype(np.int64)
    if (y < 0).any():
        raise ValueError("Unexpected attack category in the service-verified cohort")
    if split == "group":
        roles = split_rows(y, "group", feature_fingerprints(frame, numeric, categories), validation_folds=7)
    else:
        # Random split of the recorded UNSW-NB15 runs: stratified 20% test at seed 42, then 15% of
        # the remainder for validation at seed 202604.
        rows = np.arange(len(y))
        pool, test = train_test_split(rows, test_size=.2, random_state=42, stratify=y)
        train, val = train_test_split(pool, test_size=.15, random_state=202604, stratify=y[pool])
        roles = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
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


WITHIN_FAMILY_WINDOWS = ("ddos", "portscan", "bot", "web_attack_brute_force", "web_attack_xss",
                         "ftp_patator", "ssh_patator", "dos_goldeneye", "dos_hulk",
                         "dos_slowhttptest", "dos_slowloris")


def _zip_member_rows(archive, capture, rows):
    """Read selected 0-based data rows of one CSV inside the CICIDS2017 GeneratedLabelledFlows zip."""
    order = np.sort(rows)
    pieces = []
    with ZipFile(archive) as z:
        [member] = [m for m in z.namelist() if Path(m).name == capture]
        with z.open(member) as handle:
            for block in pd.read_csv(handle, chunksize=_CHUNK, encoding="cp1252", low_memory=False):
                lo, hi = order.searchsorted([block.index[0], block.index[-1] + 1])
                if lo < hi:
                    pieces.append(block.loc[order[lo:hi]])
    frame = pd.concat(pieces).loc[rows]
    frame.columns = frame.columns.str.strip()
    return frame


def load_within_family(data_root, window):
    """One of the 11 chronological within-family windows of CICIDS2017 (timestamped flows)."""
    if window not in WITHIN_FAMILY_WINDOWS:
        raise ValueError(f"Unknown window {window!r}; choose from {WITHIN_FAMILY_WINDOWS}")
    root = Path(data_root)
    folder = next((root / n for n in _FOLDERS["cic17"] if (root / n).is_dir()), None)
    archive = next(iter(sorted(folder.rglob("GeneratedLabelledFlows.zip"))), None) if folder else None
    if archive is None:
        raise FileNotFoundError("Place GeneratedLabelledFlows.zip of CICIDS2017 under cicids2017/")
    schema = json.loads((_MANIFESTS / "cicids2017_schema.json").read_text(encoding="utf8"))
    plan = pd.read_csv(_MANIFESTS / "splits" / "cicids2017_within_family_rows.csv.gz")
    plan = plan[plan["window"] == window].reset_index(drop=True)
    frames = []
    for capture, block in plan.groupby("capture", sort=False):
        part = _zip_member_rows(archive, capture, block["row"].to_numpy())
        part.index = block.index
        frames.append(part)
    raw = pd.concat(frames).loc[plan.index]
    labels = raw["Label"].astype(str).str.strip().str.upper().ne("BENIGN").to_numpy(np.int64)
    y = plan["attack"].to_numpy(np.int64)
    if not np.array_equal(labels, y):
        raise ValueError(f"{window}: capture labels differ from the archived row list")
    frame = raw.rename(columns=schema["input_aliases"])[schema["numeric_columns"]].reset_index(drop=True)
    roles = {role: np.flatnonzero(plan["role"].to_numpy() == role)
             for role in ("train", "val", "id_test", "test")}
    return _prepare(frame, y, roles, ["Benign", "Attack"], "Benign", schema["numeric_columns"],
                    kind="cic", descriptors=schema["derived_columns"])


def load_dataset(data_root, dataset, split="group", seed=2026, keep_raw=False):
    """Read a dataset from its distribution folder. Only temporal draws vary by seed.
    keep_raw retains the CICIDS numeric fields before imputation for the historical baselines."""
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
        return _cic(folder, schema, split, seed, keep_raw)
    if key == "unsw":
        return _unsw(folder, schema, split)
    return _rt(folder, schema, split)
