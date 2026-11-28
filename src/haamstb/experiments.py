"""Training, held-out scoring and CSV outputs shared by the benchmark drivers."""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, roc_curve,
)
from torch import nn
from torch.nn import functional as F

from .baselines import make_baseline
from .model import HAAMSTB
from .sota_models import make_sota


BASELINES = ("RF", "XGBoost", "MLP", "CNN-Only", "BiLSTM-Only", "CNN-BiLSTM",
             "MSCNN-BiLSTM", "MSCNN-BiLSTM+SE", "MSCNN-BiLSTM+Transformer")
SOTA = ("Boruta+NB", "MLP-Mixer", "CNN-LSTM", "CNN-BiLSTM-Tr", "FLSPPMRXt", "MAF-Flow")
VARIANTS = ("gap", "se", "transformer", "wo_cbam", "wo_mhsa", "wo_sap", "post_cbam", "haa")


def cic17_display_names(features):
    """Restore the CICFlowMeter 2017 spellings used by the semantic-layout study."""
    path = Path(__file__).resolve().parents[2] / "manifests" / "cicids2017_schema.json"
    aliases = json.loads(path.read_text(encoding="utf-8"))["input_aliases"]
    source_names = {canonical: raw for raw, canonical in aliases.items()}
    source_names[aliases["Fwd Header Length.1"]] = "Fwd Header Len (dup)"
    return [source_names.get(feature, feature) for feature in features]


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/reproduced"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=positive, help="override the dataset-specific epoch count")
    parser.add_argument("--batch-size", type=positive, help="override the training minibatch size")
    return parser


# Unseen attack-family shift: CICIDS2017 Monday-Wednesday -> Thursday-Friday and
# CICIDS2018 14-16 Feb -> 21 Feb-2 Mar, with the settings of the reported runs.
SHIFT_SETTINGS = {
    "cic17": dict(epochs=15, lr=0.001, feat_drop=0.12, smoothing=0.0, select="loss", sota_input="base"),
    "cic18": dict(epochs=25, lr=0.0012, feat_drop=0.05, smoothing=0.02, select="accuracy", sota_input="full"),
}


def training_schedule(dataset, split):
    if split.startswith("temporal"):
        return SHIFT_SETTINGS[dataset]["epochs"], 512, SHIFT_SETTINGS[dataset]["lr"]
    if split == "official":
        return 25, 512, 0.0012
    if dataset == "unsw":
        return 30, 384, 0.0015
    if dataset == "rt_iot2022":
        return 30, 256, 0.0015
    return 40, 256, 0.0015


def make_model(name, width, classes, seed, shift, dataset="cic17"):
    if name in VARIANTS:
        return HAAMSTB(width, classes, variant=name,
                       feat_drop=SHIFT_SETTINGS[dataset]["feat_drop"] if shift else 0.05)
    if shift and name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric="logloss",
                             random_state=seed, n_jobs=-1)
    if name in SOTA:
        return make_sota(name, width, classes, seed=seed)
    return make_baseline(name, width, classes, seed=seed)


def eval_logits(model, x, indices, device):
    """Stream inputs to the inference device and retain only output logits on CPU."""
    with torch.no_grad():
        pieces = []
        for start in range(0, len(indices), 512):
            batch = torch.from_numpy(x[indices[start:start + 512]]).to(device)
            pieces.append(model(batch).float().cpu())
        return torch.cat(pieces)


def train(model, x, y, roles, device, seed, epochs, batch_size, lr, shift, dataset="cic17"):
    train_ix, val_ix = roles["train"], roles["val"]
    if len(train_ix) < 2 or batch_size < 2:
        raise ValueError("batch normalization requires at least two training examples per batch")
    if isinstance(model, HAAMSTB):
        model.enc.fit_bins(x[train_ix])
    model.to(device)
    val_y = torch.from_numpy(y[val_ix])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    smoothing = 0.0
    if isinstance(model, HAAMSTB):
        smoothing = SHIFT_SETTINGS[dataset]["smoothing"] if shift else 0.02
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(seed)
    best = None
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_ix[rng.permutation(len(train_ix))]
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        # Preserve every row and pass a valid batch through BatchNorm.
        if len(batches[-1]) == 1:
            batches[-2] = np.concatenate((batches[-2], batches[-1]))
            batches.pop()
        loss_total, correct = 0.0, 0
        for indices in batches:
            features = torch.from_numpy(x[indices]).to(device)
            targets = torch.from_numpy(y[indices]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(features)
                loss = F.cross_entropy(logits, targets, label_smoothing=smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += loss.detach().item() * len(indices)
            correct += int((logits.detach().argmax(1) == targets).sum())
        schedule.step()
        model.eval()
        validation = eval_logits(model, x, val_ix, device)
        loss = F.cross_entropy(validation, val_y).item()
        accuracy = (validation.argmax(1) == val_y).float().mean().item()
        if not math.isfinite(loss):
            raise ValueError(f"non-finite validation loss at epoch {epoch}")
        history.append(dict(epoch=epoch, train_loss=loss_total / len(order),
                            train_acc=correct / len(order), val_loss=loss, val_acc=accuracy))
        by_loss = shift and SHIFT_SETTINGS[dataset]["select"] == "loss"
        score = (-loss,) if by_loss else (round(accuracy, 5), -loss)
        if best is None or score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
    model.load_state_dict(best_state)
    model.eval()
    return best_epoch, pd.DataFrame(history)


def reliability(y_attack, attack_score):
    edges = np.linspace(0, 1, 11)
    indices = np.searchsorted(edges[1:-1], attack_score, side="right")
    rows = []
    for bin_index in range(10):
        mask = indices == bin_index
        if mask.any():
            rows.append(dict(bin=bin_index, count=int(mask.sum()),
                             conf=float(attack_score[mask].mean()), emp=float(y_attack[mask].mean())))
    return pd.DataFrame(rows)


def classification_metrics(y, probabilities, normal, binary_score=False):
    pred = probabilities.argmax(1)
    attack, predicted_attack = y != normal, pred != normal
    attack_score = probabilities[:, 1] if binary_score else 1.0 - probabilities[:, normal]
    if not (attack.any() and (~attack).any()):
        raise ValueError("attack detection metrics require both benign and attack examples")
    weighted = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    macro = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    bins = reliability(attack, attack_score)
    metrics = dict(
        acc=100 * np.mean(y == pred), prec_w=100 * weighted[0], rec_w=100 * weighted[1],
        f1_w=100 * weighted[2], f1_macro=100 * macro[2],
        bin_acc=100 * np.mean(attack == predicted_attack),
        dr=100 * np.mean(predicted_attack[attack]), far=100 * np.mean(predicted_attack[~attack]),
        auroc=100 * roc_auc_score(attack, attack_score),
        auprc=100 * average_precision_score(attack, attack_score),
        ece=100 * np.average((bins.conf - bins.emp).abs(), weights=bins["count"]),
    )
    return metrics, bins


def operating_points(y_test, test_score, y_val, val_score):
    """Choose the 90% TPR cutoff on validation positives, including ties."""
    positives = np.sort(val_score[y_val == 1])
    if not len(positives):
        raise ValueError("locked threshold requires validation positives")
    threshold = positives[-math.ceil(0.90 * len(positives))]
    fpr, tpr, _ = roc_curve(y_test, test_score)
    values = {f"far{p}": 100 * np.interp(p / 100, tpr, fpr) for p in (90, 95, 99)}
    values.update(threshold=threshold, tpr_lock=100 * np.mean(test_score[y_test == 1] >= threshold),
                  far_lock=100 * np.mean(test_score[y_test == 0] >= threshold))
    return values


def save_csv(frame, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", suffix=".tmp",
                            dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
        frame.to_csv(f, index=False)
    tmp.replace(target)


def save_confusion(y, pred, names, path):
    cm = confusion_matrix(y, pred, labels=np.arange(len(names)))
    rows = [(a, b, cm[i, j]) for i, a in enumerate(names) for j, b in enumerate(names)]
    save_csv(pd.DataFrame(rows, columns=["true_label", "pred_label", "count"]), path)


def interpretation(model, x, data, indices, names, device, path):
    """32-step zero-baseline IG of log-odds of attack, plus per-flow SAP entropy."""
    totals = np.zeros((2, x.shape[1]), dtype=np.float64)
    counts = np.zeros(2, dtype=int)
    entropy_rows = []
    token_weight_sum = 0.0
    attack_classes = [i for i in range(len(data.labels)) if i != data.normal_idx]
    for start in range(0, len(indices), 64):
        ix = indices[start:start + 64]
        features = torch.from_numpy(x[ix]).to(device)
        attack = data.y[ix] != data.normal_idx
        accumulator = torch.zeros_like(features)
        with torch.backends.cudnn.flags(enabled=False):
            for step in range(1, 33):
                point = (features * (step / 32)).requires_grad_()
                logits = model(point)
                margin = torch.logsumexp(logits[:, attack_classes], dim=1) - logits[:, data.normal_idx]
                accumulator += torch.autograd.grad(margin.sum(), point)[0].detach()
        attr = (features * accumulator / 32).abs().cpu().numpy()
        with torch.no_grad():
            raw, smoothed = model.attention_weights(features)
            selective = model.selective_weights(features)
            raw_entropy = -(raw * raw.clamp_min(1e-12).log()).sum(1).cpu().numpy()
            smooth_entropy = -(smoothed * smoothed.clamp_min(1e-12).log()).sum(1).cpu().numpy()
            selective_entropy = -(selective * selective.clamp_min(1e-12).log()).sum(1).cpu().numpy()
            token_weight_sum += selective.sum(0).cpu().numpy()
        for group in (0, 1):
            mask = attack == group
            counts[group] += mask.sum()
            totals[group] += attr[mask].sum(axis=0, dtype=np.float64)
        entropy_rows.extend(zip(np.where(attack, "Attack", "Benign"), raw_entropy, smooth_entropy,
                                selective_entropy))
    frame = pd.DataFrame(dict(feature=names, mean_abs_ig=totals.sum(0) / counts.sum(),
                              atk_ig=totals[1] / counts[1], ben_ig=totals[0] / counts[0]))
    save_csv(frame.sort_values("mean_abs_ig", ascending=False), path / "ig.csv")
    save_csv(pd.DataFrame(entropy_rows, columns=["class_group", "entropy", "smoothed_entropy",
                                                 "selective_entropy"]), path / "sap.csv")
    save_csv(pd.DataFrame(dict(token=np.arange(1, len(token_weight_sum) + 1),
                               mean_selective_weight=token_weight_sum / len(indices))),
             path / "sap_tokens.csv")


def run_one(args, experiment, dataset, split, data, name, seed, *, layout=None, interpret=False):
    shift = split.startswith("temporal")
    # Within-flow ratios belong to the HAA-MSTB front end. Baselines and SOTA comparators of the
    # main tables start from the same base features; the shift tree reference uses the full input,
    # and so do the CICIDS2018 shift comparators.
    full = name in VARIANTS or (shift and (name in BASELINES or SHIFT_SETTINGS[dataset]["sota_input"] == "full"))
    x = data.x if full else data.x_base
    features = data.feature_names
    directory = args.results_dir / "diagnostics" / experiment / dataset / split / name
    if layout is not None:
        order, permutation = layout
        x = np.ascontiguousarray(x[:, permutation])
        features = [features[i] for i in permutation]
        directory = directory / order
    path = directory / f"seed_{seed}"
    roles, y = data.roles, data.y
    test_ix = roles["test"]
    n_classes, width = len(data.labels), x.shape[1]
    device = torch.device(args.device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(name, width, n_classes, seed, shift, dataset)
    neural = isinstance(model, nn.Module)
    epochs, batch_size, lr = training_schedule(dataset, split)
    epochs, batch_size = args.epochs or epochs, args.batch_size or batch_size
    if name in SOTA and not shift:
        lr = 0.0012 if (split == "group" and dataset in ("cic17", "unsw")) else 0.001
    if neural:
        best_epoch, history = train(model, x, y, roles, device, seed, epochs, batch_size, lr, shift,
                                    dataset)
        probabilities = eval_logits(model, x, test_ix, device).softmax(1).numpy()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        save_csv(history, path / "history.csv")
    else:
        model.fit(x[roles["train"]], y[roles["train"]])
        probabilities = np.zeros((len(test_ix), n_classes), dtype=np.float64)
        probabilities[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(x[test_ix])
        params = 2 * len(model.selected_) * n_classes if name == "Boruta+NB" else None
        best_epoch = None
    metrics, bins = classification_metrics(y[test_ix], probabilities, data.normal_idx,
                                           binary_score=shift or split == "binary")
    if shift:
        def attack_score(ix):
            if neural:
                return eval_logits(model, x, ix, device).softmax(1)[:, 1].numpy()
            return model.predict_proba(x[ix])[:, 1]

        va = roles["val"]
        val_score = attack_score(va)
        metrics.update(operating_points(y[test_ix], probabilities[:, 1], y[va], val_score))
        # In-domain AUROC on the reserved holdout; without one (temporal) on the source validation flows.
        ix = roles.get("id_test", va)
        metrics["id_auroc"] = 100 * roc_auc_score(y[ix], val_score if ix is va else attack_score(ix))
    partition = ("archived CIC cohort" if dataset in ("cic17", "cic18") and not shift
                 else "train-only ID holdout" if split == "temporal_id"
                 else "public CSV protocol")
    implementation = "common-schedule baseline" if name in BASELINES else "revision configuration"
    record = dict(dataset=dataset, split=split, model=name, seed=seed, params=params, input_dim=width,
                  partition=partition, implementation=implementation,
                  n_train=len(roles["train"]), n_val=len(roles["val"]), n_test=len(test_ix),
                  epochs=epochs if neural else None, batch_size=batch_size if neural else None,
                  lr=lr if neural else None, device=str(device) if neural else "cpu",
                  best_epoch=best_epoch, **metrics)
    if layout is not None:
        record["order"] = layout[0]
    pred = probabilities.argmax(1)
    save_csv(bins, path / "calibration.csv")
    save_confusion(y[test_ix], pred, data.labels, path / "confusion.csv")
    if dataset == "unsw":
        save_confusion((y[test_ix] != data.normal_idx).astype(int), (pred != data.normal_idx).astype(int),
                       ["Normal", "Attack"], path / "confusion_binary.csv")
    if interpret:
        interpretation(model, x, data, test_ix, cic17_display_names(features), device, path)
    save_csv(pd.DataFrame([record]), path / "metrics.csv")
    print(f"{dataset} {split} {name} seed={seed} acc={metrics['acc']:.2f}% "
          f"AUROC={metrics['auroc']:.2f}%", flush=True)


def summarize(output, experiment):
    """Summarize completed per-seed records, including earlier runs in this directory."""
    directory = output / "diagnostics" / experiment
    records = [pd.read_csv(f) for f in sorted(directory.rglob("metrics.csv"))]
    if not records:
        raise ValueError("no completed experiments selected")
    frame = pd.concat(records, ignore_index=True)
    keys = ["dataset", "split", "model", "partition", "implementation"]
    if "order" in frame:
        keys.append("order")
    metrics = [key for key in ("acc", "prec_w", "rec_w", "f1_w", "f1_macro", "bin_acc", "dr", "far",
                                "auroc", "auprc", "ece", "id_auroc", "far90", "far95", "far99",
                                "threshold", "tpr_lock", "far_lock") if key in frame]
    # Separate custom settings from manuscript-default runs.
    keys += ["epochs", "batch_size", "lr", "device"]
    grouped = frame.groupby(keys, sort=False, dropna=False)
    stats = grouped[metrics].agg(["mean", "std"])
    stats.columns = [f"{field}_{stat}" for field, stat in stats.columns]
    stats.insert(0, "n_seeds", grouped["seed"].nunique())
    save_csv(frame, output / f"{experiment}_per_seed.csv")
    save_csv(stats.reset_index(), output / f"{experiment}_summary.csv")
