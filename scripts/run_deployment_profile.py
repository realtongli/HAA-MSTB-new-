"""Measure Table 8 model-side inference on CICIDS2017 and the comparator input representations."""
import argparse
import io
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from haamstb.baselines import make_baseline
from haamstb.datasets import load_dataset
from haamstb.model import HAAMSTB
from haamstb.sota_models import RECONSTRUCTED_DEPLOYMENT, make_deployment, deployment_input

TABULAR = ("RF", "XGBoost", "MLP", "CNN-Only", "BiLSTM-Only", "MSCNN-BiLSTM",
           "MSCNN-BiLSTM+SE", "MSCNN-BiLSTM+Transformer", "HAA-MSTB")
MULTIMODAL = ("MFR", "UnDiff", "ConMD", "FLSPPMRXt", "FNet+MAF")
BATCHES = (1, 64, 256)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def latency(call, dev, warmup, repeats):
    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    for _ in range(warmup):
        call()
        sync()
    elapsed = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        call()
        sync()
        elapsed.append(time.perf_counter() - start)
    return np.mean(elapsed)


def profile(name, mode, seed, data, args):
    dev = torch.device("cpu" if name in ("RF", "XGBoost", "MLP") else args.device)
    torch.manual_seed(seed)
    rows = data.roles["train"]
    x_train, y_train = data.x[rows], data.y[rows]
    x_test = data.x[data.roles["test"]]
    if len(x_test) < max(BATCHES):
        raise ValueError("deployment protocol requires at least 256 test flows")
    d, k = x_train.shape[1], len(data.labels)
    if name == "HAA-MSTB":
        model = HAAMSTB(d, k).fit_bins(x_train)
    elif name in TABULAR:
        model = make_baseline(name, d, k, seed)
    else:
        model = make_deployment(name, d, k)

    tree = name in ("RF", "XGBoost")
    if tree:
        model.fit(x_train, y_train)
        params = None
        if name == "RF":
            buf = io.BytesIO()
            joblib.dump(model, buf, compress=3)
            size = buf.tell()
        else:
            size = len(model.get_booster().save_raw(raw_format="ubj"))
    else:
        model.to(dev).eval()
        params = sum(p.numel() for p in model.parameters())
        size = sum(p.numel() * p.element_size() for p in model.parameters())
    row = dict(model=name, mode=mode, device=str(dev), seed=seed, params=params,
               implementation="independent reconstruction" if name in RECONSTRUCTED_DEPLOYMENT
               else "revision workload",
               size_mib=size / (1024 ** 2), torch_version=str(torch.__version__),
               hardware=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU")
    with torch.inference_mode():
        for batch in BATCHES:
            if tree:
                inputs = x_test[:batch]
                def call():
                    return model.predict(inputs)
            else:
                inputs = (torch.from_numpy(x_test[:batch]).to(dev) if name in TABULAR else
                          deployment_input(name, batch, dev, d))
                module = torch.jit.trace(model, inputs, check_trace=False) if mode == "trace" else model
                def call():
                    return module(inputs).cpu()
            eager_gpu = mode == "eager" and dev.type == "cuda"
            if batch == 1:
                warmup = 50 if mode == "trace" else 30
                repeats = 120 if eager_gpu else 200
            else:
                warmup = 15 if eager_gpu else (30 if mode == "trace" else 20)
                repeats = 50 if eager_gpu else 100
            seconds = latency(call, dev, args.warmup or warmup, args.repeats or repeats)
            row["b1_ms" if batch == 1 else f"b{batch}_fps"] = (
                seconds * 1000 if batch == 1 else batch / seconds)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--results-dir", type=Path, default=Path("results/reproduced"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--models", nargs="+", choices=TABULAR + MULTIMODAL + ("MV-Mixer",),
                   default=TABULAR + MULTIMODAL)
    p.add_argument("--mode", choices=["paper", "eager", "trace"], default="paper",
                   help="paper uses the recorded execution mode for each table block")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--warmup", type=positive, help="override warm-up iterations per batch")
    p.add_argument("--repeats", type=positive, help="override timed iterations per batch")
    args = p.parse_args()
    if args.mode == "trace" and any(n in {"RF", "XGBoost"} for n in args.models):
        p.error("TorchScript tracing requires neural models; select them with --models")
    data = load_dataset(args.data_root, "cic17", "iid")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for model in args.models:
        modes = [args.mode]
        if args.mode == "paper":
            if model == "HAA-MSTB":
                modes = ["eager", "trace"]
            else:
                cpu_or_eager = model in MULTIMODAL or model in ("RF", "XGBoost", "MLP", "MV-Mixer")
                modes = ["eager" if cpu_or_eager else "trace"]
        for mode in modes:
            for seed in args.seeds:
                row = profile(model, mode, seed, data, args)
                records.append(row)
                print(f"{model} {mode} seed {seed}: {row['b1_ms']:.3f} ms", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(args.results_dir / "deployment_per_seed.csv", index=False)
    g = frame.groupby(["model", "implementation", "mode", "device", "hardware", "torch_version"], sort=False)
    g.agg(params=("params", "first"), size_mib=("size_mib", "mean"), b1_ms=("b1_ms", "mean"),
          b1_sd=("b1_ms", "std"), b64_fps=("b64_fps", "mean"), b256_fps=("b256_fps", "mean")
          ).reset_index().to_csv(args.results_dir / "deployment_summary.csv", index=False)


if __name__ == "__main__":
    main()
