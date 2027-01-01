"""Evaluate DPGS on fixed episodes built from pre-extracted features."""
import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import torch
import FSLTask_im as tasks
from methods.dpgs import DPGS
from utils import load_cfg_from_cfg_file, merge_cfg_from_list


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_config", default="config/base_config.yaml")
    parser.add_argument("--method_config", help="Defaults to the YAML for the selected protocol")
    parser.add_argument("--features-root", default="features", help="Folder containing wrn_s2m2/")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--opts", nargs=argparse.REMAINDER, default=[], help="KEY VALUE pairs, last")
    opts = parser.parse_args(argv)
    cfg = load_cfg_from_cfg_file(opts.base_config)
    if len(opts.opts) % 2:
        parser.error("--opts requires KEY VALUE pairs")
    protocol = cfg.balanced
    for key, value in zip(opts.opts[::2], opts.opts[1::2]):
        if key.split(".")[-1] == "balanced":
            protocol = value
    if protocol not in ("dirichlet", "balanced"):
        parser.error("Expected balanced or dirichlet")
    method = opts.method_config or f"config/{protocol}/methods_config/dpgs.yaml"
    if Path(method).parent.parent.name in ("balanced", "dirichlet") and Path(method).parent.parent.name != protocol:
        parser.error("Method config and protocol disagree. Set --opts balanced " + Path(method).parent.parent.name)
    cfg.update(load_cfg_from_cfg_file(method))
    cfg = merge_cfg_from_list(cfg, opts.opts)
    if cfg.method != "DPGS":
        parser.error("Expected method DPGS")
    if opts.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable, use --device cpu")
    if not cfg.shots or not all(isinstance(s, int) and s > 0 for s in cfg.shots):
        parser.error('Expected shots such as "[1,5]"')
    return cfg, opts


def fix_seed():
    random.seed(tasks.SEED)
    np.random.seed(tasks.SEED)
    torch.manual_seed(tasks.SEED)


def get_tasks(args):
    """Use one independent task stream per shot, even in a multi-shot invocation."""
    balanced = args.balanced == "balanced"
    cfg = dict(shot=args.shot, ways=args.n_ways, queries=args.n_query, tasks=args.number_tasks,
               sample="uniform" if balanced else "dirichlet")
    tasks._alpha = args.alpha_dirichlet
    x, y, _ = tasks.GenerateRunSet(cfg=cfg)
    if balanced:
        x = x.permute(0, 2, 1, 3).reshape(args.number_tasks, -1, x.shape[-1])
        y = torch.arange(args.n_ways).repeat(args.number_tasks, args.shot + args.n_query)
    return x, y


def fingerprint(t):
    return hashlib.sha256(memoryview(t.contiguous().numpy()).cast("B")).hexdigest()


def save_results(folder, args, device, fingerprints, logs):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{args.balanced}_{args.shot}shot_seed{tasks.SEED}"
    summary = dict(seed=tasks.SEED, device=str(device), config=dict(args), **fingerprints)
    cols = {name: logs[key].ravel() for name, key in
            [("accuracy", "acc"), ("macro_f1", "f1"), ("roc_auc", "auc")]}
    with (folder / (stem + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", *cols])
        for task, row in enumerate(zip(*cols.values())):
            writer.writerow([task, *row])
    for name, vals in cols.items():
        vals = vals[np.isfinite(vals)]
        n = len(vals)
        mean = float(vals.mean()) if n else None
        ci = float(1.96 * vals.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        summary[name] = dict(mean=mean, ci95_half_width=ci, valid_tasks=n)
        value = f"{100 * mean:.3f}%" if n else "undefined"
        if ci is not None:
            value += f" +/- {100 * ci:.3f} pp"
        print(f"{name}: {value} (n={n})")
    with (folder / (stem + ".json")).open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    args, opts = parse_args()
    torch.set_num_threads(1)
    device = torch.device(opts.device)
    tasks.loadDataSet(args.arch, args.dataset, opts.features_root)
    print(f"DPGS: {args.dataset}, {args.balanced}, device={device}, seed={tasks.SEED}")
    for shot in args.shots:
        fix_seed()
        args.shot = shot
        x, y = get_tasks(args)
        checks = dict(features_sha256=fingerprint(x), labels_sha256=fingerprint(y))
        print(checks)
        method = DPGS(None, device, None, args)
        logs = method.run_task(x.to(device), y.to(device), args)
        save_results(opts.output_dir, args, device, checks, logs)
        del x, y, logs, method


if __name__ == "__main__":
    main()
