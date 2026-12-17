"""Train the time-series JEPA.

    python -m hbn_jepa.train --config configs/proto_cpu.yaml
    python -m hbn_jepa.train --config configs/gpu.yaml --set model.d_model=256 train.steps=20000

Also importable: ``train(cfg, callback=fn)`` where ``fn(step, metrics)`` is called every
``log_every`` steps (the notebook uses this for live plots); return True from it to stop.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

from .model import JEPAConfig, TimeSeriesJEPA, ema_schedule
from .windows import JEPAWindows, Normalizer, WindowSpec, list_subjects, split_subjects

DEFAULTS = {
    "data": {"processed_dir": "data/processed", "source": "feats", "val_frac": 0.2,
             "max_windows_per_subject": None, "max_subjects": None},
    "window": {"patch_len": 120, "ctx_patches": 144, "gap_patches": 0, "tgt_patches": 36,
               "stride_patches": 6, "min_valid": 0.7, "time_features": True},
    "model": {"d_model": 128, "depth": 4, "n_heads": 4, "mlp_ratio": 4.0, "dropout": 0.0,
              "pred_d_model": 96, "pred_depth": 2, "target_input": "target_only",
              "loss": "smooth_l1", "var_reg": 0.0},
    "train": {"steps": 2000, "batch_size": 64, "lr": 5e-4, "weight_decay": 0.05, "warmup": 100,
              "ema_start": 0.996, "ema_end": 1.0, "grad_clip": 1.0, "num_workers": 0,
              "device": "auto", "amp": True, "seed": 0, "val_every": 200, "val_batches": 20,
              "ckpt_every": 1000},
    "log": {"out_dir": "runs/default", "log_every": 20, "tensorboard": True, "wandb": False,
            "wandb_project": "hbn-jepa"},
}


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_update(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        sec, name = key.split(".", 1)
        cfg[sec][name] = yaml.safe_load(val)
    return cfg


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_data(cfg: dict):
    d = cfg["data"]
    dirs = list_subjects(d["processed_dir"])
    if d.get("max_subjects"):
        dirs = dirs[: d["max_subjects"]]
    if not dirs:
        raise FileNotFoundError(f"no processed subjects in {d['processed_dir']}")
    tr, va = split_subjects(dirs, d["val_frac"], cfg["train"]["seed"])
    spec = WindowSpec(**cfg["window"])
    train_ds = JEPAWindows(tr, spec, source=d["source"], max_windows_per_subject=d["max_windows_per_subject"])
    val_ds = JEPAWindows(va, spec, normalizer=train_ds.norm, source=d["source"]) if va else None
    return train_ds, val_ds


def build_model(cfg: dict, in_channels: int) -> TimeSeriesJEPA:
    w = cfg["window"]
    mc = JEPAConfig(in_channels=in_channels, patch_len=w["patch_len"], ctx_patches=w["ctx_patches"],
                    gap_patches=w["gap_patches"], tgt_patches=w["tgt_patches"], **cfg["model"])
    return TimeSeriesJEPA(mc)


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


class Loggers:
    def __init__(self, cfg, out_dir: Path):
        self.tb = self.wb = None
        if cfg["log"].get("tensorboard"):
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(out_dir / "tb"))
            except Exception as e:
                print(f"tensorboard disabled: {e}")
        if cfg["log"].get("wandb"):
            import wandb
            self.wb = wandb.init(project=cfg["log"]["wandb_project"], config=cfg, dir=str(out_dir))

    def log(self, metrics: dict, step: int):
        if self.tb:
            for k, v in metrics.items():
                self.tb.add_scalar(k, v, step)
        if self.wb:
            self.wb.log(metrics, step=step)

    def close(self):
        if self.tb:
            self.tb.close()
        if self.wb:
            self.wb.finish()


@torch.no_grad()
def evaluate(model, loader, device, n_batches):
    model.eval()
    tot, n = {}, 0
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        _, st = model(b["x"].to(device), b["valid"].to(device))
        for k, v in st.items():
            tot[k] = tot.get(k, 0.0) + float(v)
        n += 1
    model.train()
    return {f"val/{k}": v / max(1, n) for k, v in tot.items()}


def train(cfg: dict, callback=None, data=None, verbose: bool = True):
    """Returns (model, history list of metric dicts, (train_ds, val_ds))."""
    t = cfg["train"]
    torch.manual_seed(t["seed"])
    np.random.seed(t["seed"])
    device = pick_device(t["device"])
    train_ds, val_ds = data or build_data(cfg)
    model = build_model(cfg, train_ds.n_channels).to(device)
    out_dir = Path(cfg["log"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    logger = Loggers(cfg, out_dir)

    params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    sampler = RandomSampler(train_ds, replacement=True, num_samples=t["steps"] * t["batch_size"])
    loader = DataLoader(train_ds, batch_size=t["batch_size"], sampler=sampler, num_workers=t["num_workers"],
                        drop_last=True, pin_memory=device.type == "cuda",
                        persistent_workers=t["num_workers"] > 0)
    val_loader = (DataLoader(val_ds, batch_size=t["batch_size"], shuffle=True, num_workers=0)
                  if val_ds is not None and len(val_ds) else None)
    use_amp = t["amp"] and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    if verbose:
        pc = model.param_counts()
        print(f"device={device} train_windows={len(train_ds)} val_windows={len(val_ds) if val_ds else 0} "
              f"params ctx={pc['context_encoder']:,} pred={pc['predictor']:,}")
    history, t0, stop = [], time.time(), False
    model.train()
    for step, b in enumerate(loader):
        lr = lr_at(step, t["steps"], t["lr"], t["warmup"])
        for g in opt.param_groups:
            g["lr"] = lr
        x, v = b["x"].to(device, non_blocking=True), b["valid"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss, st = model(x, v)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if t["grad_clip"]:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        m = ema_schedule(step, t["steps"], t["ema_start"], t["ema_end"])
        model.ema_update(m)

        if step % cfg["log"]["log_every"] == 0 or step == t["steps"] - 1:
            rec = {"step": step, "lr": lr, "ema": m, "time": time.time() - t0,
                   **{f"train/{k}": float(v) for k, v in st.items()}}
            if val_loader and (step % t["val_every"] == 0 or step == t["steps"] - 1):
                rec.update(evaluate(model, val_loader, device, t["val_batches"]))
            history.append(rec)
            logger.log({k: v for k, v in rec.items() if k != "step"}, step)
            if verbose:
                vl = f" val={rec['val/loss']:.4f}" if "val/loss" in rec else ""
                print(f"step {step:6d} loss={rec['train/loss']:.4f}{vl} std={rec['train/z_ctx_std']:.3f} "
                      f"lr={lr:.2e} ema={m:.4f} {rec['time']:.0f}s", flush=True)
            if callback is not None and callback(step, rec):
                stop = True
        if t["ckpt_every"] and step > 0 and step % t["ckpt_every"] == 0:
            save_checkpoint(model, train_ds.norm, cfg, out_dir / "last.pt")
        if stop:
            break
    save_checkpoint(model, train_ds.norm, cfg, out_dir / "last.pt")
    (out_dir / "history.json").write_text(json.dumps(history))
    logger.close()
    return model, history, (train_ds, val_ds)


def save_checkpoint(model, norm: Normalizer, cfg, path):
    torch.save({"model": model.state_dict(), "model_cfg": asdict(model.cfg), "norm": norm.state_dict(),
                "cfg": cfg}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = TimeSeriesJEPA(JEPAConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), Normalizer.from_state(ck["norm"]), ck["cfg"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.lr=1e-3 model.depth=6")
    a = ap.parse_args(argv)
    train(load_config(a.config, a.set))


if __name__ == "__main__":
    main()
