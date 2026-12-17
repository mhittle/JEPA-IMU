"""Subject embeddings + optional linear probe against labels.

Labels are optional: HBN phenotype/diagnosis tables need the (free) HBN Data Usage
Agreement via LORIS/COINS, so they are not downloaded here. Point ``--labels`` at any
CSV with an ID column matching the NDAR IDs in the file names (HBN calls it ``EID``).

    # embeddings only
    python -m hbn_jepa.probe --ckpt runs/x/last.pt --processed data/processed --out runs/x/emb.parquet
    # with labels (binary -> AUROC via logistic regression; continuous -> R^2 via ridge)
    python -m hbn_jepa.probe --ckpt runs/x/last.pt --processed data/processed \\
        --labels pheno.csv --id-col EID --target ADHD_any

Baselines reported alongside: (a) the same architecture with random weights,
(b) hand-crafted actigraphy summaries (mean/percentile ENMO, L5/M10, relative amplitude,
inter-daily stability proxy). JEPA has to beat both to be interesting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import TimeSeriesJEPA
from .train import load_checkpoint, pick_device
from .windows import JEPAWindows, WindowSpec, list_subjects


@torch.no_grad()
def subject_embeddings(model: TimeSeriesJEPA, ds: JEPAWindows, device=None, batch_size=128,
                       encoder="target") -> pd.DataFrame:
    """Mean of window embeddings over every context window (stride = ds.spec.stride_patches)."""
    device = device or next(model.parameters()).device
    c, P = model.cfg, model.cfg.patch_len
    n_ctx = c.ctx_patches * P
    rows = []
    for si, s in enumerate(ds.subjects):
        starts = [i0 for sj, i0 in ds.index if sj == si]
        if not starts:
            continue
        embs = []
        for k in range(0, len(starts), batch_size):
            xs, vs = zip(*(ds.window(si, i0, n_ctx) for i0 in starts[k:k + batch_size]))
            x = torch.from_numpy(np.stack(xs)).to(device)
            v = torch.from_numpy(np.stack(vs)).to(device)
            embs.append(model.embed(x, v, encoder=encoder).float().cpu().numpy())
        e = np.concatenate(embs).mean(0)
        rows.append({"EID": s.id, "n_windows": len(starts), **{f"z{i}": float(val) for i, val in enumerate(e)}})
    return pd.DataFrame(rows)


def handcrafted_features(ds: JEPAWindows) -> pd.DataFrame:
    """Classic actigraphy summaries per subject from ENMO (valid epochs only)."""
    rows = []
    for s in ds.subjects:
        ch = s.channels.index("enmo")
        enmo = np.asarray(s.x[:, ch], np.float32)
        v = s.valid.astype(bool)
        e = np.where(v, enmo, np.nan)
        step = s.step_sec
        per_h = int(3600 / step)
        n_h = len(e) // per_h
        hourly = np.nanmean(e[: n_h * per_h].reshape(n_h, per_h), 1)
        ph = s.tod_phase(0, n_h * per_h)[::per_h]
        hod = (ph / (2 * np.pi) * 24).astype(int)
        prof = np.array([np.nanmean(hourly[hod == h]) if (hod == h).any() else np.nan for h in range(24)])
        roll = lambda w: np.array([np.nanmean(np.take(prof, range(i, i + w), mode="wrap")) for i in range(24)])
        l5, m10 = np.nanmin(roll(5)), np.nanmax(roll(10))
        daily_var = np.nanvar(hourly)
        is_ = np.nanvar(prof) / daily_var if daily_var > 0 else np.nan
        rows.append({"EID": s.id, "enmo_mean": np.nanmean(e), "enmo_p50": np.nanpercentile(e, 50),
                     "enmo_p95": np.nanpercentile(e, 95), "L5": l5, "M10": m10,
                     "RA": (m10 - l5) / (m10 + l5 + 1e-9), "IS_proxy": is_,
                     "valid_days": v.sum() * step / 86400})
    return pd.DataFrame(rows)


def linear_probe(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 0) -> dict:
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    binary = len(np.unique(y)) == 2
    if binary:
        n_splits = min(n_splits, int(np.bincount(y.astype(int)).min()))
        cv = StratifiedKFold(max(2, n_splits), shuffle=True, random_state=seed)
        est = LogisticRegression(max_iter=2000)  # default L2; tune once n is real
        pipe = make_pipeline(SimpleImputer(), StandardScaler(), est)
        p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        return {"metric": "AUROC", "value": float(roc_auc_score(y, p)), "n": int(len(y))}
    cv = KFold(n_splits, shuffle=True, random_state=seed)
    pipe = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    p = cross_val_predict(pipe, X, y, cv=cv)
    return {"metric": "R2", "value": float(r2_score(y, p)), "n": int(len(y))}


def compare(model, ds, labels: pd.DataFrame, target: str, id_col: str = "EID", device=None) -> pd.DataFrame:
    """Probe JEPA vs random-init vs hand-crafted features on one target."""
    rand = TimeSeriesJEPA(model.cfg).to(next(model.parameters()).device).eval()
    sets = {"jepa": subject_embeddings(model, ds, device), "random_init": subject_embeddings(rand, ds, device),
            "handcrafted": handcrafted_features(ds)}
    lab = labels[[id_col, target]].rename(columns={id_col: "EID"}).dropna()
    out = []
    for name, df in sets.items():
        m = df.merge(lab, on="EID")
        X = m.drop(columns=["EID", target, "n_windows"], errors="ignore").to_numpy(float)
        out.append({"features": name, **linear_probe(X, m[target].to_numpy())})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", default=None, help="write subject embeddings (.csv or .parquet)")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--id-col", default="EID")
    ap.add_argument("--target", nargs="*", default=[])
    a = ap.parse_args(argv)
    device = pick_device()
    model, norm, cfg = load_checkpoint(a.ckpt, device)
    spec = WindowSpec(**cfg["window"])
    ds = JEPAWindows(list_subjects(a.processed), spec, normalizer=norm, source=cfg["data"]["source"])
    if a.out:
        emb = subject_embeddings(model, ds, device)
        (emb.to_parquet if a.out.endswith(".parquet") else emb.to_csv)(a.out, index=False)
        print(f"wrote {len(emb)} subject embeddings -> {a.out}")
    if a.labels:
        labels = pd.read_csv(a.labels)
        for t in a.target:
            print(f"== {t}")
            print(compare(model, ds, labels, t, a.id_col, device).to_string(index=False))


if __name__ == "__main__":
    main()
