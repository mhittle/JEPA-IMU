"""Generate notebooks/01_prototype.ipynb (keeps the notebook diff-able as code). Run from repo root."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# HBN actigraphy JEPA: interactive prototyping

Everything heavy lives in `src/hbn_jepa/`; this notebook only wires it together.

1. **Data**: synthetic subjects (instant, offline) or a small real HBN subset from the public S3 bucket.
2. **Look at a subject**: ENMO trace with non-wear shading, actogram.
3. **Playground**: sliders for every hyperparameter. The architecture diagram redraws as you move them;
   **Train** runs a short CPU/MPS run with live loss and collapse curves, overlaying your last 5 runs.
4. **Embeddings**: PCA of window embeddings, then a linear probe vs. random-init and hand-crafted baselines.

Install once: `pip install -e ".[notebook]"` from the repo root (or just run the first cell)."""),
code("""%matplotlib inline
import sys, os, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import copy, numpy as np, pandas as pd, matplotlib.pyplot as plt, ipywidgets as W
from IPython.display import display
from hbn_jepa import download, preprocess, synthetic, viz
from hbn_jepa.train import DEFAULTS, train, build_model, pick_device
from hbn_jepa.windows import JEPAWindows, WindowSpec, Subject, list_subjects, split_subjects
from hbn_jepa.probe import compare
print("device:", pick_device())"""),
md("""## 1. Data
`USE_SYNTHETIC = True` makes 20 fake 7-day subjects in ~20 s (with a known label to probe).
Set it to `False` to pull `N_REAL` real HBN subjects (~100-400 MB each, ~10-30 s each to preprocess;
raw files are deleted after processing)."""),
code("""USE_SYNTHETIC = True
N_REAL = 20

if USE_SYNTHETIC:
    DATA = "data/synthetic"
    if not list_subjects(DATA):
        synthetic.make_dataset(DATA, n=20, days=7)
    LABELS = pd.read_csv(f"{DATA}/labels.csv")
else:
    DATA = "data/processed"
    files = download.select([f for f in download.list_files() if f["size"] > 50e6], n=N_REAL, seed=0)
    for i, f in enumerate(files, 1):
        sid = f["id"]
        if not (pathlib.Path(DATA) / sid / "meta.json").exists():
            p = download.download(f["key"], "data/raw")
            preprocess.process_file(p, DATA)
            p.unlink()
        print(f"[{i}/{len(files)}] {sid}", end="  ")
    LABELS = None   # HBN diagnoses need the HBN DUA; load your pheno CSV here (EID column)

SUBJECTS = list_subjects(DATA)
meta = pd.DataFrame([Subject(d).meta for d in SUBJECTS])
meta[["subject_id", "fs", "days_recorded", "days_valid"]].describe()"""),
md("## 2. Look at a subject"),
code("""pick = W.Dropdown(options=[d.name for d in SUBJECTS], description="subject")
out_subj = W.Output()
def _show(_=None):
    with out_subj:
        out_subj.clear_output(wait=True)
        fig = viz.plot_subject(Subject(pathlib.Path(DATA) / pick.value)); plt.show()
pick.observe(_show, "value"); _show()
display(pick, out_subj)"""),
md("""## 3. Playground

Move sliders → the diagram updates (token counts, hours of context/future, parameter counts).
Press **Train** → a short run with live curves. Things worth trying:

* `ema_start` 0.9 vs 0.999: low momentum makes the target chase the context encoder (risk of collapse; watch the std curve).
* `gap` > 0: predict further into the future; loss should rise.
* `target_input = full` vs `target_only`: whether target latents may encode the context.
* `time_features` off: forces the model to infer circadian phase from movement.
* `var_reg` > 0: explicit anti-collapse term (VICReg-style)."""),
code("""S = lambda **k: W.IntSlider(continuous_update=False, style={"description_width": "110px"}, **k)
F = lambda **k: W.FloatLogSlider(continuous_update=False, style={"description_width": "110px"}, **k)
w = dict(
    patch_len=W.Dropdown(options=[12, 30, 60, 120], value=60, description="patch_len (steps)"),
    ctx_patches=S(value=96, min=12, max=288, step=12, description="ctx tokens"),
    gap_patches=S(value=0, min=0, max=48, step=1, description="gap tokens"),
    tgt_patches=S(value=24, min=2, max=72, step=2, description="future tokens"),
    d_model=S(value=64, min=32, max=256, step=32, description="d_model"),
    depth=S(value=2, min=1, max=8, description="enc depth"),
    n_heads=W.Dropdown(options=[1, 2, 4, 8], value=4, description="heads"),
    pred_d_model=S(value=48, min=16, max=256, step=16, description="pred d_model"),
    pred_depth=S(value=1, min=1, max=6, description="pred depth"),
    target_input=W.Dropdown(options=["target_only", "full"], value="target_only", description="target input"),
    loss=W.Dropdown(options=["smooth_l1", "mse"], value="smooth_l1", description="loss"),
    var_reg=W.FloatSlider(value=0.0, min=0, max=1, step=0.05, continuous_update=False, description="var_reg"),
    time_features=W.Checkbox(value=True, description="time-of-day channels"),
    lr=F(value=5e-4, base=10, min=-5, max=-2, description="lr"),
    ema_start=W.SelectionSlider(options=[0.9, 0.99, 0.996, 0.999, 0.9999], value=0.996, description="ema_start", continuous_update=False),
    batch_size=W.Dropdown(options=[8, 16, 32, 64, 128], value=32, description="batch"),
    steps=S(value=300, min=50, max=3000, step=50, description="steps"),
)

def cfg_from_widgets():
    cfg = copy.deepcopy(DEFAULTS)
    cfg["data"].update(processed_dir=DATA, max_windows_per_subject=400)
    for k in ["patch_len", "ctx_patches", "gap_patches", "tgt_patches", "time_features"]:
        cfg["window"][k] = w[k].value
    cfg["window"]["stride_patches"] = max(1, w["ctx_patches"].value // 16)
    for k in ["d_model", "depth", "n_heads", "pred_d_model", "pred_depth", "target_input", "loss", "var_reg"]:
        cfg["model"][k] = w[k].value
    cfg["train"].update(lr=w["lr"].value, ema_start=w["ema_start"].value, batch_size=w["batch_size"].value,
                        steps=w["steps"].value, warmup=max(10, w["steps"].value // 10),
                        val_every=max(25, w["steps"].value // 6), ckpt_every=0)
    cfg["log"].update(out_dir="runs/notebook", log_every=max(5, w["steps"].value // 60), tensorboard=False)
    return cfg

out_arch, out_live, out_post = W.Output(), W.Output(), W.Output()
STEP_SEC = Subject(SUBJECTS[0]).step_sec

def draw_arch(_=None):
    cfg = cfg_from_widgets()
    n_ch = 8 + (2 if cfg["window"]["time_features"] else 0)
    if cfg["model"]["d_model"] % cfg["model"]["n_heads"] or cfg["model"]["pred_d_model"] % cfg["model"]["n_heads"]:
        with out_arch:
            out_arch.clear_output(wait=True); print("d_model and pred d_model must be divisible by heads")
        return
    pc = build_model(cfg, n_ch).param_counts()
    with out_arch:
        out_arch.clear_output(wait=True)
        viz.draw_architecture(cfg, n_ch, pc, step_sec=STEP_SEC); plt.show()

for x in w.values():
    x.observe(draw_arch, "value")

live = viz.LivePlot(out_live)
RUNS, _data_cache = [], {}
LAST = {}

def get_data(cfg):
    key = (tuple(sorted(cfg["window"].items())), cfg["data"]["processed_dir"])
    if key not in _data_cache:
        tr, va = split_subjects(list_subjects(cfg["data"]["processed_dir"]), 0.2, 0)
        spec = WindowSpec(**cfg["window"])
        tds = JEPAWindows(tr, spec, max_windows_per_subject=400)
        _data_cache[key] = (tds, JEPAWindows(va, spec, normalizer=tds.norm))
    return _data_cache[key]

def run_experiment(_=None):
    cfg = cfg_from_widgets()
    m = cfg["model"]
    label = f"d{m['d_model']} L{m['depth']} P{m['pred_depth']} lr{cfg['train']['lr']:.0e} ema{cfg['train']['ema_start']}"
    btn.disabled = True; btn.description = "training..."
    try:
        data = get_data(cfg)
        live.start(label)
        model, hist, _ = train(cfg, callback=live, data=data, verbose=False)
        last = hist[-1]
        RUNS.append({"run": label, "train_loss": last["train/loss"], "val_loss": last.get("val/loss"),
                     "z_std": last["train/z_ctx_std"], "sec": round(last["time"], 1)})
        LAST.update(model=model, data=data, cfg=cfg)
        with out_post:
            out_post.clear_output(wait=True)
            display(pd.DataFrame(RUNS).round(4))
            viz.plot_embeddings(model, data[0]); plt.show()
    finally:
        btn.disabled = False; btn.description = "Train"

btn = W.Button(description="Train", button_style="success", icon="play")
btn.on_click(run_experiment)
col = lambda ks: W.VBox([w[k] for k in ks])
panel = W.HBox([col(["patch_len", "ctx_patches", "gap_patches", "tgt_patches", "time_features"]),
                col(["d_model", "depth", "n_heads", "pred_d_model", "pred_depth", "target_input"]),
                col(["loss", "var_reg", "lr", "ema_start", "batch_size", "steps"])])
display(panel, out_arch, btn, out_live, out_post)
draw_arch()"""),
md("""## 4. Linear probe

Subject embedding = mean over all context windows. Compared against the same network with random weights
and classic actigraphy summaries (ENMO percentiles, L5/M10, relative amplitude).
On synthetic data the targets are the generator's own `irregularity` / `irregular_sleep`.
For real HBN, set `LABELS` to your phenotype table (needs the HBN DUA) with an `EID` column."""),
code("""if LABELS is not None and LAST:
    model, (tds, vds), cfg = LAST["model"], LAST["data"], LAST["cfg"]
    all_ds = JEPAWindows(SUBJECTS, WindowSpec(**cfg["window"]), normalizer=tds.norm)
    for target in [c for c in LABELS.columns if c != "EID"][:3]:
        print("==", target); display(compare(model, all_ds, LABELS, target))
else:
    print("Train a model above first (and set LABELS for real data).")"""),
md("""## 5. Scale up

* **Modal** (GPU, preferred): `modal run modal_app.py::preprocess --n 0` then
  `modal run modal_app.py::train --config configs/gpu.yaml`. TensorBoard logs land in the `hbn-jepa-runs` volume;
  W&B: `modal secret create wandb WANDB_API_KEY=...`, set `log.wandb: true`, run with `HBN_WANDB=1`.
* **Any GPU box**: `bash scripts/gpu_box.sh`.
* Then: `python -m hbn_jepa.probe --ckpt runs/gpu/last.pt --processed data/processed --labels pheno.csv --target ...`"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/01_prototype.ipynb")
print("wrote notebooks/01_prototype.ipynb")
