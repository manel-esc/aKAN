"""
Output helpers shared by every network: config loading, output folders, results.json, report sections.

results.json (same layout for every network and for hardware runs; read it with json.load):
    model          'akan', 'mlp', 'spline_kan' or 'akan_hardware'
    task           {name, type}
    architecture   {layers, ... model-specific sizes}
    parameters     number of trainable parameters that are actually used
    dataset        size, features, class counts, split procedure, seeds (common.datasets.dataset_info)
    results        {split: {condition: {metric: value, ...}}}
                   split: train / test (hardware: the measured point set); condition: clean, noisy (RNPU-KAN with
                   device noise), hardware, hardware_uncorrected, hardware_recalibrated, simulation
    config         the settings of the run;  created, out_dir
"""
import os
import sys
import json
from datetime import datetime

import numpy as np

from common.metrics import CLS_METRICS, REG_METRICS


def load_yaml(path):
    import yaml
    with open(path, encoding='utf-8') as fh:
        return yaml.safe_load(fh)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # the akan folder


def find_config(config_path, script_file):
    """config_path as given (relative to the folder you run from), else relative to the akan folder, else next to
    the script, else in akan/configs/ by file name."""
    if os.path.exists(config_path):
        return config_path
    here = os.path.dirname(os.path.abspath(script_file))
    for alt in (os.path.join(ROOT, config_path), os.path.join(here, os.path.basename(config_path)),
                os.path.join(ROOT, 'configs', os.path.basename(config_path))):
        if os.path.exists(alt):
            return alt
    sys.exit(f"Config file not found: {config_path} (set CONFIG_PATH at the top of {os.path.basename(script_file)})")


def make_out_dir(base, default_parent):
    """A set folder gets the date and time appended (<dir>_<date_time>); None = <default_parent>/<date_time>."""
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = (base.rstrip('/\\') + '_' + ts) if base else os.path.join(default_parent, ts)
    os.makedirs(out, exist_ok=True)
    return out


def _clean(o):
    """JSON-safe: numpy types to python, NaN to null."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def write_results_json(out_dir, model, task, architecture, parameters, dataset, results, config=None, **extra):
    d = dict(model=model, task=dict(name=(dataset or {}).get('name'), type=task), architecture=architecture,
             parameters=None if parameters is None else int(parameters), dataset=dataset, results=results,
             config=config, created=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), out_dir=os.path.abspath(out_dir),
             **extra)
    with open(os.path.join(out_dir, 'results.json'), 'w', encoding='utf-8') as fh:
        json.dump(_clean(d), fh, indent=1)


def dataset_section(ds):
    """Markdown lines: dataset and protocol (size, split, seeds, normalisation, class balance, class weights)."""
    L = ["## Dataset and protocol\n"]
    if ds.get('description'):
        L.append(f"- **{ds['name']}**: {ds['description']}; "
                 + (f"file(s): `{ds['path']}`" if ds.get('path') else "downloaded from the UCI repository (ucimlrepo)"))
    L += [f"- size: {ds['n_samples']} samples, {ds['n_features']} features"
          + (f" (stratified random subset of the full set, max_samples {ds['max_samples']})"
             if ds.get('max_samples') and ds.get('description') else ""),
          f"- split: {'time-ordered (last part = test) ' if ds.get('split') == 'time' else ('stratified ' if ds['stratified'] else '') + 'random '}{100 * (1 - ds['test_fraction']):.0f}/"
          f"{100 * ds['test_fraction']:.0f} train/test, {ds['n_train']} / {ds['n_test']} samples, "
          f"split seed {ds['split_seed']} (task.seed); indices in split.npz",
          f"- seeds: initialisation {ds['init_seed']}, training order {ds['training_seed']} (training.seed)",
          f"- input normalisation: {ds['normalization']}"]
    if ds.get('target'):
        L.append(f"- target: {ds['target']}" + (" (log(1 + y))" if ds.get('log_target') else "")
                 + f"; inputs: {', '.join(ds.get('inputs', []))}")
    if 'class_counts' in ds:
        L.append("- class balance: " + "; ".join(
            f"{s} " + ", ".join(f"class {c}: {n} ({100 * n / max(sum(v), 1):.1f} %)" for c, n in enumerate(v))
            for s, v in ds['class_counts'].items()))
        L.append("- class weights in the loss: " + (str(ds['class_weights']) if ds.get('class_weights') else "none"))
    return L + [""]


def results_section(res, task, noise_note=None):
    """Markdown lines: one row per metric, columns = split (and 'with noise' when present), plus confusion matrices."""
    metrics = CLS_METRICS if task == 'classification' else REG_METRICS
    has_noise = all('noisy' in r for r in res.values())
    cols = [(s, 'clean') for s in res] + ([(s, 'noisy') for s in res] if has_noise else [])
    cols = sorted(cols, key=lambda c: (list(res).index(c[0]), c[1] == 'noisy'))
    L = ["## Results\n"]
    if noise_note and has_noise:
        L.append(noise_note + "\n")
    if task == 'classification':
        L.append("Binary: precision, recall, F1 for class 1; specificity = recall of class 0; ROC-AUC from the "
                 "continuous network output.\n")
    L += ["| metric | " + " | ".join(s + (' with noise' if c == 'noisy' else '') for s, c in cols) + " |",
          "|---|" + "---|" * len(cols)]
    for k in metrics:
        cells = []
        for s, c in cols:
            r = res[s][c]
            v, sd = r.get(k), r.get(k + '_std', 0.0)
            cells.append('—' if v is None or (isinstance(v, float) and np.isnan(v)) else
                         f"{v:.4f}" + (f" ± {sd:.4f}" if sd else ''))
        L.append(f"| {k.replace('_', ' ')} | " + " | ".join(cells) + " |")
    if task == 'classification':
        for s, r in res.items():
            if 'confusion' not in r['clean']:
                continue
            cm = np.array(r['clean']['confusion'])
            L += [f"\nConfusion matrix, {s} (rows = true class, columns = predicted):\n",
                  "| | " + " | ".join(f"pred {c}" for c in range(len(cm))) + " |", "|---|" + "---|" * len(cm)]
            L += [f"| true {c} | " + " | ".join(str(v) for v in row) + " |" for c, row in enumerate(cm)]
    return L + [""]
