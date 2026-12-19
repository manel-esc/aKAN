"""
Repeated trials: the same settings trained n_trials times with different seeds, summarised as mean ± std.
Works for every network: model akan, mlp or spline_kan (experiments/models.py).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Per trial t (t = 0 .. n_trials-1) the seeds in `vary` are set to seed_offset + t:
    split     task.seed            (which samples are in the train/test split; also a max_samples subset)
    init      <section>.init_seed  (network initialisation; RNPU-KAN: also the random input electrodes)
    training  training.seed        (batch order)
Everything else comes from the base config of that network.

Saved in the trials folder: trial_<t>_<date_time>/ (a normal training run each, with its results.json),
trials.csv (one row per trial), trials_summary.md (dataset, protocol, mean ± std of every metric).
"""
import os
import sys
import json
import copy
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import yaml

from common.metrics import metric_names
from common.reporting import load_yaml, find_config, dataset_section, _clean
from experiments.models import model_entry, runner, load_base

CONFIG_PATH = 'configs/trials_config.yaml'


def flatten_results(r):
    """results.json -> {split_condition_metric: value} (no std / confusion entries)."""
    row = {}
    for split, rr in r['results'].items():
        for cond, m in rr.items():
            for k, v in m.items():
                if not k.endswith('_std') and k != 'confusion':
                    row[f'{split}_{cond}_{k}'] = v
    return row


def run_trials(base, model, n_trials, vary, seed_offset, out_dir, overrides=None, quiet_label=''):
    """Train n_trials times. base: full settings (load_base); overrides: {key: value} for the network section.
    Returns one dict per trial (seed, folder, parameters, architecture, dataset, flattened metrics)."""
    name, entry = model_entry(model)
    run = runner(name)
    rows = []
    for t in range(n_trials):
        cfg = copy.deepcopy(base)
        sec = cfg.setdefault(entry['section'], {}) or {}
        cfg[entry['section']] = sec
        sec.update(overrides or {})
        s = seed_offset + t
        if 'split' in vary:
            cfg['task']['seed'] = s
        if 'init' in vary:
            sec['init_seed'] = s
        if 'training' in vary:
            cfg['training']['seed'] = s
        cfg.setdefault('output', {})['dir'] = os.path.join(out_dir, f'trial_{t}')
        cpath = os.path.join(out_dir, f'trial_{t}_config.yaml')
        with open(cpath, 'w', encoding='utf-8') as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        print(f"\n===== {quiet_label}trial {t + 1}/{n_trials} (seed {s}) =====")
        d = run(cpath)
        with open(os.path.join(d, 'results.json'), encoding='utf-8') as fh:
            r = json.load(fh)
        rows.append(dict(trial=t, seed=s, dir=d, parameters=r.get('parameters'), architecture=r.get('architecture'),
                         dataset=r['dataset'], task=r['task']['type'], metrics=flatten_results(r)))
    return rows


def mean_std(rows, key):
    v = np.array([np.nan if r['metrics'].get(key) is None else r['metrics'][key] for r in rows], float)
    if np.all(np.isnan(v)):
        return np.nan, np.nan
    return float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.sum(~np.isnan(v)) > 1 else 0.0


def write_trials_csv(path, rows, extra_cols=None):
    keys = sorted({k for r in rows for k in r['metrics']})
    extra_cols = extra_cols or []
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(','.join([c for c, _ in extra_cols] + ['trial', 'seed', 'parameters'] + keys + ['dir']) + '\n')
        for r in rows:
            vals = [str(f(r)) for _, f in extra_cols] + [str(r['trial']), str(r['seed']), str(r['parameters'])]
            vals += ['' if r['metrics'].get(k) is None else f"{r['metrics'][k]:.6g}" for k in keys]
            fh.write(','.join(vals + [r['dir']]) + '\n')


def main(config_path=CONFIG_PATH):
    tcfg = load_yaml(find_config(config_path, __file__))
    name, entry = model_entry(tcfg.get('model', 'akan'))
    base = load_base(name, tcfg['base_config'])
    n, off = int(tcfg.get('n_trials', 5)), int(tcfg.get('seed_offset', 0))
    vary = tcfg.get('vary', ['split', 'init', 'training'])
    task_name = base['task'].get('name')
    out = tcfg.get('output_dir') or os.path.join('results', f'{name}_trials', str(task_name))
    out = out.rstrip('/\\') + '_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(out, exist_ok=True)
    print(f"{n} trials of {name} on {task_name}, varying {vary} seeds from {off}. Output: {out}")
    rows = run_trials(base, name, n, vary, off, out)
    write_trials_csv(os.path.join(out, 'trials.csv'), rows)

    task = rows[0]['task']
    ds = rows[0]['dataset']
    L = [f"# Repeated trials: {task_name} ({name})\n",
         f"{datetime.now():%Y-%m-%d %H:%M}. {n} trials of `{tcfg['base_config']}`; per trial t the seeds "
         f"{', '.join(vary)} = {off} + t (task.seed / {entry['section']}.init_seed / training.seed). Mean ± std over "
         f"trials (sample std). Architecture {rows[0]['architecture']}, {rows[0]['parameters']} parameters.\n"]
    L += dataset_section(ds)
    if 'split' in vary:
        L.append("A new split per trial (the sizes above are for trial 0).\n")
    conds = sorted({k.split('_')[1] for k in rows[0]['metrics']})
    cols = [(s, c) for s in ('train', 'test') for c in ('clean', 'noisy') if c in conds]
    L += ["## Results (mean ± std over trials)\n",
          "| metric | " + " | ".join(s + (' with noise' if c == 'noisy' else '') for s, c in cols) + " |",
          "|---|" + "---|" * len(cols)]
    for m in metric_names(task):
        cells = []
        for s, c in cols:
            mu, sd = mean_std(rows, f'{s}_{c}_{m}')
            cells.append('—' if np.isnan(mu) else f"{mu:.4f} ± {sd:.4f}")
        L.append(f"| {m.replace('_', ' ')} | " + " | ".join(cells) + " |")
    L += ["", "Per-trial values: trials.csv; each trial's report, results.json and split.npz are in its folder."]
    with open(os.path.join(out, 'trials_summary.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(out, 'results.json'), 'w', encoding='utf-8') as fh:
        json.dump(_clean(dict(model=name, kind='trials', task=dict(name=task_name, type=task), n_trials=n, vary=vary,
                       seed_offset=off, architecture=rows[0]['architecture'], parameters=rows[0]['parameters'],
                       dataset=ds, trials=[dict(trial=r['trial'], seed=r['seed'], dir=r['dir'], metrics=r['metrics'])
                                           for r in rows],
                       summary={k: dict(zip(('mean', 'std'), mean_std(rows, k))) for k in rows[0]['metrics']})),
                  fh, indent=1)
    print(f"\nSaved {out}/trials_summary.md")
    return out


if __name__ == '__main__':
    main(CONFIG_PATH)
