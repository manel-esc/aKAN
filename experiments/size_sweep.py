"""
Network-size sweep: train one network type at several sizes (each with repeated trials) and compare.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Sizes per network (experiments/models.py):
    akan     hidden (list of hidden widths), edge_size (RNPUs per edge)
    mlp          hidden
    spline_kan   hidden, grid (G), k (spline order)
Give them either as
    sizes:            every combination of the lists is trained (cartesian product), e.g.
                      {hidden: [[3], [5], [10]], edge_size: [1, 2, 4]} -> 9 networks
    configurations:   an explicit list, e.g. [{hidden: [5], edge_size: 1}, {hidden: [5, 5], edge_size: 2}]
All other settings (task, training, seeds of trial 0, ...) come from base_config. Every size gets n_trials trials with
the same seeds (trials.py), so the sizes are compared on the same splits.

Saved in the sweep folder: one folder per size with its trials, sweep.csv (one row per size x trial: sizes,
parameters, RNPUs, every metric), sweep_summary.md (mean ± std per size), results.json, sweep.png (test metric vs
number of parameters).
"""
import os
import sys
import json
import itertools
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from common.reporting import load_yaml, find_config, dataset_section, _clean
from experiments.models import model_entry, load_base
from experiments.trials import run_trials, mean_std, write_trials_csv

CONFIG_PATH = 'configs/size_sweep_config.yaml'

MAIN = {'regression': ['rmse', 'r2'], 'classification': ['accuracy', 'balanced_accuracy', 'f1', 'mcc', 'roc_auc']}


def size_list(scfg, allowed):
    if scfg.get('configurations'):
        combos = [dict(c) for c in scfg['configurations']]
    else:
        sizes = scfg.get('sizes') or {}
        keys = list(sizes)
        combos = [dict(zip(keys, v)) for v in itertools.product(*[sizes[k] for k in keys])]
    for c in combos:
        bad = [k for k in c if k not in allowed]
        if bad:
            raise SystemExit(f"size setting(s) {bad} not available for this network (allowed: {', '.join(allowed)})")
    return combos


def label(c):
    parts = []
    for k, v in c.items():
        v = 'x'.join(str(w) for w in v) if isinstance(v, (list, tuple)) else str(v)
        parts.append(f'{k}{v}')
    return '_'.join(parts) or 'base'


def main(config_path=CONFIG_PATH):
    scfg = load_yaml(find_config(config_path, __file__))
    name, entry = model_entry(scfg.get('model', 'akan'))
    base = load_base(name, scfg['base_config'])
    combos = size_list(scfg, entry['sizes'])
    n, off = int(scfg.get('n_trials', 3)), int(scfg.get('seed_offset', 0))
    vary = scfg.get('vary', ['split', 'init', 'training'])
    sec = base.get(entry['section']) or {}
    if sec.get('match_parameters_of'):
        print("Note: match_parameters_of is ignored in a size sweep (the sizes are set explicitly)")
        sec['match_parameters_of'] = None
    task_name = base['task'].get('name')
    out = scfg.get('output_dir') or os.path.join('results', f'{name}_size_sweep', str(task_name))
    out = out.rstrip('/\\') + '_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(out, exist_ok=True)
    print(f"Size sweep of {name} on {task_name}: {len(combos)} sizes x {n} trials = {len(combos) * n} trainings. "
          f"Output: {out}")

    allrows, groups = [], []
    for i, c in enumerate(combos):
        d = os.path.join(out, label(c))
        os.makedirs(d, exist_ok=True)
        rows = run_trials(base, name, n, vary, off, d, overrides=c, quiet_label=f"size {i + 1}/{len(combos)} {c}, ")
        for r in rows:
            r['size'] = c
        allrows += rows
        groups.append((c, rows))

    task = allrows[0]['task']
    size_keys = list(entry['sizes'])
    write_trials_csv(os.path.join(out, 'sweep.csv'), allrows, extra_cols=(
        [('size', lambda r: label(r['size']))] +
        [(k, (lambda k: lambda r: '"%s"' % r['architecture'].get(k) if isinstance(r['architecture'].get(k), list)
              else r['architecture'].get(k))(k)) for k in size_keys] +
        [('layers', lambda r: '"%s"' % r['architecture'].get('layers')),
         ('n_rnpus', lambda r: r['architecture'].get('n_rnpus', ''))]))

    conds = sorted({k.split('_')[1] for k in allrows[0]['metrics']})
    test_conds = [c for c in ('clean', 'noisy') if c in conds]
    L = [f"# Size sweep: {name} on {task_name}\n",
         f"{datetime.now():%Y-%m-%d %H:%M}. Base settings `{scfg['base_config']}`; {len(combos)} sizes, {n} trials each "
         f"(seeds {', '.join(vary)} = {off} + t, the same for every size). Mean ± std over trials, test split"
         + (", clean and with device noise" if 'noisy' in test_conds else "") + ".\n"]
    L += dataset_section(allrows[0]['dataset'])
    head = ['size', 'layers'] + (['RNPUs'] if name == 'akan' else []) + ['parameters']
    mcols = [(m, c) for m in MAIN[task] for c in test_conds]
    L += ["## Results\n", "| " + " | ".join(head + [m.replace('_', ' ') + (' (noise)' if c == 'noisy' else '')
                                                      for m, c in mcols]) + " |",
          "|" + "---|" * (len(head) + len(mcols))]
    summary = []
    for c, rows in groups:
        a = rows[0]['architecture']
        cells = [label(c), str(a.get('layers'))] + ([str(a.get('n_rnpus'))] if name == 'akan' else []) + \
                [str(rows[0]['parameters'])]
        stats = {}
        for m, cond in mcols:
            mu, sd = mean_std(rows, f'test_{cond}_{m}')
            stats[f'test_{cond}_{m}'] = dict(mean=mu, std=sd)
            cells.append('—' if np.isnan(mu) else f"{mu:.4f} ± {sd:.4f}")
        L.append("| " + " | ".join(cells) + " |")
        summary.append(dict(size=c, label=label(c), architecture=a, parameters=rows[0]['parameters'],
                            trials=[dict(seed=r['seed'], dir=r['dir'], metrics=r['metrics']) for r in rows],
                            summary={k: dict(zip(('mean', 'std'), mean_std(rows, k))) for k in rows[0]['metrics']}))
    L += ["", "Per trial: sweep.csv; every training's report and results.json are in <size>/trial_<t>_<date_time>/."]
    with open(os.path.join(out, 'sweep_summary.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(out, 'results.json'), 'w', encoding='utf-8') as fh:
        json.dump(_clean(dict(model=name, kind='size_sweep', task=dict(name=task_name, type=task), n_trials=n,
                              vary=vary, seed_offset=off, base_config=scfg['base_config'],
                              dataset=allrows[0]['dataset'], sizes=summary)), fh, indent=1)
    make_plot(out, groups, task, name, test_conds)
    print(f"\nSaved {out}/sweep_summary.md")
    return out


def make_plot(out, groups, task, name, conds):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    m = MAIN[task][0]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for cond, mk in zip(conds, ('o', 's')):
        P = [rows[0]['parameters'] for _, rows in groups]
        st = [mean_std(rows, f'test_{cond}_{m}') for _, rows in groups]
        ax.errorbar(P, [s[0] for s in st], yerr=[s[1] for s in st], fmt=mk, capsize=3,
                    label='test' + (' with device noise' if cond == 'noisy' else ''))
        for (c, _), p, s in zip(groups, P, st):
            ax.annotate(label(c), (p, s[0]), fontsize=6, xytext=(3, 3), textcoords='offset points')
    ax.set_xscale('log')
    ax.set_xlabel('trainable parameters'); ax.set_ylabel(m)
    if m == 'rmse':
        ax.set_yscale('log')
    ax.set_title(f'{name}: {m} vs size (mean ± std)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'sweep.png'), dpi=130)
    fig.savefig(os.path.join(out, 'sweep.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    main(CONFIG_PATH)
