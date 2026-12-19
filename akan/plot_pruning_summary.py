"""
Pruning summary over seeds (the cost panel of a sparsity experiment): for every stage of the sparsity runs of
akan/train_akan.py (trained -> sparse -> pruned -> fine-tuned), the test error WITH DEVICE NOISE (mean +- std over the
seeds, every seed as a dot) and the number of RNPUs; optionally a reference (the small KAN trained directly, a
dashed line with its +- std band) and hardware results of the pruned network (pentagons).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Runs: every results.json with a 'sparsity' section below the given folders (e.g. the size-sweep folder with your 5
trials). Stage errors with noise need runs made with the current train_akan.py (older runs: only the final stage has
a noisy error, taken from results.json; the other stages are left out with a warning).

Saved in output_dir: pruning_summary.png / .pdf / .svg and pruning_summary.csv (per stage: mean, std, seeds, RNPUs).
"""
import os
import sys
import json
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

CONFIG_PATH = 'configs/plot_pruning_summary_config.yaml'
STAGE_LABELS = {'initial': 'Initial', 'trained': 'Trained', 'sparse': 'Sparse', 'pruned': 'Pruned',
                'finetuned': 'Pruned +\nfine-tuned'}


def find_results(paths, want):
    """results.json files below the paths; want(d) -> keep it."""
    from common.paths import find_file
    out = []
    for p in paths if isinstance(paths, list) else [paths]:
        p = find_file(p)
        files = [p] if p.endswith('.json') else [os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs
                                                  if f == 'results.json']
        for f in sorted(files):
            try:
                d = json.load(open(f, encoding='utf-8'))
            except ValueError:
                continue
            if want(d):
                out.append((f, d))
    return out


def key_of(d):
    return 'rmse' if (d.get('task') or {}).get('type', 'regression') == 'regression' else 'accuracy'


def stage_values(runs, metric, split):
    """{stage: list of (value, n_rnpus, run)}; metric noisy | clean."""
    per, warned = {}, False
    for f, d in runs:
        k = key_of(d)
        for st in d['sparsity'].get('stages', []):
            if metric == 'noisy':
                v = st.get(f'{split}_noisy')
                if v is None and st['stage'] == 'finetuned':
                    v = ((d.get('results') or {}).get(split) or {}).get('noisy', {}).get(k)   # final = fine-tuned
                if v is None:
                    if not warned:
                        print(f"WARNING: {f}: no {split} error with noise per stage (run made before this was "
                              f"saved); only the final stage is used for such runs")
                        warned = True
                    continue
            else:
                v = st.get(split)
            per.setdefault(st['stage'], []).append((float(v), int(st['n_rnpus']), f, tuple(st['effective_layers'])))
    return per


def run(config_path=CONFIG_PATH):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from common.reporting import load_yaml, find_config
    from common.tol_colors import HIGH_CONTRAST
    cfg = load_yaml(find_config(config_path, __file__))
    st_ = cfg.get('style') or {}
    fs = float(st_.get('font_size', 7))
    plt.rcParams.update({'font.size': fs, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    metric, split = cfg.get('metric', 'noisy'), cfg.get('split', 'test')

    runs = find_results(cfg['runs'], lambda d: d.get('model') == 'akan' and d.get('sparsity'))
    if not runs:
        raise SystemExit("no sparsity runs (results.json with a 'sparsity' section) below " + str(cfg['runs']))
    finals = {}
    for f, d in runs:
        finals.setdefault(tuple(d['sparsity']['effective_layers']), []).append(f)
    only = cfg.get('only_shape')
    if only:
        runs = [(f, d) for f, d in runs if list(d['sparsity']['effective_layers']) == list(only)]
        if not runs:
            raise SystemExit(f"no run ended as {only}; final shapes: { {str(list(k)): len(v) for k, v in finals.items()} }")
    key = key_of(runs[0][1])
    per = stage_values(runs, metric, split)
    stages = [s for s in (cfg.get('stages') or ['trained', 'sparse', 'pruned', 'finetuned']) if s in per]
    if 'trained' in (cfg.get('stages') or ['trained']) and 'trained' not in per and 'initial' in per:
        stages = ['initial'] + stages

    # reference: the small KAN trained directly
    ref = None
    if cfg.get('reference'):
        rr = find_results(cfg['reference'], lambda d: d.get('model') == 'akan' and not d.get('sparsity'))
        vals = [((d.get('results') or {}).get(split) or {}).get(metric, {}).get(key) for _, d in rr]
        vals = [float(v) for v in vals if v is not None]
        if vals:
            arch = rr[0][1].get('architecture', {})
            ref = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                       n=len(vals), n_rnpus=arch.get('n_rnpus'), layers=arch.get('layers'))
    # hardware results per stage
    hw = {}
    for stg, paths in (cfg.get('hardware') or {}).items():
        for _, d in find_results(paths, lambda d: d.get('model') == 'akan_hardware'):
            v = ((d.get('results') or {}).get(split) or {}).get(cfg.get('hardware_condition', 'hardware'), {}).get(key)
            if v is not None:
                hw.setdefault(stg, []).append(float(v))

    col = cfg.get('color') or HIGH_CONTRAST['blue']
    fig, ax = plt.subplots(figsize=(float(st_.get('width_in', 2.6)), float(st_.get('height_in', 1.9))))
    x = np.arange(len(stages))
    rows = []
    for i, s in enumerate(stages):
        v = np.array([q[0] for q in per[s]])
        n = [q[1] for q in per[s]]
        m, sd = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        ax.bar(i, m, width=0.62, color=col, alpha=float(st_.get('bar_alpha', 0.85)), zorder=2,
               edgecolor='none')
        if len(v) > 1:
            ax.errorbar(i, m, yerr=sd, color='k', lw=0.8, capsize=2, zorder=4)
        if cfg.get('show_seeds', True):
            jit = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.07
            ax.scatter(i + jit, v, s=6, color='k', zorder=5, linewidth=0)
        if cfg.get('show_rnpus', True):
            lab = f"{min(n)}" if min(n) == max(n) else f"{min(n)}–{max(n)}"
            top = max(m + sd, v.max())
            ax.annotate(lab, (i, top), xytext=(0, 2), textcoords='offset points', ha='center', va='bottom',
                        fontsize=fs - 1)
        if s in hw:
            ax.scatter([i] * len(hw[s]), hw[s], s=26, marker='p', color=HIGH_CONTRAST['red'], zorder=6,
                       edgecolor='k', linewidth=0.4, label='hardware' if i == stages.index(s) else None)
        rows.append(dict(stage=s, mean=m, std=sd, n_seeds=len(v), values=' '.join(f'{q:.5g}' for q in v),
                         n_rnpus=lab, hardware=' '.join(f'{q:.5g}' for q in hw.get(s, []))))
    if ref:
        # in the legend (not written on the line: it would cross the bars and the RNPU numbers)
        ax.axhline(ref['mean'], color='0.25', lw=0.8, ls=(0, (4, 2)), zorder=3,
                   label=cfg.get('reference_label') or f"{ref['layers']} trained directly"
                   + (f" ({ref['n_rnpus']} RNPUs)" if ref.get('n_rnpus') else ''))
        if ref['std'] > 0:
            ax.axhspan(ref['mean'] - ref['std'], ref['mean'] + ref['std'], color='0.6', alpha=0.25, lw=0, zorder=1)
        rows.append(dict(stage='reference', mean=ref['mean'], std=ref['std'], n_seeds=ref['n'], values='',
                         n_rnpus=ref.get('n_rnpus'), hardware=''))
    ax.set_xticks(x)
    ax.set_xticklabels([(cfg.get('stage_labels') or {}).get(s, STAGE_LABELS.get(s, s)) for s in stages],
                       fontsize=fs - 0.5)
    if cfg.get('ylog', False):
        ax.set_yscale('log')
    if cfg.get('ylim'):
        ax.set_ylim(*cfg['ylim'])
    else:
        ax.set_ylim(bottom=0 if not cfg.get('ylog') else None, top=ax.get_ylim()[1] * 1.12)
    unit = {'rmse': 'RMSE', 'accuracy': 'Accuracy'}[key]
    ax.set_ylabel(cfg.get('ylabel') or f"{split.capitalize()} {unit}" + (' with noise' if metric == 'noisy' else ''))
    ax.tick_params(labelsize=fs - 0.5, length=2, pad=1)
    ax.grid(axis='y', color='#E0E0E0', lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    if (hw or ref) and cfg.get('legend', True):
        ax.legend(fontsize=fs - 1, frameon=False, loc=cfg.get('legend_loc', 'upper right'))
    m = cfg.get('margins') or {}
    fig.subplots_adjust(left=m.get('left', 0.2), right=m.get('right', 0.97), bottom=m.get('bottom', 0.2),
                        top=m.get('top', 0.95))

    from common.reporting import make_out_dir
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'figures', 'pruning_summary'))
    for ext in cfg.get('formats', ['png', 'pdf', 'svg']):
        fig.savefig(os.path.join(out, f'pruning_summary.{ext}'), dpi=300)
    plt.close(fig)
    with open(os.path.join(out, 'pruning_summary.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shapes = ", ".join(f"{len(v)} x {list(k)}" for k, v in sorted(finals.items(), key=lambda q: -len(q[1])))
    print(f"{len(runs)} sparsity runs used" + (f" (only {only})" if only else "") + f"; final shapes of all runs: "
          f"{shapes}")
    for r in rows:
        print(f"  {r['stage']:>9}: {r['mean']:.4g} ± {r['std']:.2g} ({r['n_seeds']} seeds), RNPUs {r['n_rnpus']}"
              + (f", hardware {r['hardware']}" if r['hardware'] else ''))
    print(f"Saved {out}/pruning_summary.png / .pdf / .svg / .csv")
    return out


if __name__ == '__main__':
    run(CONFIG_PATH)
