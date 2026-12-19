"""
1-D regression on hardware, as in the paper figure (sine, J0(15x), ...): the target function in black and, per group of
hardware runs (e.g. 2 RNPUs / 3 RNPUs), every run as a line plus an envelope between the runs (transparent), and a
second legend with the average MSE of each group.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH. Every run is a folder
of akan_hardware_inference.py (or its hardware_results.npz). The target is the task's exact function (from the kan.pt
the run used), drawn on a fine grid; the MSE of a run is computed on its own measured points against that function.

Runs of one group may use different points (test points or a grid): their curves are interpolated onto a common grid
for the envelope (only inside the input range all runs of the group cover).

Saved: <output>.png / .pdf / .svg and <output>_mse.csv (MSE per run and per group).
"""
import os
import sys
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import torch

from common.reporting import load_yaml
from common.paths import find_file

CONFIG_PATH = 'configs/plot_hardware_regression_config.yaml'
CONDITIONS = {'hardware': 'pred_hardware', 'hardware_recalibrated': 'pred_hardware_recalibrated',
              'hardware_uncorrected': 'pred_hardware_uncorrected', 'simulation': 'pred_simulation'}


def target_function(dc):
    """The exact 1-D task function y = f(x) of the task settings dc."""
    from common.datasets import FUNCS_1D
    name = dc.get('name')
    if name in FUNCS_1D:
        return FUNCS_1D[name]
    if name == 'bessel1d':
        from scipy.special import jv
        order, k = float(dc.get('bessel_order', 0)), float(dc.get('bessel_k', 20.0))
        return lambda x: jv(order, k * x)
    sys.exit(f"plot_hardware_regression: task '{name}' is not a 1-D function task")


def load_run(path, condition):
    """x (sorted), prediction, the task settings and the run folder of one hardware run."""
    path = find_file(path)
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    d = np.load(os.path.join(folder, 'hardware_results.npz'), allow_pickle=False)
    key = CONDITIONS[condition]
    if key not in d.files or d[key].size == 0:
        sys.exit(f"{folder}: no '{condition}' predictions in this run")
    X, p = d['X'], d[key]
    if X.ndim != 2 or X.shape[1] != 1:
        sys.exit(f"{folder}: not a 1-D task")
    cfg = load_yaml(os.path.join(folder, 'config.yaml'))
    kan = find_file(cfg['kan'], hints=[folder, os.path.dirname(folder)])
    dc = torch.load(kan, map_location='cpu')['task']
    o = np.argsort(X[:, 0])
    return X[o, 0].astype(float), np.asarray(p, float)[o, 0], dc, folder


def envelope(Y, mode):
    """Y: (runs, points). mode: minmax | std <k> | quantile <lo> <hi>."""
    parts = str(mode).split()
    if parts[0] == 'minmax':
        return Y.min(0), Y.max(0)
    if parts[0] == 'std':
        k, m, s = float(parts[1]) if len(parts) > 1 else 1.0, Y.mean(0), Y.std(0, ddof=1) if len(Y) > 1 else 0 * Y[0]
        return m - k * s, m + k * s
    if parts[0] == 'quantile':
        lo, hi = (float(parts[1]), float(parts[2])) if len(parts) > 2 else (10.0, 90.0)
        return np.percentile(Y, lo, axis=0), np.percentile(Y, hi, axis=0)
    sys.exit("envelope must be 'minmax', 'std <k>' or 'quantile <lo> <hi>'")


def sci(v, digits=1):
    """3.2e-02 -> 3.2 x 10^-2 (mathtext)."""
    if not np.isfinite(v) or v == 0:
        return f"{v:g}"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return rf"${m:.{digits}f}\times10^{{{e}}}$"


def plot(cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    st = cfg.get('style') or {}
    fs = float(st.get('font_size', 7))
    plt.rcParams.update({'font.size': fs, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    cond = cfg.get('condition', 'hardware')
    assert cond in CONDITIONS, f"condition must be one of {list(CONDITIONS)}"
    default_colors = ['#0072B2', '#7B3FA0', '#009E73', '#D55E00', '#CC79A7']

    groups, task = [], None
    for gi, g in enumerate(cfg['groups']):
        runs = [load_run(p, cond) for p in g['runs']]
        for _, _, dc, folder in runs:
            if task is None:
                task = dc
            elif {k: dc.get(k) for k in ('name', 'bessel_k', 'bessel_order')} != \
                    {k: task.get(k) for k in ('name', 'bessel_k', 'bessel_order')}:
                sys.exit(f"{folder}: another task than the first run ({dc.get('name')} vs {task.get('name')})")
        groups.append(dict(label=g['label'], color=g.get('color') or default_colors[gi % len(default_colors)],
                           runs=runs))
    f = target_function(task)

    # MSE per run on its own points, against the exact function
    rows = []
    for g in groups:
        g['mse'] = [float(np.mean((p - f(x)) ** 2)) for x, p, _, _ in g['runs']]
        rows += [dict(group=g['label'], run=folder, mse=m) for (_, _, _, folder), m in zip(g['runs'], g['mse'])]
        rows.append(dict(group=g['label'], run='MEAN', mse=float(np.mean(g['mse']))))

    fig, ax = plt.subplots(figsize=(float(st.get('width_in', 2.3)), float(st.get('height_in', 1.55))))
    xlo = min(r[0].min() for g in groups for r in g['runs'])
    xhi = max(r[0].max() for g in groups for r in g['runs'])
    xt = np.linspace(xlo, xhi, 1000)
    ax.plot(xt, f(xt), color=st.get('target_color', 'black'), lw=float(st.get('target_width', 1.0)), zorder=6)
    alpha_env = st.get('envelope_alpha', [0.4, 0.5])
    for gi, g in enumerate(groups):
        lo = max(r[0].min() for r in g['runs'])
        hi = min(r[0].max() for r in g['runs'])
        xg = np.linspace(lo, hi, int(cfg.get('envelope_points', 400)))
        Y = np.array([np.interp(xg, x, p) for x, p, _, _ in g['runs']])
        if len(Y) > 1 and cfg.get('envelope', 'minmax'):
            el, eh = envelope(Y, cfg.get('envelope', 'minmax'))
            a = alpha_env[gi % len(alpha_env)] if isinstance(alpha_env, list) else float(alpha_env)
            ax.fill_between(xg, el, eh, color=g['color'], alpha=a, lw=0, zorder=2 + gi)
        if cfg.get('show_runs', True):
            for x, p, _, _ in g['runs']:
                ax.plot(x, p, color=g['color'], lw=float(st.get('run_width', 1.0)),
                        alpha=float(st.get('run_alpha', 1.0)), zorder=5)
    if cfg.get('show_points', False):
        for g in groups:
            for x, p, _, _ in g['runs']:
                ax.plot(x, p, '.', ms=1.5, color=g['color'], zorder=5)

    # look (as the paper figures)
    ax.set_xlabel(cfg.get('xlabel', 'Input'), labelpad=0.0, fontsize=fs + 1)
    ax.set_ylabel(cfg.get('ylabel', 'Output'), labelpad=0.0, fontsize=fs + 1)
    if cfg.get('xlim'):
        ax.set_xlim(*cfg['xlim'])
    if cfg.get('ylim'):
        ax.set_ylim(*cfg['ylim'])
    ax.tick_params(axis='both', which='major', labelsize=fs, pad=0.5, length=2, direction='out')
    ax.grid(True, which='major', color='#D9D9D9', linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
        s.set_color('#4D4D4D')

    lk = dict(borderpad=0.2, labelspacing=0.1, handlelength=1.0, handleheight=0.35, handletextpad=0.4,
              borderaxespad=0.25, fontsize=fs, frameon=bool(st.get('legend_frame', False)))
    h = [Line2D([], [], color=st.get('target_color', 'black'), lw=1.2)]
    lab = [cfg.get('target_label', 'Target')]
    for gi, g in enumerate(groups):
        h.append(Line2D([], [], color=g['color'], lw=2.0))
        lab.append(g['label'])
    leg1 = ax.legend(h, lab, loc=cfg.get('legend_loc', 'upper left'), **lk)
    if cfg.get('mse_legend', True):
        ax.add_artist(leg1)
        hm = [Patch(facecolor=g['color'], edgecolor='none') for g in groups]
        lm = [sci(float(np.mean(g['mse'])), int(st.get('mse_digits', 1))) for g in groups]
        ax.legend(hm, lm, loc=cfg.get('mse_legend_loc', 'lower right'), title=cfg.get('mse_title', 'Avg. MSE'),
                  title_fontsize=fs, **lk)
    m = cfg.get('margins') or {}
    fig.subplots_adjust(left=m.get('left', 0.17), right=m.get('right', 0.98), bottom=m.get('bottom', 0.2),
                        top=m.get('top', 0.97))

    out = cfg.get('output') or 'results/figures/hardware_regression'
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext in cfg.get('formats', ['png', 'pdf', 'svg']):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)
    with open(out + '_mse.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['group', 'run', 'mse'])
        w.writeheader()
        w.writerows(rows)
    for g in groups:
        print(f"{g['label']}: {len(g['runs'])} runs, MSE per run {[f'{v:.3g}' for v in g['mse']]}, "
              f"mean {np.mean(g['mse']):.3g}")
    print(f"Saved {out}.{{{','.join(cfg.get('formats', ['png', 'pdf', 'svg']))}}} and {out}_mse.csv")
    return out


def run(config_path=CONFIG_PATH):
    return plot(load_yaml(config_path))


if __name__ == '__main__':
    run(CONFIG_PATH)
