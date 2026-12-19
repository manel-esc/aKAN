"""
Energy per inference and area versus test error for EVERY run of one or more size sweeps (Fig. panel b):
the same hardware models as hw_compare.py (aKAN projection, digital MLP on the calibrated SIMD units, and optionally
the digital spline KAN and HERMES), applied to all trials instead of one chosen design.

Run this file (e.g. the Run button in VS Code); settings in the YAML file at CONFIG_PATH. The hardware numbers
(peripherals, tau, digital calibration, HERMES chip) are read from the hw_compare config (hw_config), so the panel
and the table always use the same assumptions.

Saved in output_dir:
  hw_sweep.csv                     one row per run (and per tau for the aKAN): error, energy, latency, area
  hw_sweep_energy.{png,pdf,svg}    energy per inference vs test error
  hw_sweep_area.{png,pdf,svg}      area vs test error
Replot without recomputing: set from_csv to a saved hw_sweep.csv.
"""
import os
import sys
import csv
import copy
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from experiments import hw_compare as hc

CONFIG_PATH = 'configs/hw_sweep_config.yaml'

LABELS = {'akan': 'aKAN', 'mlp_digital': 'Digital MLP', 'spline_kan': 'Digital spline KAN', 'hermes': 'HERMES MLP'}
COLORS = {'akan': '#004488', 'mlp_digital': '#228833', 'spline_kan': '#000000', 'hermes': '#009988'}  # as collect_results
MARKERS = {'akan': 'D', 'mlp_digital': 'v', 'spline_kan': '^', 'hermes': 'P'}
MARKER_SCALE = {'akan': 0.65}
COLS = ['family', 'tau_s', 'design', 'layers', 'parameters', 'trial_dir', 'error', 'condition',
        'energy_J_low', 'energy_J', 'energy_J_high', 'latency_s_low', 'latency_s', 'latency_s_high',
        'area_mm2_low', 'area_mm2', 'area_mm2_high']


def find_runs(sweep, exclude):
    from common.paths import find_file
    root = find_file(sweep)
    runs = []
    for dirpath, dirs, files in os.walk(root):
        dirs.sort()
        if 'results.json' in files:
            rel = os.path.relpath(dirpath, root).replace('\\', '/')
            if not any(x in rel for x in (exclude or [])):
                runs.append(dirpath)
    return runs


def estimate_all(cfg):
    from common.reporting import load_yaml, find_config
    hw = load_yaml(find_config(cfg['hw_config'], __file__))
    hw_fam = hw.get('families') or {}
    rows, cal = [], None
    for fam, fc in (cfg.get('families') or {}).items():
        if not fc or not fc.get('sweeps'):
            continue
        base = copy.deepcopy(hw_fam.get(fam) or {})
        base.update({k: v for k, v in fc.items() if k not in ('sweeps', 'exclude')})
        if fam in ('mlp_digital', 'spline_kan') and cal is None:
            cal = hc.digital_calibration(hw['digital']['calibration'])
        runs = [r for s in fc['sweeps'] for r in find_runs(s, fc.get('exclude'))]
        print(f"{fam}: {len(runs)} runs")
        for run_dir in runs:
            c = dict(base, run=run_dir)
            try:
                if fam == 'akan':
                    info, res = hc.akan_estimate(c)
                    design = f"{info['layers']} E{info['edge_size']}"
                    outs = [(r['tau'], r) for r in res]
                else:
                    if fam == 'mlp_digital':
                        info, r = hc.mlp_digital_estimate(c, cal, hw['digital'])
                        design = str(info['layers'])
                    elif fam == 'spline_kan':
                        info, r = hc.spline_kan_estimate(c, cal, hw['digital'])
                        design = f"{info['layers']} G{info['grid']}"
                    elif fam == 'hermes':
                        info, r = hc.hermes_estimate(c)
                        design = str(info['layers'])
                    else:
                        print(f"  unknown family {fam}, skipped"); break
                    outs = [(None, r)]
            except Exception as e:                                     # a run without the needed files
                print(f"  skipped {run_dir}: {type(e).__name__}: {e}")
                continue
            for tau, r in outs:
                rows.append(dict(family=fam, tau_s=tau, design=design, layers=str(info['layers']),
                                 parameters=info.get('params'), trial_dir=run_dir, error=info['error'],
                                 condition=info['cond'],
                                 **{f'energy_J{s}': r['energy'][i] for i, s in enumerate(['_low', '', '_high'])},
                                 **{f'latency_s{s}': r['latency'][i] for i, s in enumerate(['_low', '', '_high'])},
                                 **{f'area_mm2{s}': r['area'][i] for i, s in enumerate(['_low', '', '_high'])}))
    return rows


def read_csv(path):
    from common.paths import find_file
    rows = []
    with open(find_file(path), encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            for k in COLS:
                if k in ('family', 'design', 'layers', 'trial_dir', 'condition'):
                    continue
                r[k] = float(r[k]) if r.get(k) not in (None, '', 'None') else None
            rows.append(r)
    return rows


def pareto(x, y):
    """Lower-left front: points not beaten in both error and cost, sorted by error."""
    o = np.argsort(x)
    fx, fy, best = [], [], np.inf
    for i in o:
        if y[i] < best:
            fx.append(x[i]); fy.append(y[i]); best = y[i]
    return np.array(fx), np.array(fy)


def series(rows, quantity, p):
    """(label, family, tau, rows) per plotted series: one per family, and per tau for the aKAN energy."""
    out = []
    taus = p.get('tau')
    for fam in [f for f in LABELS if any(r['family'] == f for r in rows)]:
        fr = [r for r in rows if r['family'] == fam]
        tau_list = sorted({r['tau_s'] for r in fr if r['tau_s'] is not None}, reverse=True) or [None]
        if quantity == 'area':                                   # the area does not depend on tau
            tau_list = tau_list[:1]
        elif taus not in (None, 'all'):
            tau_list = [t for t in tau_list if t is None or any(math.isclose(t, float(x), rel_tol=1e-6) for x in taus)]
        for tau in tau_list:
            sr = [r for r in fr if tau is None or (r['tau_s'] is not None and math.isclose(r['tau_s'], tau, rel_tol=1e-6))]
            label = LABELS[fam] + ((f", τ = {hc.fmt(tau, 's')}" if tau else ", single conversion")
                                   if tau is not None and quantity != 'area' else '')
            out.append((label, fam, tau, sr))
    return out


def plot(rows, quantity, cfg, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = cfg.get('plot') or {}
    key, unit_label = {'energy': ('energy_J', p.get('energy_label', 'Energy per inference (J)')),
                       'area': ('area_mm2', p.get('area_label', 'Area (mm$^2$)'))}[quantity]
    max_err = cfg.get('max_error')
    show = p.get('show', 'both')                      # trials | median | both
    ms = float(p.get('marker_size', 30))
    fig, ax = plt.subplots(figsize=tuple(p.get('figsize', [3.5, 3.0])))
    akan_taus = sorted({r['tau_s'] for r in rows if r['family'] == 'akan' and r['tau_s'] is not None})
    for label, fam, tau, sr in series(rows, quantity, p):
        sr = [r for r in sr if r['error'] is not None and r[key] is not None
              and (max_err is None or r['error'] <= max_err)]
        if not sr:
            continue
        col, mk = COLORS[fam], MARKERS[fam]
        s = ms * MARKER_SCALE.get(fam, 1.0)
        # open markers for the slower aKAN projection(s)
        filled = not (fam == 'akan' and quantity != 'area' and len(akan_taus) > 1 and tau != min(akan_taus))
        face = col if filled else 'none'
        e = np.array([r['error'] for r in sr]); v = np.array([r[key] for r in sr])
        if show in ('trials', 'both'):
            ax.scatter(e, v, s=s * (0.45 if show == 'both' else 1.0), marker=mk, facecolors=face, edgecolors=col,
                       linewidths=0.8, alpha=0.35 if show == 'both' else 0.9, zorder=2,
                       label=None if show == 'both' else label)
        pe, pv = e, v
        if show in ('median', 'both'):
            designs = sorted({r['design'] for r in sr}, key=lambda d: [r['parameters'] or 0 for r in sr if r['design'] == d][0])
            me = np.array([np.median([r['error'] for r in sr if r['design'] == d]) for d in designs])
            mv = np.array([np.median([r[key] for r in sr if r['design'] == d]) for d in designs])
            if p.get('ranges', False):                      # bounds of the hardware inputs, as vertical bars
                lo = np.array([np.median([r[key + '_low'] for r in sr if r['design'] == d]) for d in designs])
                hi = np.array([np.median([r[key + '_high'] for r in sr if r['design'] == d]) for d in designs])
                ax.errorbar(me, mv, yerr=[mv - lo, hi - mv], fmt='none', ecolor=col, elinewidth=0.7, alpha=0.6,
                            zorder=3)
            ax.scatter(me, mv, s=s, marker=mk, facecolors=face, edgecolors=col, linewidths=1.0, zorder=4,
                       label=label)
            pe, pv = me, mv
        if p.get('front', True) and len(pe) > 1:
            fx, fy = pareto(pe, pv)
            ax.plot(fx, fy, color=col, lw=1.0, ls='-' if filled else '--', zorder=1,
                    drawstyle='steps-post' if p.get('front_style', 'line') == 'staircase' else 'default')
    if p.get('target') is not None:
        ax.axvline(float(p['target']), color='0.5', ls=':', lw=0.8, zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(p.get('error_label', 'Test RMSE')); ax.set_ylabel(unit_label)
    if p.get('xlim'):
        ax.set_xlim(*p['xlim'])
    if p.get(f'{quantity}_ylim'):
        ax.set_ylim(*p[f'{quantity}_ylim'])
    # error axis: ticks at 1-2-5 x 10^k as plain numbers (no crowded minor labels on a short log range)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    lo, hi = ax.get_xlim()
    ticks = p.get('xticks') or [m * 10.0 ** k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
                                for m in ((1, 2, 5) if hi / lo > 10 else (1, 2, 3, 5)) if lo <= m * 10.0 ** k <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(lo, hi)
    ax.legend(frameon=False, fontsize=p.get('legend_fontsize', 7), loc=p.get('legend_loc', 'best'))
    fig.tight_layout()
    for f in p.get('formats', ['png', 'pdf', 'svg']):
        fig.savefig(os.path.join(out, f'hw_sweep_{quantity}.{f}'), dpi=300)
    plt.close(fig)


def run(config_path=CONFIG_PATH):
    from common.reporting import load_yaml, find_config, make_out_dir
    cfg = load_yaml(find_config(config_path, __file__))
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'hw_sweep'))
    if cfg.get('from_csv'):
        rows = read_csv(cfg['from_csv'])
    else:
        rows = estimate_all(cfg)
        with open(os.path.join(out, 'hw_sweep.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    for q in ('energy', 'area'):
        plot(rows, q, cfg, out)
    print(f"{len(rows)} rows; saved {out}/hw_sweep.csv, hw_sweep_energy.*, hw_sweep_area.*")
    return out


if __name__ == '__main__':
    run(CONFIG_PATH)
