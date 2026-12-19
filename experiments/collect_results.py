"""
Collect the results of many training runs (size sweeps, trials, single runs; aKAN, MLP, spline KAN) into one table.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Every folder in `paths` is searched recursively for the results.json of single trainings (the summary results.json
of a sweep or trials folder is skipped, its trainings are found below it). Runs with the same network type and size
(layers, edge size / grid / k, and the other architecture settings) are grouped, wherever they are, and summarised
as mean ± std over their seeds.

Saved in results/collected/<date_time>/:
  runs.csv       one row per training: model, size, parameters, seeds, folder, every metric
  summary.csv    one row per network and size: n runs, mean and std of every metric
  summary.md     the main metrics as a table
  collected.png / .pdf   test metric vs trainable parameters, one series per network (aKAN also with device noise)
  scaling.png / .pdf / .svg   scaling figure (section scaling): every size of every network (value = mean / median /
                 best over its runs) and its front, the best level reached up to each size: a Pareto staircase or a
                 soft monotone (isotonic) front, built from the median of the runs by default so a lucky run or size
                 does not set it; drawn as steps, a smooth monotone line or a trend fit (power law / rise + ceiling).
                 Optional iso-performance target (a value, or the best level every network reaches) with the
                 smallest size of every network that reaches it; labels [2, 3, 1]_5 (subscript: grid G of a spline
                 KAN, RNPUs per edge E of an aKAN)
  scaling_points.csv, scaling_fit.json   the plotted points and the fitted trend lines
  config.yaml
"""
import os
import sys
import json
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from common.config import save_config
from common.reporting import load_yaml, find_config, make_out_dir

CONFIG_PATH = 'configs/collect_results_config.yaml'

SIZE_KEYS = ['layers', 'edge_size', 'grid', 'k']                   # what makes a "size"
OTHER_KEYS = ['activation', 'base_fun', 'input_mapping', 'input_groups', 'output_mode', 'lut_entries', 'lut_mode',
              'implementation', 'weight_bits', 'weight_noise', 'adc_bits']   # settings that also separate groups
MAIN = {'regression': ['rmse', 'r2'], 'classification': ['accuracy', 'balanced_accuracy', 'f1', 'mcc', 'roc_auc']}
LABELS = {'akan': 'aKAN', 'akan_hardware': 'aKAN (hardware)', 'mlp': 'MLP', 'mlp_relu': 'MLP (ReLU)',
          'mlp_tanh': 'MLP (tanh)', 'spline_kan': 'Spline KAN', 'mlp_fixed': 'MLP (16-bit, tanh LUT)',
          'mlp_hermes': 'MLP (HERMES-like)'}
from common.tol_colors import HIGH_CONTRAST
# one colour per network: Paul Tol's high-contrast scheme (without white); colors: in the config overrides them
COLORS = {'akan': HIGH_CONTRAST['blue'], 'akan_hardware': HIGH_CONTRAST['blue'], 'mlp': HIGH_CONTRAST['yellow'],
          'mlp_relu': HIGH_CONTRAST['yellow'], 'mlp_tanh': HIGH_CONTRAST['red'], 'spline_kan': HIGH_CONTRAST['black'],
          'mlp_fixed': '#228833', 'mlp_hermes': '#009988'}         # Tol bright green, vibrant teal

# marker area relative to scaling.marker_size, so the shapes look equally large (a diamond fills more of its box than
# a circle, a pentagon less); scaling.marker_scale in the config overrides single networks
MARKER_SCALE = {'akan': 0.65, 'akan_hardware': 1.5}
MARKERS = {'akan': 'D', 'akan_hardware': 'p', 'mlp': 'o', 'mlp_relu': 'o', 'mlp_tanh': 's', 'spline_kan': '^', 'mlp_fixed': 'v', 'mlp_hermes': 'P'}


def network(r):
    """Network type of a run: the model, and for the MLP also its activation (mlp_relu, mlp_tanh)."""
    m, a = r.get('model'), r.get('architecture') or {}
    if m == 'mlp_fixed' and a.get('implementation') == 'hermes':
        return 'mlp_hermes'
    return f"{m}_{a['activation']}" if m == 'mlp' and a.get('activation') else m


def find_runs(paths):
    """results.json files of single trainings below the given folders (or given directly)."""
    files = []
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        if os.path.isfile(p):
            files.append(p)
        else:
            files += glob.glob(os.path.join(p, '**', 'results.json'), recursive=True)
    out = []
    for f in sorted(set(os.path.abspath(f) for f in files)):
        try:
            with open(f, encoding='utf-8') as fh:
                r = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"skipped {f}: {e}")
            continue
        if 'results' in r and 'architecture' in r:              # a single training (not a sweep / trials summary)
            out.append((f, r))
    return out


def flatten(results):
    row = {}
    for split, rr in (results or {}).items():
        for cond, m in (rr or {}).items():
            for k, v in (m or {}).items():
                if not k.endswith('_std') and k != 'confusion' and isinstance(v, (int, float)):
                    row[f'{split}_{cond}_{k}'] = float(v)
    return row


def size_label(model, a):
    s = 'x'.join(str(w) for w in a.get('layers', []))
    if model.startswith('akan') and a.get('edge_size') is not None:
        s += f" E{a['edge_size']}"
        if str(a.get('input_mapping', '')).startswith('edge') and (a.get('input_groups') or 1) > 1:
            s += f" M{a['input_groups']}"                  # mapping groups per edge
    if model == 'mlp_fixed' and a.get('implementation') == 'hermes':
        s += (f" W{a['weight_bits']}b" if a.get('weight_bits') else " analog") + f" σ{a.get('weight_noise'):g}"
    elif model == 'mlp_fixed' and a.get('lut_entries') is not None:
        s += f" LUT{a['lut_entries']}"
    if a.get('grid') is not None:
        s += f" G{a['grid']}" + (f" k{a['k']}" if a.get('k') not in (None, 3) else '')
    return s


def main(config_path=CONFIG_PATH):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg = load_yaml(find_config(config_path, __file__))
    COLORS.update(cfg.get('colors') or {})
    runs = find_runs(cfg['paths'])
    if cfg.get('task'):
        runs = [(f, r) for f, r in runs if (r.get('task') or {}).get('name') == cfg['task']]
    if cfg.get('models'):
        runs = [(f, r) for f, r in runs if r.get('model') in cfg['models'] or network(r) in cfg['models']]
    if not runs:
        raise SystemExit("no training results.json found in the given paths (check paths / task / models)")
    tasks = sorted({r['task']['name'] for _, r in runs})
    types = sorted({r['task']['type'] for _, r in runs})
    if len(tasks) > 1:
        print(f"Warning: runs of several tasks are mixed: {tasks} (set task: in the config to pick one)")
    task_type = types[0]

    rows = []
    for f, r in runs:
        a, ds = dict(r['architecture'] or {}), r.get('dataset') or {}
        # mapping groups: only meaningful for edge_* mappings; older runs without the key had one group per edge
        a['input_groups'] = (a.get('input_groups') or 1) if str(a.get('input_mapping', '')).startswith('edge') else None
        key = (network(r),) + tuple(json.dumps(a.get(k)) for k in SIZE_KEYS + OTHER_KEYS)
        rows.append(dict(file=f, dir=os.path.dirname(f), model=network(r), task=r['task']['name'], key=key,
                         size=size_label(r['model'], a), layers=a.get('layers'), edge_size=a.get('edge_size'),
                         grid=a.get('grid'), k=a.get('k'), n_rnpus=a.get('n_rnpus'), parameters=r.get('parameters'),
                         split=ds.get('split', 'random'), split_seed=ds.get('split_seed'),
                         init_seed=ds.get('init_seed'), training_seed=ds.get('training_seed'),
                         created=r.get('created'), metrics=flatten(r['results'])))
    mkeys = sorted({k for x in rows for k in x['metrics']})
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'collected'))
    save_config(cfg, out)

    info = ['model', 'task', 'size', 'layers', 'edge_size', 'grid', 'k', 'n_rnpus', 'parameters', 'split',
            'split_seed', 'init_seed', 'training_seed', 'created', 'dir']
    q = lambda v: '"%s"' % v if isinstance(v, (list, str)) and (isinstance(v, list) or ',' in v) else ('' if v is None else str(v))
    with open(os.path.join(out, 'runs.csv'), 'w', encoding='utf-8') as fh:
        fh.write(','.join(info + mkeys) + '\n')
        for x in sorted(rows, key=lambda x: (x['model'], x['parameters'] or 0, x['size'], x['split_seed'] or 0)):
            fh.write(','.join([q(x[c]) for c in info] + [f"{x['metrics'][k]:.6g}" if k in x['metrics'] else ''
                                                         for k in mkeys]) + '\n')

    groups = {}
    for x in rows:
        groups.setdefault(x['key'], []).append(x)
    summ = []
    for key, g in groups.items():
        st, vals = {}, {}
        for k in mkeys:
            v = np.array([x['metrics'][k] for x in g if k in x['metrics']], float)
            st[k] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)) if len(v) else None
            vals[k] = v
        seeds = sorted({(x['split_seed'], x['init_seed'], x['training_seed']) for x in g})
        summ.append(dict(model=g[0]['model'], size=g[0]['size'], parameters=g[0]['parameters'],
                         n_rnpus=g[0]['n_rnpus'], n=len(g), n_seeds=len(seeds), stats=st, values=vals,
                         layers=g[0]['layers'], edge_size=g[0]['edge_size'], grid=g[0]['grid']))
    summ.sort(key=lambda s: (s['model'], s['parameters'] or 0, s['size']))
    with open(os.path.join(out, 'summary.csv'), 'w', encoding='utf-8') as fh:
        fh.write('model,size,parameters,n_rnpus,n_runs,' +
                 ','.join(f'{k}_mean,{k}_std' for k in mkeys) + '\n')
        for s in summ:
            fh.write(','.join([s['model'], q(s['size']), q(s['parameters']), q(s['n_rnpus']), str(s['n'])] +
                              [(f"{s['stats'][k][0]:.6g},{s['stats'][k][1]:.6g}" if s['stats'][k] else ',')
                               for k in mkeys]) + '\n')

    split = cfg.get('split', 'test')
    conds = [c for c in ('clean', 'noisy') if any(k.startswith(f'{split}_{c}_') for k in mkeys)]
    others = sorted({k.split('_')[1] for k in mkeys if k.startswith(split + '_')} - {'clean', 'noisy'})
    conds += others                                              # e.g. hardware conditions
    tm = cfg.get('table_metrics') or MAIN[task_type]
    cols = [(m, c) for m in tm for c in conds if any(s['stats'].get(f'{split}_{c}_{m}') for s in summ)]
    L = [f"# Collected results: {', '.join(tasks)}\n",
         f"{len(rows)} trainings in {len(summ)} network/size groups, from: " +
         ', '.join(f'`{p}`' for p in (cfg['paths'] if isinstance(cfg['paths'], list) else [cfg['paths']])) +
         f". Mean ± std over the runs of a group, {split} split.\n",
         "| network | size | parameters | RNPUs | runs | " +
         " | ".join(m.replace('_', ' ') + ('' if c == 'clean' else f' ({c})') for m, c in cols) + " |",
         "|" + "---|" * (5 + len(cols))]
    for s in summ:
        cells = [LABELS.get(s['model'], s['model']), s['size'], str(s['parameters']),
                 '' if s['n_rnpus'] is None else str(s['n_rnpus']), str(s['n'])]
        for m, c in cols:
            v = s['stats'].get(f'{split}_{c}_{m}')
            cells.append('—' if not v else f'{v[0]:.4f} ± {v[1]:.4f}')
        L.append("| " + " | ".join(cells) + " |")
    splits = sorted({x['split'] for x in rows})
    L += ["", f"Split procedure(s): {', '.join(splits)}." + (" Warning: runs with different splits are mixed."
                                                             if len(splits) > 1 else ""),
          "Groups with fewer runs than seeds expected: check runs.csv (one row per training, with its folder)."]
    with open(os.path.join(out, 'summary.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")

    metric = cfg.get('metric') or MAIN[task_type][0]
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8})
    fig, ax = plt.subplots(figsize=(float(cfg.get('width_in', 4.0)), float(cfg.get('height_in', 3.0))))
    for model in sorted({s['model'] for s in summ}):
        S = [s for s in summ if s['model'] == model and s['parameters']]
        mk = MARKERS.get(model, 'o')
        for c, (fill, ls) in zip(conds, [(True, '-'), (False, '--'), (True, ':'), (False, '-.')]):
            pts = [(s['parameters'], s['stats'][f'{split}_{c}_{metric}'], s['size']) for s in S
                   if s['stats'].get(f'{split}_{c}_{metric}')]
            if not pts:
                continue
            pts.sort()
            col = COLORS.get(model, None)
            P = [p[0] for p in pts]
            ax.errorbar(P, [p[1][0] for p in pts], yerr=[p[1][1] for p in pts] if cfg.get('show_std', False) else None,
                        fmt=mk + (ls if cfg.get('connect', False) else ''), color=col, ms=4,
                        mfc=col if fill else 'white', capsize=2, lw=0.9,
                        label=LABELS.get(model, model) + ('' if c == 'clean' else f' ({c})'))
            if cfg.get('annotate', False) and c == conds[0]:
                for p in pts:
                    ax.annotate(p[2], (p[0], p[1][0]), fontsize=5, xytext=(3, 3), textcoords='offset points')
    ax.set_xscale('log')
    if metric == 'rmse':
        ax.set_yscale('log')
    ax.set_xlabel('trainable parameters')
    ax.set_ylabel(f"{split} {metric.replace('_', ' ')}")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'collected.png'), dpi=300)
    fig.savefig(os.path.join(out, 'collected.pdf'))
    plt.close(fig)
    sc = cfg.get('scaling') or {}
    if sc.get('enabled', True):
        scaling_plot(out, summ, sc, split, task_type, plt)
    print(f"{len(rows)} trainings, {len(summ)} groups. Saved {out}/summary.md, runs.csv, summary.csv, collected.png"
          + (", scaling.png" if sc.get('enabled', True) else ""))
    return out


LOWER_IS_BETTER = ('rmse', 'mse', 'mae')
PERCENT_METRICS = ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1')
STYLE = {'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 7, 'axes.linewidth': 0.8}
GRID = '#D9D9D9'
SPINE = '#4D4D4D'


def lighter(color, amount):
    """The colour mixed with white (amount 0 = unchanged, 1 = white): for the trend guide lines."""
    from matplotlib.colors import to_rgb, to_hex
    c = np.array(to_rgb(color))
    return to_hex(c + (1 - c) * float(amount))


def group_value(s, key, how, lower_better):
    v = s['values'].get(key)
    if v is None and key.endswith('_mse'):                       # MSE from the stored RMSE of every run
        r = s['values'].get(key[:-4] + '_rmse')
        v = None if r is None else r ** 2
    if v is None or not len(v):
        return None
    if how == 'best':
        return float(v.min() if lower_better else v.max())
    if how == 'median':
        return float(np.median(v))
    return float(v.mean())


def group_spread(s, key):
    """std and number of runs of a group for a metric key (MSE from the stored RMSE)."""
    v = s['values'].get(key)
    if v is None and key.endswith('_mse'):
        r = s['values'].get(key[:-4] + '_rmse')
        v = None if r is None else r ** 2
    if v is None or not len(v):
        return 0.0, 0
    return (float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')), len(v)


def conservative_values(pts, key, lower, k):
    """The value of every size made pessimistic by k standard errors over its runs: mean - k std/sqrt(n) (scores) or
    mean + k std/sqrt(n) (errors). Sizes with one run get the median std of the network's other sizes, so a single
    lucky run (or a size with a large spread) does not set the front."""
    sp = [group_spread(p[2], key) for p in pts]
    known = [sd for sd, n in sp if n > 1 and np.isfinite(sd)]
    sd0 = float(np.median(known)) if known else 0.0
    out = []
    for (P, v, s), (sd, n) in zip(pts, sp):
        sd = sd if (n > 1 and np.isfinite(sd)) else sd0
        se = sd / np.sqrt(max(n, 1))
        out.append(v + k * se if lower else v - k * se)
    return out


def isotonic(y, w, increasing=True):
    """Weighted isotonic regression (pool adjacent violators): the monotone curve closest to y."""
    y = list(map(float, y)) if increasing else [-float(v) for v in y]
    blocks = []                                                   # [value, weight, count]
    for v, wi in zip(y, w):
        blocks.append([v, float(wi), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out = []
    for v, _, c in blocks:
        out += [v] * c
    return np.array(out) if increasing else -np.array(out)


def pareto_front(pts, lower_better):
    """pts: list of (parameters, value, s). Keeps the points that no smaller network beats (or equals)."""
    out, best = [], None
    for P, v, s in sorted(pts, key=lambda p: (p[0], p[1] if lower_better else -p[1])):
        if best is None or (v < best if lower_better else v > best):
            if out and out[-1][0] == P:                          # same size: keep the better one
                out[-1] = (P, v, s)
            else:
                out.append((P, v, s))
            best = v
    return out


def fit_power(P, y, robust=True):
    """log10 y = a + b log10 P (a straight line on log-log axes); robust (soft L1) least squares."""
    x, ly = np.log10(np.asarray(P, float)), np.log10(np.asarray(y, float))
    b, a = np.polyfit(x, ly, 1)
    if robust and len(x) > 2:
        from scipy.optimize import least_squares
        r = least_squares(lambda q: q[0] + q[1] * x - ly, [a, b], loss='soft_l1', f_scale=0.05)
        a, b = r.x
    return dict(type='power', a=float(a), b=float(b), exponent=float(b),
                f=lambda q: 10 ** (a + b * np.log10(q)))


def fit_hinge(P, y, ceiling=None, robust=True):
    """y = min(c, a + b log10 P): a straight rise (on a log x axis) up to a ceiling c, all three fitted together by
    (robust, soft L1) least squares. ceiling: None = fitted, 'max' = the best point, or a number (e.g. 1.0)."""
    from scipy.optimize import least_squares
    x, y = np.log10(np.asarray(P, float)), np.asarray(y, float)
    if len(x) < 2:
        return None
    fixed = None if ceiling is None else (float(y.max()) if ceiling == 'max' else float(ceiling))
    loss = 'soft_l1' if robust else 'linear'
    best = None
    for k in range(2, len(x) + 1):                                # starting values: rise through the first k points
        if np.ptp(x[:k]) == 0:                                    # all at the same size: no slope to start from
            continue
        b0, a0 = np.polyfit(x[:k], y[:k], 1)
        if not (np.isfinite(b0) and np.isfinite(a0)) or b0 <= 0:
            continue
        b0 = max(float(b0), 1e-6)                                 # inside the bound b >= 1e-9
        c0 = fixed if fixed is not None else float(max(y.max(), a0 + b0 * x[k - 1]))
        if fixed is None:
            r = least_squares(lambda q: np.minimum(q[2], q[0] + q[1] * x) - y, [a0, b0, c0], loss=loss,
                              f_scale=0.02, bounds=([-np.inf, 1e-9, -np.inf], [np.inf, np.inf, np.inf]))
            a, b, c = r.x
        else:
            r = least_squares(lambda q: np.minimum(fixed, q[0] + q[1] * x) - y, [a0, b0], loss=loss, f_scale=0.02,
                              bounds=([-np.inf, 1e-9], [np.inf, np.inf]))
            (a, b), c = r.x, fixed
        if best is None or r.cost < best[0]:
            best = (r.cost, a, b, c)
    if best is None:
        return None
    _, a, b, c = best
    return dict(type='hinge', a=float(a), b=float(b), ceiling=float(c), knee_parameters=float(10 ** ((c - a) / b)),
                f=lambda q: np.minimum(c, a + b * np.log10(q)))


def fit_hinge_knee(P, y, knee, ceiling=None):
    """Hinge with the knee (parameters where the ceiling is reached) set by hand: ceiling = the median of the sizes at
    or beyond the knee (or fixed / 'max'), and the rise fitted to the sizes before it, through (knee, ceiling)."""
    P, y = np.asarray(P, float), np.asarray(y, float)
    xk = np.log10(float(knee))
    right, left = y[P >= knee], P < knee
    if ceiling is None:
        c = float(np.median(right)) if len(right) else float(y.max())
    else:
        c = float(y.max()) if ceiling == 'max' else float(ceiling)
    if left.sum() < 1:
        return None
    dx = np.log10(P[left]) - xk
    b = float(np.sum(dx * (y[left] - c)) / np.sum(dx ** 2))   # least squares slope of y - c = b (x - x_knee)
    if b <= 0:
        return None
    a = c - b * xk
    return dict(type='hinge', a=float(a), b=b, ceiling=c, knee_parameters=float(knee), knee_fixed=True,
                f=lambda q: np.minimum(c, a + b * np.log10(q)))


def quality_residual(fit, P, y, lower):
    """How much better (> 0) or worse (< 0) than the trend a point is: errors in decades, scores in their units."""
    f = fit['f'](np.asarray(P, float))
    return np.log10(f) - np.log10(y) if lower else np.asarray(y) - f


def front_curve(pts, decide, lower, mode):
    """The front of one network: list of (parameters, value) along increasing size, and the points on it. The front
    is built from and drawn at `decide` (the front value of every size: median, mean, conservative, ...), so a lucky
    run only moves it as much as that statistic allows.
    mode pareto: the sizes that set a new best (running best). mode monotone: weighted isotonic regression over every
    size (weights = runs): a soft front in which a single odd size is pooled with its neighbours."""
    order = sorted(range(len(pts)), key=lambda i: pts[i][0])
    if mode == 'monotone':
        P = np.array([pts[i][0] for i in order], float)
        y = np.array([decide[i] for i in order], float)
        w = [max(1, int(pts[i][2].get('n', 1))) for i in order]
        fy = isotonic(np.log10(y) if lower else y, w, increasing=not lower)
        fy = 10 ** fy if lower else fy
        # one value per size (several groups with the same parameter count: the best)
        cur = {}
        for Pi, v in zip(P, fy):
            cur[Pi] = min(cur.get(Pi, v), v) if lower else max(cur.get(Pi, v), v)
        curve = sorted(cur.items())
        return curve, [pts[i] for i in order]
    on, best = [], None
    for i in order:
        d = decide[i]
        if best is None or (d < best if lower else d > best):
            if on and pts[on[-1]][0] == pts[i][0]:
                on[-1] = i
            else:
                on.append(i)
            best = d
    curve, run = [], None
    for i in on:
        v = decide[i]
        run = v if run is None else (min(run, v) if lower else max(run, v))
        curve.append((pts[i][0], run))
    return curve, [pts[i] for i in on]


def curve_at(curve, P, lower):
    """The staircase value of a front at sizes P (the best reached by a size <= P; before the first: the first)."""
    xs = np.array([c[0] for c in curve], float)
    ys = np.array([c[1] for c in curve], float)
    idx = np.searchsorted(xs, np.asarray(P, float), side='right') - 1
    return ys[np.clip(idx, 0, len(ys) - 1)]


def smooth_line(curve, lower, x):
    """A smooth, monotone line through the front (PCHIP in log parameters, and log values for errors)."""
    from scipy.interpolate import PchipInterpolator
    xs = np.log10([c[0] for c in curve])
    ys = np.array([c[1] for c in curve], float)
    if len(xs) < 2:
        return None
    yy = np.log10(ys) if lower else ys
    f = PchipInterpolator(xs, yy, extrapolate=False)
    lx = np.log10(x)
    out = f(np.clip(lx, xs[0], xs[-1]))
    out[lx > xs[-1]] = yy[-1]
    return 10 ** out if lower else out


def point_label(s, subscript):
    lay = s.get('layers') or []
    t = '[' + ', '.join(str(w) for w in lay) + ']'
    sub = None
    if s['model'].startswith('spline'):
        sub = s.get('grid')
        name = 'G'
    elif s['model'].startswith('akan'):
        sub = s.get('edge_size')
        name = 'E'
    if subscript == 'none' or sub is None:
        return t
    return f'${t}_{{{name + "=" if subscript == "named" else ""}{sub}}}$'


def scaling_plot(out, summ, sc, split, task_type, plt):
    """Scaling figure: per network its sizes near the trend (select: trend), the Pareto front only (pareto) or all,
    vs trainable parameters; a trend line (power law for errors, rise + ceiling for accuracies); labels [2, 3, 1]_5."""
    metric = sc.get('metric') or MAIN[task_type][0]
    lower = metric in LOWER_IS_BETTER
    how = sc.get('value', 'mean')
    conds = sc.get('conditions') or ['clean']
    fit_kind = sc.get('fit', 'auto')
    if fit_kind == 'auto':
        fit_kind = 'power' if lower else 'hinge'
    models = sc.get('models') or sorted({s['model'] for s in summ})
    labels_cfg = sc.get('labels', 'none')
    plt.rcParams.update(STYLE)
    fs = float(sc.get('font_size', 7))
    plt.rcParams.update({'font.size': fs})
    fig, ax = plt.subplots(figsize=(float(sc.get('width_in', 2.5)), float(sc.get('height_in', 1.8))))
    pct = sc.get('percent', 'auto')
    pct = (metric in PERCENT_METRICS) if pct == 'auto' else bool(pct)
    scale = 100.0 if pct else 1.0
    ms = float(sc.get('marker_size', 22))                         # scatter size [points^2]
    edge_w = float(sc.get('marker_edge_width', 0.5))
    light = float(sc.get('guide_lighten', 0.35))
    if sc.get('ceiling') is not None and sc.get('ceiling') != 'max' and pct and float(sc['ceiling']) > 1.5:
        sc = dict(sc, ceiling=float(sc['ceiling']) / 100)       # ceiling given in %
    fits, rows, front_curves = {}, [], []
    for model in models:
        S = [s for s in summ if s['model'] == model and s['parameters']]
        col, mk = COLORS.get(model), MARKERS.get(model, 'o')
        msm = ms * float({**MARKER_SCALE, **(sc.get('marker_scale') or {})}.get(model, 1.0))   # per-network size
        hw_run = model == 'akan_hardware'
        # hardware inferences: their own condition (hardware / hardware_recalibrated / hardware_uncorrected)
        model_conds = [sc.get('hardware_condition', 'hardware')] if hw_run else conds
        mc = (sc.get('model_conditions') or {}).get(model)
        if mc and not hw_run:                                    # e.g. spline_kan: fixed16 (fixed-point evaluation)
            model_conds = [mc] if isinstance(mc, str) else list(mc)
        for c, fill in zip(model_conds, (True, False, True, False)):
            key = f'{split}_{c}_{metric}'
            pts = [(s['parameters'], group_value(s, key, how, lower), s) for s in S]
            pts = [p for p in pts if p[1] is not None and (not lower or p[1] > 0)]
            if not pts:
                continue
            pts = sorted(pts, key=lambda p: p[0])
            min_runs = int(sc.get('min_runs', 1))
            pts_f = [p for p in pts if p[2]['n'] >= min_runs] or pts       # sizes allowed to set the front
            fv = sc.get('front_value', 'median')
            if fv == 'conservative':
                decide = conservative_values(pts_f, key, lower, float(sc.get('conservative_k', 1.0)))
            else:
                decide = [group_value(p[2], key, fv, lower) for p in pts_f]
            front_mode = sc.get('front', 'pareto')
            curve, pareto = front_curve(pts_f, decide, lower, front_mode)
            front_curves.append(dict(model=model, cond=c, first=(c == model_conds[0] and not hw_run), curve=curve, col=col, fill=fill,
                                     sizes={P_: s_ for P_, _, s_ in pareto}, pts=pts))
            select = sc.get('select', 'trend' if sc.get('pareto', True) else 'all')
            tol = sc.get('tolerance')
            tol = float(tol) if tol is not None else (0.3 if lower else 0.05)
            if pct and tol > 1:                                   # tolerance given in percentage points
                tol /= 100
            robust = bool(sc.get('robust', True))

            def do_fit(pp):
                if fit_kind == 'none' or len(pp) < 2:
                    return None
                if sc.get('line', 'fit') != 'fit' and select != 'trend':
                    return None                                   # no trend line drawn and none needed to select
                P, y = np.array([p[0] for p in pp], float), np.array([p[1] for p in pp], float)
                try:
                    return _do_fit(P, y)
                except (ValueError, np.linalg.LinAlgError) as e:  # a fit that cannot start: no trend line
                    print(f"  no trend line for {model} ({c}): {e}")
                    return None

            def _do_fit(P, y):
                if fit_kind == 'power':
                    return fit_power(P, y, robust)
                knee = (sc.get('knee') or {}).get(model) if isinstance(sc.get('knee'), dict) else sc.get('knee')
                if knee:
                    return fit_hinge_knee(P, y, float(knee), sc.get('ceiling'))
                return fit_hinge(P, y, sc.get('ceiling'), robust)

            if select == 'pareto':
                if front_mode == 'monotone':                       # every size not clearly below the soft front
                    r = quality_residual(dict(f=lambda q: curve_at(curve, q, lower)), [p[0] for p in pts],
                                         [p[1] for p in pts], lower)
                    shown = [p for p, q in zip(pts, r) if q >= -tol]
                else:
                    shown = pareto
                fit = do_fit(shown)
            elif select == 'trend':
                # the trend of the best sizes (Pareto front), then every size within `tolerance` of it (or better);
                # the sizes far below the trend are left out, and the line is fitted again on the sizes shown
                fit0 = do_fit([(P_, v_, None) for P_, v_ in curve]) or \
                    (dict(f=lambda q: curve_at(curve, q, lower)) if len(curve) else None)
                if fit0 is None:
                    shown, fit = pts, None
                else:
                    r = quality_residual(fit0, [p[0] for p in pts], [p[1] for p in pts], lower)
                    shown = [p for p, q in zip(pts, r) if q >= -tol]
                    fit = do_fit(shown) if sc.get('refit', True) else fit0
            else:
                shown = pts
                fit = do_fit(shown)
            omitted = [p for p in pts if all(p[2] is not f[2] for f in shown)]
            front = shown
            # marker size of this network and condition: marker_scale {model} or {'model:condition'}; open markers
            # (2nd / 4th condition, e.g. noisy) x open_marker_scale, since their coloured rim adds to the size
            mscale = {**MARKER_SCALE, **(sc.get('marker_scale') or {})}
            msc = msm if f'{model}:{c}' not in mscale else ms * float(mscale[f'{model}:{c}'])
            if not fill and f'{model}:{c}' not in mscale:
                msc *= float(sc.get('open_marker_scale', 0.6))
            if hw_run and c != 'hardware':                         # 'aKAN (hardware, recalibrated)'
                name = LABELS.get(model, model).rstrip(')') + f", {c.replace('hardware_', '')})"
            else:
                name = LABELS.get(model, model) + ('' if c == 'clean' or hw_run or mc else f' ({c})')
            if omitted and sc.get('show_omitted', sc.get('show_dominated', False)):
                ax.scatter([p[0] for p in omitted], [p[1] * scale for p in omitted], s=0.6 * msc, marker=mk,
                           color=col if fill else 'white', edgecolor='white' if fill else col, linewidth=edge_w,
                           alpha=0.25, zorder=3)
            ax.scatter([p[0] for p in front], [p[1] * scale for p in front], s=msc, marker=mk,
                       color=col if fill else 'white', edgecolor='white' if fill else col,
                       linewidth=edge_w if fill else 0.9, alpha=0.9, zorder=5 if fill else 4, label=name)
            line = sc.get('line', 'fit')
            if hw_run and not sc.get('hardware_line', False):
                line = 'none'                                       # a few hardware points: no front line
            ls_ = (0, (4, 2)) if fill else (0, (1, 1.5))
            lo_x = min(p[0] for p in front)
            hi_x = max(p[0] for p in front) * 1.3
            if sc.get('fit_extend'):
                lo_x, hi_x = sc['fit_extend']
            xx = np.geomspace(lo_x, hi_x, 400)
            if line == 'fit' and fit is not None and 'a' in fit:
                ax.plot(xx, fit['f'](xx) * scale, color=lighter(col, light), lw=1.1, ls=ls_, zorder=2)
                fits[name] = {k: v for k, v in fit.items() if k != 'f'}
            elif line == 'staircase' and curve:
                xs = [q[0] for q in curve] + [max(hi_x, curve[-1][0])]
                ys = [q[1] for q in curve] + [curve[-1][1]]
                ax.step(xs, np.array(ys) * scale, where='post', color=lighter(col, light), lw=1.1, ls=ls_, zorder=2)
            elif line == 'smooth' and len(curve) > 1:
                xs2 = np.geomspace(curve[0][0], max(hi_x, curve[-1][0]), 400)
                yy = smooth_line(curve, lower, xs2)
                ax.plot(xs2, yy * scale, color=lighter(col, light), lw=1.1, ls=ls_, zorder=2)
            fits.setdefault(name, {})['front'] = [dict(parameters=float(P_), value=float(v_)) for P_, v_ in curve]
            for P_, v, s in front:
                rows.append([model, c, s['size'], point_label(s, 'none'), P_, v])
            # labels
            if labels_cfg in ('pareto', 'all'):
                lab_pts = (pareto if labels_cfg == 'pareto' else front)
            elif isinstance(labels_cfg, dict):
                want = {}                                        # size -> offset (entries: 'size' or {size, offset})
                for e in labels_cfg.get(model, []) or []:
                    if isinstance(e, dict):
                        want[e['size']] = e.get('offset')
                    else:
                        want[e] = None
                lab_pts = [p for p in front if p[2]['size'] in want]     # only sizes that are shown
            else:
                want, lab_pts = {}, []
            if hw_run and sc.get('hardware_link', True):
                # dotted line from the simulation of the same KAN on the same points to its hardware result
                for P_, v, s in front:
                    vs = group_value(s, f'{split}_simulation_{metric}', how, lower)
                    if vs is not None:
                        ax.plot([P_, P_], [vs * scale, v * scale], color=col, lw=0.6, ls=':', zorder=1)
                        ax.scatter([P_], [vs * scale], s=0.35 * ms, marker='_', color=col, linewidth=0.8, zorder=3)
            if c == model_conds[0]:
                for P_, v, s in lab_pts:
                    off = (want.get(s['size']) if isinstance(labels_cfg, dict) else None) or sc.get('label_offset', [3, 3])
                    dx, dy = off
                    ax.annotate(point_label(s, sc.get('label_subscript', 'value')), (P_, v * scale), xytext=(dx, dy),
                                textcoords='offset points', fontsize=float(sc.get('label_fontsize', 6)),
                                color=col)
    # iso-performance target: the level every network is compared at, and the smallest size reaching it
    target_info = None
    tgt = sc.get('target')
    if tgt is not None and front_curves:
        firsts = [fc for fc in front_curves if fc['first'] and fc['curve']]
        slack = float(sc.get('target_slack', 0.0))
        if tgt == 'common':
            # the best level that EVERY network reaches (the worst of the networks' best front values), then
            # target_slack looser: scores minus slack in the plotted units (% points for % metrics);
            # errors times the factor (1 + slack), e.g. 0.1 = 10 % above
            if lower:
                t = max(min(v for _, v in fc['curve']) for fc in firsts) * (1 + slack)
            else:
                t = min(max(v for _, v in fc['curve']) for fc in firsts) - slack / scale
        else:
            t = float(tgt)
            if pct and t > 1.5:
                t /= 100
        reach = {}
        for fc in firsts:
            hit = [(P_, v_) for P_, v_ in fc['curve'] if (v_ <= t * (1 + 1e-9) if lower else v_ >= t - 1e-9)]
            if hit:
                P_, v_ = hit[0]
                s_ = fc['sizes'].get(P_)
                reach[LABELS.get(fc['model'], fc['model'])] = dict(
                    parameters=float(P_), value=float(v_), size=None if s_ is None else s_['size'],
                    layers=None if s_ is None else point_label(s_, 'none'))
                vp = [p[1] for p in fc['pts'] if p[0] == P_]               # the plotted point of that size
                vp = (min(vp) if lower else max(vp)) if vp else v_
                if sc.get('target_markers', True):
                    ax.scatter([P_], [vp * scale], s=2.6 * ms, marker='o', facecolor='none',
                               edgecolor=fc['col'], linewidth=0.9, zorder=6)
                    if sc.get('target_drop', True):
                        ax.plot([P_, P_], [t * scale, vp * scale], color=fc['col'], lw=0.6, ls=':', zorder=1)
            else:
                reach[LABELS.get(fc['model'], fc['model'])] = None
        ax.axhline(t * scale, color=sc.get('target_color', '#808080'), lw=0.7, ls=(0, (5, 2)), zorder=1)
        if sc.get('target_label', True):
            txt = sc.get('target_text') or (f"{t * scale:.3g}{' %' if pct else ''}")
            right = sc.get('target_label_pos', 'left') == 'right'
            ax.annotate(txt, (1.0 if right else 0.0, t * scale), xycoords=('axes fraction', 'data'),
                        xytext=(-2 if right else 2, 2), textcoords='offset points', ha='right' if right else 'left',
                        va='bottom', fontsize=fs - 1,
                        color=sc.get('target_color', '#808080'))
        target_info = dict(target=float(t), mode=str(tgt), slack=slack, reached_at=reach)
        print(f"Scaling target {metric} = {t * scale:.4g}{' %' if pct else ''}: " + ", ".join(
            f"{k} " + ('not reached' if v is None else "%s (%.0f parameters)" % (v['size'], v['parameters']))
            for k, v in reach.items()))
    from matplotlib.ticker import LogLocator, PercentFormatter, NullFormatter
    if sc.get('xlog', True):
        ax.set_xscale('log')
        ax.xaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())             # labels only at the decades
    ylog = sc.get('ylog')
    if ylog is None:
        ylog = lower
    if ylog:
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    if sc.get('xlim'):
        ax.set_xlim(*sc['xlim'])
    if sc.get('ylim'):
        ax.set_ylim(*sc['ylim'])                                  # in the plotted units (% for accuracies)
    elif pct:
        lo_y = ax.get_ylim()[0]
        ax.set_ylim(lo_y, 101)
    if pct and sc.get('percent_ticks', False):                    # 60 %, 70 %, ... instead of 60, 70 with '(%)'
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    metric_name = {'rmse': 'RMSE', 'mse': 'MSE', 'mae': 'MAE', 'r2': 'R$^2$', 'mcc': 'MCC', 'roc_auc': 'ROC-AUC',
                   'f1': 'F1 score'}.get(metric, metric.replace('_', ' ').capitalize())
    ax.set_xlabel(sc.get('xlabel') or 'Number of parameters', labelpad=0.0)
    ax.set_ylabel(sc.get('ylabel') or (f'{metric_name} (%)' if pct and not sc.get('percent_ticks', False)
                                       else metric_name), labelpad=0.0)
    # grid and frame as in the paper figures: light grey grid, grey spines, ticks outside
    ax.grid(True, which='major', color=GRID, linewidth=0.5, zorder=0)
    minor = sc.get('minor_grid', 'auto')
    if minor == 'auto':
        minor = 'both' if ylog else 'x'
    if minor in ('both', 'x', 'y'):
        ax.grid(True, which='minor', axis=minor, color=GRID, linewidth=0.25, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
        sp.set_color(SPINE)
    ax.tick_params(axis='both', which='major', labelsize=fs, pad=0.5, length=2, direction='out')
    ax.tick_params(axis='both', which='minor', length=1, direction='out')
    if sc.get('legend', True):
        loc = sc.get('legend_loc', 'best')
        if loc == 'above':
            h, l = ax.get_legend_handles_labels()
            fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, float(sc.get('margins', {}).get('top', 0.95))
                                                                  if isinstance(sc.get('margins'), dict) else 0.95),
                       ncol=int(sc.get('legend_ncol', 2)), frameon=False, fontsize=fs - 0.5, handletextpad=0.2,
                       columnspacing=0.8)
        else:
            ax.legend(fontsize=fs - 0.5, frameon=False, loc=loc, handletextpad=0.2, borderaxespad=0.3)
    m = dict(left=0.24, right=0.98, bottom=0.24, top=0.95)
    m.update(sc.get('margins') or {})
    fig.subplots_adjust(**m)
    if sc.get('auto_margins', True):
        # keep the figure size, but move the margins in where tick labels (e.g. 10^3 at the right edge) or axis
        # labels would be cut off
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        W, H = fig.bbox.width, fig.bbox.height
        bb = ax.get_tightbbox(r)
        pad = 2.0 * fig.dpi / 72                                  # 2 points
        m['left'] += max(0.0, pad - bb.x0) / W
        m['right'] -= max(0.0, bb.x1 - (W - pad)) / W
        m['bottom'] += max(0.0, pad - bb.y0) / H
        m['top'] -= max(0.0, bb.y1 - (H - pad)) / H if sc.get('legend_loc') != 'above' else 0.0
        fig.subplots_adjust(**m)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(out, f'scaling.{ext}'), dpi=300)
    plt.close(fig)
    with open(os.path.join(out, 'scaling_points.csv'), 'w', encoding='utf-8') as fh:
        fh.write(f'network,condition,size,layers,parameters,{metric}_{how}\n')
        for r in rows:
            fh.write(f'{r[0]},{r[1]},"{r[2]}","{r[3]}",{r[4]},{r[5]:.6g}\n')
    with open(os.path.join(out, 'scaling_fit.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(metric=metric, value=how, select=sc.get('select', 'trend'), tolerance=sc.get('tolerance'),
                       front=sc.get('front', 'pareto'), front_value=sc.get('front_value', 'median'),
                       conservative_k=sc.get('conservative_k', 1.0), line=sc.get('line', 'fit'),
                       target=target_info, fit=fit_kind,
                       model_note=('log10 y = a + b log10 P' if fit_kind == 'power'
                                   else 'y = min(ceiling, a + b log10 P)'), fits=fits), fh, indent=1)


if __name__ == '__main__':
    main(CONFIG_PATH)
