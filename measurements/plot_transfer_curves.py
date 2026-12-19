"""
Figure: measured transfer curves of the RNPU (current vs input voltage for several control configurations), one panel
per input electrode. From real measurements: transfer_curves.npz (measurements/transfer_curves.py) or any surrogate
data collection file (surrogate_data.npz; every configuration is a curve over its swept electrode).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Every curve is the measured average current at each input value (repeated values averaged; ± std as a band when
show_spread is on). With one control electrode the curves are coloured by the control voltage (colour bar). With more
controls (grid or random), color_by sets the gradient (colour bar): level (the curve's mean current over the sweep, so
the colours follow how the curves stack), mean (the mean control voltage), control (one control electrode,
color_electrode), pc1 (the main direction in which the control voltages of the plotted curves differ) or index (one
categorical colour per curve, as before). colormap: a Paul Tol colour map (rainbow_PuRd, iridescent, YlOrBr, sunset,
nightfall, incandescent; light ends trimmed so lines stay visible on white) or any matplotlib name.

Saved in results/figures/transfer_curves/<date_time>/: transfer_curves.png / .pdf, transfer_curves.csv (the plotted
curves), config.yaml.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from common.config import save_config
from common.reporting import load_yaml, find_config, make_out_dir

CONFIG_PATH = 'configs/plot_transfer_curves_config.yaml'


def read_points(path):
    """Measured points of a collection / transfer-curve file: dict of arrays (both file formats)."""
    d = np.load(path, allow_pickle=False)
    keep = ~d['points_is_ref'].astype(bool)
    if 'points_V' in d.files:                                       # electrode-agnostic format
        electrodes = [int(e) for e in d['electrodes']]
        V, swept = d['points_V'][keep], d['points_swept'][keep].astype(int)
    else:                                                           # older format: controls + one input electrode
        ctrl, inp = [int(e) for e in d['control_electrodes']], int(d['input_electrode'])
        electrodes = sorted(ctrl + [inp])
        V = np.zeros((int(keep.sum()), len(electrodes)))
        for k, e in enumerate(ctrl):
            V[:, electrodes.index(e)] = d['points_controls'][keep][:, k]
        V[:, electrodes.index(inp)] = d['points_x'][keep]
        swept = np.full(len(V), inp)
    return dict(electrodes=electrodes, V=V, swept=swept, cid=d['points_config_id'][keep], t=d['points_t_s'][keep],
                I=d['points_I_x'][keep].astype(float), value=d['points_value'][keep].astype(float))


def curves(pts, el, quantity='I_x'):
    """All curves swept on electrode el: list of dict(controls, x, mean, std, n)."""
    electrodes = pts['electrodes']
    col = electrodes.index(el)
    others = [c for c in range(len(electrodes)) if c != col]
    y_all = pts['I'] if quantity == 'I_x' else pts['value']
    out = []
    sel = pts['swept'] == el
    for key in sorted(set(zip(pts['cid'][sel], pts['t'][sel]))):
        k = sel & (pts['cid'] == key[0]) & (pts['t'] == key[1])
        x, y = pts['V'][k, col], y_all[k]
        xu, inv = np.unique(np.round(x, 6), return_inverse=True)
        mean = np.array([y[inv == i].mean() for i in range(len(xu))])
        std = np.array([y[inv == i].std(ddof=1) if (inv == i).sum() > 1 else np.nan for i in range(len(xu))])
        n = np.bincount(inv)
        out.append(dict(controls={electrodes[c]: float(pts['V'][k, c][0]) for c in others}, x=xu, mean=mean,
                        std=std, n=n))
    return out


# Paul Tol's colour maps (https://personal.sron.nl/~pault/), as colour lists for LinearSegmentedColormap
TOL_CMAPS = {
    'rainbow_PuRd': ['#6F4C9B', '#6059A9', '#5568B8', '#4E79C5', '#4D8AC6', '#4E96BC', '#549EB3', '#59A5A9',
                     '#60AB9E', '#69B190', '#77B77D', '#8CBC68', '#A6BE54', '#BEBC48', '#D1B541', '#DDAA3C',
                     '#E49C39', '#E78C35', '#E67932', '#E4632D', '#DF4828', '#DA2222'],
    'iridescent': ['#FEFBE9', '#FCF7D5', '#F5F3C1', '#EAF0B5', '#DDECBF', '#D0E7CA', '#C2E3D2', '#B5DDD8',
                   '#A8D8DC', '#9BD2E1', '#8DCBE4', '#81C4E7', '#7BBCE7', '#7EB2E4', '#88A5DD', '#9398D2',
                   '#9B8AC4', '#9D7DB2', '#9A709E', '#906388', '#805770', '#684957', '#46353A'],
    'YlOrBr': ['#FFFFE5', '#FFF7BC', '#FEE391', '#FEC44F', '#FB9A29', '#EC7014', '#CC4C02', '#993404', '#662506'],
    'sunset': ['#364B9A', '#4A7BB7', '#6EA6CD', '#98CAE1', '#C2E4EF', '#EAECCC', '#FEDA8B', '#FDB366', '#F67E4B',
               '#DD3D2D', '#A50026'],
    'nightfall': ['#125A56', '#00767B', '#238F9D', '#42A7C6', '#60BCE9', '#9DCCEF', '#C6DBED', '#DEE6E7',
                  '#ECEADA', '#F0E6B2', '#F9D576', '#FFB954', '#FD9A44', '#F57634', '#E94C1F', '#D11807',
                  '#A01813'],
    'incandescent': ['#CEFFFF', '#C6F7D6', '#A2F49B', '#BBE453', '#D5CE04', '#E7B503', '#F19903', '#F6790B',
                     '#F94902', '#E40515', '#A80003'],
}
TOL_TRIM = {'iridescent': (0.25, 1.0), 'YlOrBr': (0.3, 1.0), 'incandescent': (0.2, 1.0)}   # skip the near-white end


def get_cmap(name):
    import matplotlib
    import matplotlib.pyplot as plt
    if name in TOL_CMAPS:
        cm = matplotlib.colors.LinearSegmentedColormap.from_list(name, TOL_CMAPS[name])
        lo, hi = TOL_TRIM.get(name, (0.0, 1.0))
        if (lo, hi) != (0.0, 1.0):
            cm = matplotlib.colors.LinearSegmentedColormap.from_list(name, cm(np.linspace(lo, hi, 256)))
        return cm
    return plt.get_cmap(name)


def colour_values(cs, color_by, color_electrode=None):
    """The value that sets the colour of every curve (multi-control case) and the colour-bar label."""
    els = sorted(cs[0]['controls'])
    C = np.array([[c['controls'][e] for e in els] for c in cs], float)
    vary = np.ptp(C, axis=0) > 1e-9                               # e.g. the other input electrode is held fixed
    if vary.any():
        els, C = [e for e, v in zip(els, vary) if v], C[:, vary]
    if color_by == 'level':
        return np.array([float(np.mean(c['mean'])) for c in cs]), 'Mean current (nA)'
    if color_by == 'mean':
        return C.mean(1), 'Mean control voltage (V)'
    if color_by == 'control':
        e = int(color_electrode) if color_electrode is not None else els[0]
        if e not in els:
            raise SystemExit(f"color_electrode {e} is not a varied control electrode here (controls: {els})")
        return C[:, els.index(e)], f'Voltage at el{e} (V)'
    if color_by == 'pc1':
        Z = C - C.mean(0)
        _, sv, Vt = np.linalg.svd(Z, full_matrices=False)
        w = Vt[0] * np.sign(Vt[0].sum() or 1.0)                     # oriented so that it grows with the voltages
        if len(sv) > 1 and sv[0] < 1.05 * sv[1]:
            print("  color_by pc1: the control voltages have no dominant direction (e.g. a full grid); "
                  "consider level, mean or control")
        print("  color_by pc1 = " + ' + '.join(f'{wi:.2f}·el{e}' for wi, e in zip(w, els)))
        return Z @ w, 'Control direction PC1 (V)'
    raise SystemExit("color_by must be level | mean | control | pc1 | index")


def select(cs, n, how, seed):
    if not n or n >= len(cs):
        return cs
    if how == 'spread' and len(cs[0]['controls']) == 1:             # evenly over the control voltage
        cs = sorted(cs, key=lambda c: list(c['controls'].values())[0])
        return [cs[int(round(i))] for i in np.linspace(0, len(cs) - 1, n)]
    idx = np.random.default_rng(seed).choice(len(cs), n, replace=False)
    return [cs[i] for i in sorted(idx)]


def plot_file(paths, out_prefix, n_curves=None, input_electrodes=None, selection='spread', normalize='none',
              quantity='I_x', show_spread=True, seed=0, legend=None, width_in=2.6, height_in=2.2,
              color_by='level', color_electrode=None, colormap='rainbow_PuRd', colorbar=True, line_width=1.2,
              color_spacing='rank'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = paths if isinstance(paths, (list, tuple)) else [paths]
    pts = [read_points(p) for p in paths]
    P = pts[0]
    for q in pts[1:]:                                               # several files of one device: concatenate
        off = int(max(P['cid'].max(), 0)) + 1
        P = dict(P, V=np.r_[P['V'], q['V']], swept=np.r_[P['swept'], q['swept']], cid=np.r_[P['cid'], q['cid'] + off],
                 t=np.r_[P['t'], q['t']], I=np.r_[P['I'], q['I']], value=np.r_[P['value'], q['value']])
    els = sorted(set(P['swept'].tolist())) if input_electrodes is None else [int(e) for e in input_electrodes]
    els = [e for e in els if e >= 0]
    if not els:
        raise SystemExit("no swept curves in the file(s) (joint-sampling data has no sweeps)")
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8})
    cbar = len(P['electrodes']) == 2 or (color_by != 'index' and colorbar)   # a colour bar next to every panel
    fig, axs = plt.subplots(1, len(els), figsize=((width_in + (0.6 if cbar else 0)) * len(els), height_in),
                            squeeze=False)
    rows = []
    for a, el in zip(axs[0], els):
        cs = select(curves(P, el, quantity), n_curves, selection, seed)
        if not cs:
            a.set_title(f'no curves for el{el}')
            continue
        one = len(cs[0]['controls']) == 1
        gmax = max(np.abs(c['mean']).max() for c in cs)
        graded = one or color_by != 'index'
        if graded:
            if one:
                cv, cb_label = np.array([list(c['controls'].values())[0] for c in cs]), \
                    f'Voltage at el{list(cs[0]["controls"])[0]} (V)'
            else:
                cv, cb_label = colour_values(cs, color_by, color_electrode)
            norm = matplotlib.colors.Normalize(cv.min(), cv.max() if cv.max() > cv.min() else cv.min() + 1e-9)
            cmap = get_cmap(colormap)
            order = np.argsort(cv, kind='stable')                   # draw along the gradient
            cs, cv = [cs[i] for i in order], cv[order]
            rank = color_spacing == 'rank' and not one             # equal colour steps in the order of cv
            if rank:
                pos = np.linspace(0, 1, len(cs)) if len(cs) > 1 else np.array([0.5])
        for i, c in enumerate(cs):
            sc = {'none': 1.0, 'curve_max': 1 / max(np.abs(c['mean']).max(), 1e-12), 'global_max': 1 / gmax}[normalize]
            col = (cmap(pos[i]) if rank else cmap(norm(cv[i]))) if graded else plt.get_cmap('tab10' if len(cs) <= 10 else 'tab20')(i % 20)
            lab = ', '.join(f'el{e} {v:.2f} V' for e, v in c['controls'].items())
            a.plot(c['x'], c['mean'] * sc, '-', color=col, lw=line_width, label=lab)
            if show_spread and np.isfinite(c['std']).any():
                a.fill_between(c['x'], (c['mean'] - c['std']) * sc, (c['mean'] + c['std']) * sc, color=col,
                               alpha=0.25, lw=0)
            for x, m, s, n in zip(c['x'], c['mean'], c['std'], c['n']):
                rows.append([el, i, ';'.join(f'el{e}={v:.4f}' for e, v in sorted(c['controls'].items())),
                             x, m, s, n, m * sc])
        a.set_xlabel(f'Voltage at el{el} (V)')
        a.set_ylabel({'none': 'Current (nA)' if quantity == 'I_x' else 'I(V) - I(0 V) (nA)'}.get(normalize,
                                                                                                 'Normalized output'))
        if graded and (one or colorbar):
            if rank:                                                # colours by order: the bar shows the order
                cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=cmap),
                                  ax=a, pad=0.02, ticks=[0, 1])
                lo_t, hi_t = (f'{cv[0]:.3g}', f'{cv[-1]:.3g}')
                cb.ax.set_yticklabels([lo_t, hi_t])
                cb.set_label(cb_label + ', ranked', fontsize=7 if len(cb_label) < 30 else 6, labelpad=-4)
            else:
                cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=a, pad=0.02)
                cb.set_label(cb_label, fontsize=7 if len(cb_label) < 40 else 5)
        elif not graded and (legend or (legend is None and len(cs) <= 6)):
            a.legend(fontsize=5, frameon=False)
    fig.tight_layout()
    fig.savefig(out_prefix + '.png', dpi=300)
    fig.savefig(out_prefix + '.pdf')
    plt.close(fig)
    with open(out_prefix + '.csv', 'w', encoding='utf-8') as fh:
        fh.write('input_electrode,curve,controls_V,V_input,I_mean_nA,I_std_nA,n,plotted\n')
        for r in rows:
            fh.write(','.join(f'{v:.6g}' if isinstance(v, float) else str(v) for v in r) + '\n')
    return out_prefix


def main(config_path=CONFIG_PATH):
    cfg = load_yaml(find_config(config_path, __file__))
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'figures', 'transfer_curves'))
    save_config(cfg, out)
    plot_file(cfg['files'], os.path.join(out, 'transfer_curves'), n_curves=cfg.get('n_curves'),
              input_electrodes=cfg.get('input_electrodes'), selection=cfg.get('selection', 'spread'),
              normalize=cfg.get('normalize', 'none'), quantity=cfg.get('quantity', 'I_x'),
              show_spread=bool(cfg.get('show_spread', True)), seed=int(cfg.get('seed', 0)), legend=cfg.get('legend'),
              width_in=float(cfg.get('panel_width_in', 2.6)), height_in=float(cfg.get('panel_height_in', 2.2)),
              color_by=cfg.get('color_by', 'level'), color_electrode=cfg.get('color_electrode'),
              colormap=cfg.get('colormap', 'rainbow_PuRd'), colorbar=bool(cfg.get('colorbar', True)),
              line_width=float(cfg.get('line_width', 1.2)), color_spacing=cfg.get('color_spacing', 'rank'))
    print(f"Saved {out}/transfer_curves.png / .pdf / .csv")
    return out


if __name__ == '__main__':
    main(CONFIG_PATH)
