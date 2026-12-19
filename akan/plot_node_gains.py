"""
Redraw node_gains.csv of a sparsity run of akan/train_akan.py: G_h of every node against the epoch, one figure per
layer (separate files to place yourself, e.g. in Illustrator) or all layers side by side, with the SAME y-axis range
in every figure so they line up when merged by hand.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Pruned nodes: read from results.json next to the csv (sparsity -> nodes -> removed), or else recognised by their
value 0 after pruning (written as 1e-10). After pruning their line is left out by default (pruned_after: hide), so
the y range is not stretched down to 1e-10; their line until then is dashed.

Saved next to the csv (or in output_dir): node_gains_layer<k>.<png/pdf/svg> per layer (separate: true) or
node_gains_plot.<...> (separate: false).
"""
import os
import sys
import json
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

CONFIG_PATH = 'configs/plot_node_gains_config.yaml'
PHASE_NAMES = {1: 'sparsity', 2: 'fine-tuning'}


def read_csv(path):
    """epoch, phase and {layer: {node: values}} from node_gains.csv."""
    with open(path, encoding='utf-8') as fh:
        head = fh.readline().strip().split(',')
    A = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    layers = {}
    for c, name in enumerate(head):
        m = re.match(r'G_layer(\d+)_node(\d+)', name)
        if m:
            layers.setdefault(int(m.group(1)), {})[int(m.group(2))] = A[:, c]
    return A[:, 0], A[:, 1], layers


def pruned_nodes(csv_path, layers, floor):
    """{layer: set of removed nodes}: from results.json next to the csv, else nodes ending at the floor value."""
    rj = os.path.join(os.path.dirname(os.path.abspath(csv_path)), 'results.json')
    if os.path.isfile(rj):
        try:
            sp = json.load(open(rj, encoding='utf-8')).get('sparsity') or {}
            if sp.get('nodes') is not None:
                return {int(n['layer']): set(int(h) for h in n['removed']) for n in sp['nodes']}
        except (ValueError, KeyError, TypeError):
            pass
    return {k: {h for h, v in nodes.items() if v[-1] <= floor} for k, nodes in layers.items()}


def plot_file(csv_path, out_dir=None, cfg=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from common.tol_colors import HIGH_CONTRAST, MUTED
    cfg = cfg or {}
    st = cfg.get('style') or {}
    fs = float(st.get('font_size', 7))
    plt.rcParams.update({'font.size': fs, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    colors = cfg.get('colors') or ([HIGH_CONTRAST['blue'], HIGH_CONTRAST['red'], HIGH_CONTRAST['yellow']] + MUTED)
    floor = float(cfg.get('pruned_floor', 1e-9))
    ep, phase, layers = read_csv(csv_path)
    removed = pruned_nodes(csv_path, layers, floor)
    ks = [k for k in sorted(layers) if (cfg.get('layers') is None or k in cfg['layers'])]
    hide_after = cfg.get('pruned_after', 'hide') == 'hide'

    # one y range for every figure: from all values that are drawn
    def drawn(k, h):
        v = layers[k][h].astype(float).copy()
        if hide_after:
            v[v <= floor] = np.nan
        return v
    allv = np.concatenate([drawn(k, h) for k in ks for h in layers[k]])
    allv = allv[np.isfinite(allv) & (allv > 0)]
    ylim = cfg.get('ylim') or [10 ** np.floor(np.log10(allv.min())), 10 ** np.ceil(np.log10(allv.max()))]
    xlim = cfg.get('xlim') or [float(ep.min()), float(ep.max())]
    ylabel = cfg.get('ylabel') or r'$G_h$'
    out_dir = out_dir or cfg.get('output_dir') or os.path.dirname(os.path.abspath(csv_path))
    os.makedirs(out_dir, exist_ok=True)
    w, hgt = float(st.get('width_in', 2.2)), float(st.get('height_in', 1.7))
    starts = {p: float(ep[phase == p][0]) for p in (1, 2) if (phase == p).any()}

    def draw(a, k, first):
        for h in sorted(layers[k]):
            pr = h in removed.get(k, ())
            a.plot(ep, drawn(k, h), lw=float(st.get('line_width', 1.0)), color=colors[h % len(colors)],
                   ls=(0, (3, 1.5)) if pr else '-', label=f'node {h}' + (' (pruned)' if pr else ''))
        if cfg.get('phase_lines', True):
            for p, x in starts.items():
                a.axvline(x, color='0.6', lw=0.6, ls=':', zorder=0)
        a.set_yscale('log')
        a.set_ylim(*ylim)
        a.set_xlim(*xlim)
        a.set_xlabel(cfg.get('xlabel', 'Epoch'))
        if first or not cfg.get('ylabel_first_only', False):
            a.set_ylabel(ylabel)
        if cfg.get('titles', True):
            a.set_title('inputs' if k == 0 else f'hidden layer {k}', fontsize=fs)
        if cfg.get('legend', True):
            lg = a.legend(fontsize=fs - 1, loc=cfg.get('legend_loc', 'lower right'), handlelength=1.6,
                          frameon=bool(cfg.get('legend_frame', True)), framealpha=0.9, borderpad=0.3,
                          labelspacing=0.2)
            if lg.get_frame():
                lg.get_frame().set_edgecolor('none')
        a.tick_params(labelsize=fs - 0.5, length=2, pad=1)
        from matplotlib.ticker import MaxNLocator
        a.xaxis.set_major_locator(MaxNLocator(int(cfg.get('x_ticks', 4)), integer=True))

    fmts = cfg.get('formats', ['png', 'pdf', 'svg'])
    m = cfg.get('margins') or {}
    saved = []
    if cfg.get('separate', True):
        for n, k in enumerate(ks):
            fig, a = plt.subplots(figsize=(w, hgt))
            draw(a, k, n == 0)
            # fixed margins (not tight_layout): every file has the axes box at the same place and size
            fig.subplots_adjust(left=m.get('left', 0.22), right=m.get('right', 0.94), bottom=m.get('bottom', 0.22),
                                top=m.get('top', 0.88))
            for ext in fmts:
                f = os.path.join(out_dir, f'node_gains_layer{k}.{ext}')
                fig.savefig(f, dpi=300)
                saved.append(f)
            plt.close(fig)
    else:
        fig, axs = plt.subplots(1, len(ks), figsize=(w * len(ks), hgt), squeeze=False, sharey=True)
        for n, (a, k) in enumerate(zip(axs[0], ks)):
            draw(a, k, n == 0)
        fig.tight_layout()
        for ext in fmts:
            f = os.path.join(out_dir, f"{cfg.get('basename', 'node_gains_plot')}.{ext}")
            fig.savefig(f, dpi=300)
            saved.append(f)
        plt.close(fig)
    print(f"{csv_path}: layers {ks}, pruned {dict((k, sorted(v)) for k, v in removed.items() if v)}, "
          f"y range {ylim[0]:.3g} .. {ylim[1]:.3g}\nSaved: " + ", ".join(os.path.basename(s) for s in saved)
          + f" in {out_dir}")
    return saved


def run(config_path=CONFIG_PATH):
    from common.reporting import load_yaml, find_config
    from common.paths import find_file
    cfg = load_yaml(find_config(config_path, __file__))
    files = cfg['csv'] if isinstance(cfg['csv'], list) else [cfg['csv']]
    for f in files:
        f = find_file(f)
        f = os.path.join(f, 'node_gains.csv') if os.path.isdir(f) else f
        plot_file(f, cfg=cfg)


if __name__ == '__main__':
    run(CONFIG_PATH)
