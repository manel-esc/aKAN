"""
Figure of an inference measurement (measurements/inference_waveforms.py):
  left   the complete raw traces of one configuration: the voltages of all electrodes (top) and the output current
         (bottom) vs time, every sample (no averaging): controls ramp up, the wait (shortened with an axis break), the
         dummy level, the input levels with return to zero, the ramp down. Optionally the read windows shaded.
  right  the transfer curves of all configurations: the averaged reading of every input level vs the input voltage
         (normalised per curve by default), the configuration of the left panel drawn thicker.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH. The measurement
script calls plot_folder() itself at the end.

Colours (Paul Tol, colour-blind safe and print-friendly; common/tol_colors.py): output current blue, input electrode
green, control electrodes shades of YlOrBr (orange to dark brown); right panel: YlOrBr for one varied control
(colour = its voltage), Tol 'muted' for several.

Saved: <prefix>.png / .pdf / .svg, plus <prefix>_waveform.png and <prefix>_transfer.png (the two panels alone).
"""
import os
import sys
import json
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from common.config import save_config
from common.reporting import load_yaml, find_config, make_out_dir
from measurements.plot_transfer_curves import read_points, curves
from common.tol_colors import BRIGHT, QUALITATIVE, SEQUENTIAL, tol_cmap, shades

CONFIG_PATH = 'configs/plot_inference_waveforms_config.yaml'
DEFAULTS = dict(config_index=0, wait_shown_ms=5.0, show_read_windows='inputs', normalize='curve_max',
                electrode_labels=None, width_in=7.2, height_in=2.6, line_width=1.0, marker_size=2.5,
                output_color=BRIGHT['blue'], input_color=BRIGHT['green'], control_scheme='YlOrBr',
                control_shades=[0.45, 1.0], transfer_colormap='YlOrBr', transfer_colormap_range=[0.3, 1.0],
                transfer_qualitative='muted')


def load_folder(folder):
    with open(os.path.join(folder, 'protocol.json'), encoding='utf-8') as fh:
        prot = json.load(fh)
    raws = sorted(glob.glob(os.path.join(folder, 'raw', 'config_*.npz')))
    if not raws:
        raise SystemExit(f"no raw/config_*.npz in {folder}")
    return prot, raws, read_points(os.path.join(folder, 'transfer_curves.npz'))


def _break_marks(a1, a2, size=0.012):
    kw = dict(color='k', clip_on=False, lw=0.8)
    for a, xs in ((a1, (1, 1)), (a2, (0, 0))):
        for y in (0, 1):
            a.plot([xs[0] - size, xs[1] + size], [y - 2 * size, y + 2 * size], transform=a.transAxes, **kw)


def draw_waveform(fig, gs, prot, raw_path, c, single=False):
    d = np.load(raw_path)
    act, out, starts, levels = d['activation'], d['readout'], d['level_starts'], d['levels']
    fa, fr = prot['act_freq'], prot['read_freq']
    ta = np.arange(len(act)) / fa * 1e3
    tr = np.arange(len(out)) / fr * 1e3
    I = out[:, prot['output_col']] if out.ndim > 1 else out
    sc = prot['slope_controls']
    w_start, w_end = sc / fa * 1e3, (sc / fa + prot['wait_ms'] * 1e-3) * 1e3
    keep = float(c['wait_shown_ms'])
    brk = keep > 0 and (w_end - w_start) > 3 * keep
    segs = [(0, w_start + keep), (w_end - keep, ta[-1])] if brk else [(0, ta[-1])]
    widths = [b - a for a, b in segs]
    if brk:                                                       # the first (ramp + start of wait) part stays readable
        widths[0] = max(widths[0], 0.12 * sum(widths))
    sub = gs.subgridspec(2, len(segs), width_ratios=widths, height_ratios=[1.6, 1], wspace=0.04, hspace=0.12)
    labels = c['electrode_labels'] or [f"el{e}" for e in prot['electrodes']]
    # colours by role: input green, output (current) blue, controls shades of one sequential scheme
    s_in = prot['electrodes'].index(prot['input_electrode'])
    ctrl = [e for e in range(act.shape[1]) if e != s_in]
    lo_s, hi_s = c['control_shades']
    sh = shades(len(ctrl), c['control_scheme'], float(lo_s), float(hi_s))
    colors = [None] * act.shape[1]
    colors[s_in] = c['input_color']
    for e, col_e in zip(ctrl, sh):
        colors[e] = col_e
    lw = float(c['line_width'])
    axes = []
    for col, (a, b) in enumerate(segs):
        av = fig.add_subplot(sub[0, col])
        ai = fig.add_subplot(sub[1, col], sharex=av)
        for e in range(act.shape[1]):
            av.plot(ta, act[:, e], color=colors[e], lw=lw, label=labels[e] if col == len(segs) - 1 else None)
        ai.plot(tr, I, color=c['output_color'], lw=0.6)
        if c['show_read_windows'] in ('inputs', 'all'):
            w0, w1 = prot['read_window_ms']
            for k, st in enumerate(starts):
                is_input = k >= 2 and k % 2 == 0                  # levels: dummy, 0 V, x1, 0 V, x2, 0 V, ...
                if c['show_read_windows'] == 'all' or is_input:
                    t0 = st / fa * 1e3
                    ai.axvspan(t0 + w0, t0 + w1, color='0.85', lw=0, zorder=0)
        av.set_xlim(a, b)
        av.tick_params(labelbottom=False)
        if brk and col == 0:
            from matplotlib.ticker import MaxNLocator
            ai.xaxis.set_major_locator(MaxNLocator(2, integer=True))
        if col > 0:
            for x in (av, ai):
                x.spines['left'].set_visible(False)
                x.tick_params(left=False, labelleft=False)
        if col < len(segs) - 1:
            for x in (av, ai):
                x.spines['right'].set_visible(False)
        axes.append((av, ai))
    if brk:
        _break_marks(axes[0][0], axes[1][0])
        _break_marks(axes[0][1], axes[1][1])
    for k in (0, 1):                                              # same y range in all segments
        ys = [ax[k].get_ylim() for ax in axes]
        for ax in axes:
            ax[k].set_ylim(min(y[0] for y in ys), max(y[1] for y in ys))
    axes[0][0].set_ylabel('Voltage (V)')
    axes[0][1].set_ylabel('I$_{out}$ (nA)')
    for ax in axes:
        ax[1].set_xlabel('')
    fig.text(np.mean([gs.get_position(fig).x0, gs.get_position(fig).x1]), gs.get_position(fig).y0 - 0.12,
             'Time (ms)', ha='center', va='top')
    h, l = axes[-1][0].get_legend_handles_labels()
    pos = gs.get_position(fig)
    fig.legend(h, l, fontsize=6, frameon=False, ncol=min(len(l), 7), loc='lower center',
               bbox_to_anchor=((pos.x0 + pos.x1) / 2, pos.y1 + 0.005), handlelength=1.2, columnspacing=1.0)
    return axes


def draw_transfer(fig, gs, prot, P, c, highlight=None):
    import matplotlib
    import matplotlib.pyplot as plt
    ax = fig.add_subplot(gs)
    el = prot['input_electrode']
    cs = curves(P, el)
    fixed = {int(k) for k in (prot.get('fixed_controls') or {})}
    varying = [e for e in cs[0]['controls'] if e not in fixed and
               np.ptp([q['controls'][e] for q in cs]) > 1e-9] if cs else []
    one = len(varying) == 1
    if one:
        cv = np.array([q['controls'][varying[0]] for q in cs])
        norm = matplotlib.colors.Normalize(cv.min(), cv.max())
        cm_name = c['transfer_colormap']
        a, b = c['transfer_colormap_range']
        cmap = tol_cmap(cm_name, float(a), float(b)) if cm_name in SEQUENTIAL else plt.get_cmap(cm_name)
    for k, q in enumerate(cs):
        sc = {'none': 1.0, 'curve_max': 1 / max(np.abs(q['mean']).max(), 1e-12)}[c['normalize']]
        qual = QUALITATIVE.get(c['transfer_qualitative'], QUALITATIVE['muted'])
        col = cmap(norm(cv[k])) if one else qual[k % len(qual)]
        ax.plot(q['x'], q['mean'] * sc, '-o', color=col, ms=float(c['marker_size']),
                lw=2.2 if k == highlight else 1.1, zorder=3 if k == highlight else 2)
    lab = (c['electrode_labels'] or [f"el{e}" for e in prot['electrodes']])[prot['electrodes'].index(el)]
    ax.set_xlabel(f'Voltage at {lab} (V)')
    ax.set_ylabel('Normalized output' if c['normalize'] == 'curve_max' else 'I$_{out}$ (nA)')
    ax.grid(alpha=0.3, lw=0.5)
    if one:
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
        lab_c = (c['electrode_labels'] or [f"el{e}" for e in prot['electrodes']])[prot['electrodes'].index(varying[0])]
        cb.set_label(f'Voltage at {lab_c} (V)')
    return ax


def plot_folder(folder, out_prefix, **opts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = dict(DEFAULTS, **{k: v for k, v in opts.items() if v is not None})
    prot, raws, P = load_folder(folder)
    k = int(c['config_index']) if str(c['config_index']) != 'middle' else len(raws) // 2
    k = min(max(k, 0), len(raws) - 1)
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8})
    W, H = float(c['width_in']), float(c['height_in'])
    # combined figure
    fig = plt.figure(figsize=(W, H))
    gl = fig.add_gridspec(1, 1, left=0.08, right=0.52, bottom=0.2, top=0.88)[0]
    gr = fig.add_gridspec(1, 1, left=0.63, right=0.88, bottom=0.2, top=0.88)[0]
    draw_waveform(fig, gl, prot, raws[k], c)
    draw_transfer(fig, gr, prot, P, c, highlight=k)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(f'{out_prefix}.{ext}', dpi=300)
    plt.close(fig)
    # the two panels alone
    fig = plt.figure(figsize=(0.55 * W, H))
    draw_waveform(fig, fig.add_gridspec(1, 1, left=0.15, right=0.97, bottom=0.2, top=0.88)[0], prot, raws[k], c)
    fig.savefig(f'{out_prefix}_waveform.png', dpi=300)
    fig.savefig(f'{out_prefix}_waveform.pdf', dpi=300)
    plt.close(fig)
    fig = plt.figure(figsize=(0.45 * W, H))
    draw_transfer(fig, fig.add_gridspec(1, 1, left=0.2, right=0.80, bottom=0.2, top=0.95)[0], prot, P, c, highlight=k)
    fig.savefig(f'{out_prefix}_transfer.png', dpi=300)
    fig.savefig(f'{out_prefix}_transfer.pdf', dpi=300)
    plt.close(fig)
    return out_prefix


def main(config_path=CONFIG_PATH):
    cfg = load_yaml(find_config(config_path, __file__))
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'figures', 'inference_waveforms'))
    save_config(cfg, out)
    plot_folder(cfg['folder'], os.path.join(out, 'inference_waveforms'),
                **{k: cfg.get(k) for k in DEFAULTS})
    print(f"Saved {out}/inference_waveforms.png / .pdf / .svg (+ _waveform, _transfer)")
    return out


if __name__ == '__main__':
    main(CONFIG_PATH)
