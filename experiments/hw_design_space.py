"""
Design space of the projected aKAN (Fig. 4c): energy per inference versus the operating voltage range of the RNPUs and
their settling time, compared with the digital spline KAN.

The chosen aKAN design and the spline KAN are those of the hw_compare config (families.akan.run and
families.spline_kan.run), with all hardware parameters from there. For every point (electrode half range V_r, RNPU
settling time t_RNPU) the aKAN configuration is scaled from the reference range (the current devices, +-2 V):

  RNPU power          P = P_ref (V_r / V_ref)^n                  (n = power_exponent, 2 = resistive device)
  electrode currents  I = I_ref (V_r / V_ref)^(n-1)              (I = P / V): hold bias of the mapping stages and
                                                                  control buffers, full scale of the summing TIAs
  supply              V_DD = 2 V_r + headroom                    (input mapping stages, input buffers, control buffers)
  first-layer gain    G = 2 V_r / DAC range                      (hidden layers: V_r / TIA swing, automatic)
  control buffers     P_hold = I_hold V_DD                       (scaled from ctrl_hold_uW)
  settling            rnpu_settle_ns = t_RNPU                    (the summing TIAs settle with the RNPUs if
                                                                  tia_settle: with_rnpu in the hw_compare config)
Everything else (DACs, ADC, TIA supply and swing, amplifier settling of the mapping stages, areas) is unchanged. The
scaling assumes that a device with a smaller range offers the same nonlinear functions (a requirement on future
devices, not a property of the current ones).

Run this file (e.g. the Run button in VS Code); settings in the YAML file at CONFIG_PATH.
Saved in output_dir:
  hw_design_space.csv                  every grid point: V_r, t_RNPU, aKAN energy and latency, spline KAN energy, ratio
  hw_design_space_map.{png,pdf,svg}    ratio E_aKAN / E_spline over (t_RNPU, V_r), crossover line, design points
  hw_design_space_lines.{png,pdf,svg}  energy vs V_r for a few settling times, with the spline KAN as a line
  hw_design_space.md                   assumptions, crossover conditions, breakdown at the marked design points
Replot without recomputing: set from_csv to a saved hw_design_space.csv.
"""
import os
import sys
import csv
import copy
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from experiments import hw_compare as hc

CONFIG_PATH = 'configs/hw_design_space_config.yaml'

COLS = ['half_range_V', 't_rnpu_ns', 'akan_energy_J', 'akan_latency_s', 'spline_energy_J', 'ratio',
        'devices_J', 'summing_amplifiers_J', 'input_mapping_J', 'node_inverters_J', 'control_hold_J',
        'control_refresh_J', 'input_DACs_J', 'output_ADC_J']


def nom(v):
    """Nominal value of a config entry (single value or [low, high])."""
    return float(hc.rng(v)[1])


def grid(g):
    """Values of a sweep axis: {min, max, n, log} or an explicit list."""
    if isinstance(g, (list, tuple)):
        return [float(x) for x in g]
    lo, hi, n = float(g['min']), float(g['max']), int(g['n'])
    return list(np.geomspace(lo, hi, n) if g.get('log', False) else np.linspace(lo, hi, n))


def scaled_akan(c, Vr, t_ns, cfg):
    """aKAN config of hw_compare for electrode half range Vr [V] and RNPU settling t_ns [ns] (see module doc)."""
    sc = cfg.get('scaling') or {}
    Vref = float(cfg.get('reference_half_range_V', 2.0))
    s = Vr / Vref
    n = float(sc.get('power_exponent', 2.0))
    ci = float(sc['current_exponent']) if sc.get('current_exponent') is not None else n - 1.0
    c = copy.deepcopy(c)
    if c.get('power_nW') is None:
        raise ValueError("hw_design_space needs a fixed RNPU power: set families.akan.power_nW in the hw_compare "
                         "config (the power at the reference range)")
    c['power_nW'] = nom(c['power_nW']) * s ** n
    c['rnpu_settle_ns'] = float(t_ns)
    c['tau_s'] = [float(c['tau_s'][0])]
    if cfg.get('tia_settle'):                     # override of the hw_compare setting (separate | with_rnpu)
        c['tia_settle'] = cfg['tia_settle']
    am = c['amplifier_model']
    vdd_ref = nom(am['vdd_V'])
    vdd = 2 * Vr + float(sc.get('headroom_V', 0.5)) if sc.get('scale_supply', True) else vdd_ref
    am['vdd_V'] = vdd
    am['electrode_half_range_V'] = Vr
    am.setdefault('gains', {})
    if sc.get('scale_first_gain', True):
        am['gains']['map_first'] = 2 * Vr / float(sc.get('dac_range_V', 0.6))
    f_I = s ** ci if sc.get('scale_currents', True) else 1.0
    am['hold_nA'] = nom(am.get('hold_nA', 100)) * f_I
    if am.get('tia'):
        am['tia']['full_scale_nA'] = nom(am['tia']['full_scale_nA']) * f_I
    p = c['peripherals']
    p['ctrl_hold_uW'] = nom(p['ctrl_hold_uW']) * f_I * vdd / vdd_ref
    return c


def compute(cfg):
    from common.reporting import load_yaml, find_config
    hcfg = load_yaml(find_config(cfg['hw_config'], hc.__file__))
    fam = hcfg['families']
    if not fam.get('akan', {}).get('run') or not fam.get('spline_kan', {}).get('run'):
        raise ValueError("the hw_compare config needs families.akan.run and families.spline_kan.run")
    cal = hc.digital_calibration(hcfg['digital']['calibration'])
    sk_info, sk = hc.spline_kan_estimate(fam['spline_kan'], cal, hcfg['digital'])
    E_sp = sk['energy'][1]
    rows = []
    Vs, Ts = grid(cfg['half_range_V']), grid(cfg['t_rnpu_ns'])
    for k, Vr in enumerate(Vs):
        print(f"range ±{Vr:.3g} V ({k + 1}/{len(Vs)})", flush=True)
        for t in Ts:
            info, res = hc.akan_estimate(scaled_akan(fam['akan'], Vr, t, cfg))
            r = res[0]
            row = dict(half_range_V=Vr, t_rnpu_ns=t, akan_energy_J=r['energy'][1], akan_latency_s=r['latency'][1],
                       spline_energy_J=E_sp, ratio=r['energy'][1] / E_sp)
            row.update({f'{k}_J': v[1] for k, v in r['parts'].items()})
            rows.append(row)
    meta = dict(akan_layers=info['layers'], akan_rnpus=info['rnpus'], akan_run=info['run'],
                spline=f"{sk_info['layers']} G{sk_info['grid']}", spline_run=sk_info['run'], E_spline=E_sp,
                spline_latency=sk['latency'][1], tia_settle=cfg.get('tia_settle') or fam['akan'].get('tia_settle', 'separate'),
                amp_settle_ns=nom(fam['akan']['peripherals']['settle_ns']), tau=float(fam['akan']['tau_s'][0]),
                P_ref=nom(fam['akan']['power_nW']))
    return rows, meta


def read_csv(path):
    with open(path, encoding='utf-8') as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def to_grid(rows, key):
    V = sorted({r['half_range_V'] for r in rows})
    T = sorted({r['t_rnpu_ns'] for r in rows})
    Z = np.full((len(V), len(T)), np.nan)
    for r in rows:
        Z[V.index(r['half_range_V']), T.index(r['t_rnpu_ns'])] = r[key]
    return np.array(V), np.array(T), Z


def crossover(V, T, Z):
    """For every settling time: the largest V_r with ratio <= 1 (linear interpolation of log ratio in V_r)."""
    out = []
    for j, t in enumerate(T):
        z = np.log(Z[:, j])
        v = None
        for i in range(len(V) - 1):
            if (z[i] <= 0) != (z[i + 1] <= 0):
                v = V[i] + (V[i + 1] - V[i]) * (0 - z[i]) / (z[i + 1] - z[i])
        out.append((t, v))
    return out


def fmt_t(t_ns):
    return f"{t_ns / 1000:g} µs" if t_ns >= 1000 else f"{t_ns:g} ns"


def plot_map(rows, cfg, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    p = cfg.get('plot') or {}
    V, T, Z = to_grid(rows, 'ratio')
    lim = float(p.get('ratio_limit', 10))
    # diverging: blue = aKAN lower energy, grey midpoint at 1, orange = spline KAN lower energy
    cmap = LinearSegmentedColormap.from_list('div', p.get('colors', ['#2166ac', '#eeeeee', '#c4572a']))
    fig, ax = plt.subplots(figsize=tuple(p.get('figsize', [3.5, 3.0])))
    m = ax.pcolormesh(T, V, np.clip(Z, 1 / lim, lim), cmap=cmap, norm=LogNorm(1 / lim, lim), shading='gouraud',
                      rasterized=True)
    levels = [float(x) for x in p.get('contours', [0.25, 0.5, 2, 4])]
    if levels:
        cs = ax.contour(T, V, Z, levels=sorted(levels), colors='0.35', linewidths=0.6, linestyles=':')
        ax.clabel(cs, fmt=lambda x: f'{x:g}×', fontsize=p.get('label_fontsize', 6))
    ax.contour(T, V, Z, levels=[1.0], colors='k', linewidths=1.3)          # equal energy: unbroken, no label
    for pt in p.get('points', []):
        ax.plot(float(pt['t_ns']), float(pt['V']), marker=pt.get('marker', '*'), ms=float(pt.get('size', 9)),
                mfc=pt.get('color', 'white'), mec='k', mew=0.8, ls='none', zorder=5, clip_on=False)
        if pt.get('label'):
            ax.annotate(pt['label'], (float(pt['t_ns']), float(pt['V'])), xytext=tuple(pt.get('offset', [5, 4])),
                        textcoords='offset points', fontsize=p.get('label_fontsize', 6))
    ax.set_xscale('log')
    ax.set_xlim(T.min(), T.max()); ax.set_ylim(V.min(), V.max())
    ax.set_xlabel(p.get('xlabel', 'RNPU settling time per layer'))
    ax.set_ylabel(p.get('ylabel', 'Electrode voltage range, ±V (V)'))
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_t(v)))
    cb = fig.colorbar(m, ax=ax, pad=0.02)
    cb.set_label(p.get('cbar_label', 'E$_\\mathrm{aKAN}$ / E$_\\mathrm{spline\\ KAN}$'))
    ticks = [t for t in [0.1, 0.2, 0.5, 1, 2, 5, 10] if 1 / lim <= t <= lim]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f'{t:g}' for t in ticks])
    cb.ax.minorticks_off()
    fig.tight_layout()
    for f in p.get('formats', ['png', 'pdf', 'svg']):
        fig.savefig(os.path.join(out, f'hw_design_space_map.{f}'), dpi=300)
    plt.close(fig)


def plot_lines(rows, cfg, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = cfg.get('plot') or {}
    V, T, Z = to_grid(rows, 'akan_energy_J')
    E_sp = rows[0]['spline_energy_J']
    sel = [float(t) for t in p.get('line_t_ns', [100, 1000, 10000])]
    cols = p.get('line_colors', ['#004488', '#6699cc', '#99aacc'])
    fig, ax = plt.subplots(figsize=tuple(p.get('figsize', [3.5, 3.0])))
    for k, t in enumerate(sel):
        j = int(np.argmin(np.abs(np.log(T / t))))
        ax.plot(V, Z[:, j] * 1e12, color=cols[k % len(cols)], lw=1.5, label=f'aKAN, {fmt_t(T[j])}')
    ax.axhline(E_sp * 1e12, color='k', ls='--', lw=1.0, label='digital spline KAN')
    ax.set_yscale('log')
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f'{v:g}' if str(f'{v:g}')[0] in '25' else ''))
    ax.set_xlabel(p.get('ylabel', 'Electrode voltage range, ±V (V)'))
    ax.set_ylabel(p.get('energy_label', 'Energy per inference (pJ)'))
    ax.legend(frameon=False, fontsize=p.get('legend_fontsize', 7))
    fig.tight_layout()
    for f in p.get('formats', ['png', 'pdf', 'svg']):
        fig.savefig(os.path.join(out, f'hw_design_space_lines.{f}'), dpi=300)
    plt.close(fig)


def nearest(rows, V, t):
    return min(rows, key=lambda r: (abs(r['half_range_V'] - V), abs(math.log(r['t_rnpu_ns'] / t))))


def report(rows, meta, cfg, out):
    sc = cfg.get('scaling') or {}
    n = float(sc.get('power_exponent', 2.0))
    ci = float(sc['current_exponent']) if sc.get('current_exponent') is not None else n - 1.0
    V, T, Z = to_grid(rows, 'ratio')
    L = ["# aKAN design space: operating range and settling time\n"]
    if meta:
        L += [f"- aKAN: {meta['akan_layers']}, {meta['akan_rnpus']} RNPUs (`{meta['akan_run']}`); tau = "
              f"{hc.fmt(meta['tau'], 's')}, TIAs: {meta['tia_settle']}, amplifier settling "
              f"{meta['amp_settle_ns']:g} ns per stage",
              f"- spline KAN: {meta['spline']} (`{meta['spline_run']}`): {hc.fmt(meta['E_spline'], 'J')}, "
              f"{hc.fmt(meta['spline_latency'], 's')}"]
    L += [f"- reference range ±{cfg.get('reference_half_range_V', 2.0)} V; RNPU power ∝ V_r^{n:g}"
          + (f" (P_ref = {meta['P_ref']:g} nW)" if meta else "")
          + f"; currents (hold bias, TIA full scale) ∝ V_r^{ci:g}; supply 2 V_r + {sc.get('headroom_V', 0.5)} V; "
          f"first-layer gain 2 V_r / {sc.get('dac_range_V', 0.6)} V",
          "- assumption: a device with a smaller range offers the same nonlinear functions\n",
          "## Crossover (aKAN energy = spline KAN energy)\n",
          "| RNPU settling time | largest range with E_aKAN <= E_spline |", "|---|---|"]
    for t, v in crossover(V, T, Z):
        L.append(f"| {fmt_t(t)} | " + (f"±{v:.2f} V" if v is not None else
                                        ("whole range" if np.all(Z[:, list(T).index(t)] <= 1) else "none")) + " |")
    L += ["", "## Marked design points (nearest grid point)\n",
          "| point | range | t_RNPU | aKAN energy | ratio | latency | devices | mapping | TIAs | control hold | "
          "DACs + ADC |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for pt in (cfg.get('plot') or {}).get('points', []):
        r = nearest(rows, float(pt['V']), float(pt['t_ns']))
        L.append(f"| {pt.get('label', '')} | ±{r['half_range_V']:.2f} V | {fmt_t(r['t_rnpu_ns'])} | "
                 f"{hc.fmt(r['akan_energy_J'], 'J')} | {r['ratio']:.2f} | {hc.fmt(r['akan_latency_s'], 's')} | "
                 f"{hc.fmt(r['devices_J'], 'J')} | {hc.fmt(r['input_mapping_J'] + r['node_inverters_J'], 'J')} | "
                 f"{hc.fmt(r['summing_amplifiers_J'], 'J')} | "
                 f"{hc.fmt(r['control_hold_J'] + r['control_refresh_J'], 'J')} | "
                 f"{hc.fmt(r['input_DACs_J'] + r['output_ADC_J'], 'J')} |")
    with open(os.path.join(out, 'hw_design_space.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def run(config_path=CONFIG_PATH):
    from common.reporting import load_yaml, find_config, make_out_dir
    cfg = load_yaml(find_config(config_path, __file__))
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'hw_design_space'))
    meta = None
    if cfg.get('from_csv'):
        rows = read_csv(cfg['from_csv'])
    else:
        rows, meta = compute(cfg)
        with open(os.path.join(out, 'hw_design_space.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, 0.0) for k in COLS})
    plot_map(rows, cfg, out)
    plot_lines(rows, cfg, out)
    report(rows, meta, cfg, out)
    print(f"saved {out}")
    return out


if __name__ == '__main__':
    run(CONFIG_PATH)
