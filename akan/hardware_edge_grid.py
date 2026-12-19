"""
Decision field of a trained aKAN from measured RNPU transfer curves (2-D classification: moons, spirals, hex_lattice,
star, ...).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Why this works: with its control voltages fixed, the current of an RNPU depends only on its own input u in [-1, 1]
(hidden RNPUs get a node output clamped to [-1, 1], so the same range). Every RNPU is therefore measured once along a
fine grid of u, with exactly the protocol of akan_hardware_inference.py (return to zero, random order, dummy level,
gain correction against the surrogate). The network is then evaluated anywhere in software: per layer, the measured
curves are interpolated at the RNPUs' inputs, scaled and summed per node, clamped, and the output affine is applied.
Cost: n_RNPUs x n_grid_u x repeats readings, instead of n_RNPUs readings per field point.

What the field is: the decision field reconstructed from the measured transfer curves. It contains the real device
shapes (surrogate mismatch, gain correction) and ONE realisation of the noise per grid point (frozen into the curves;
`repeats` averages it down). It does not show the reading-to-reading jitter of a live evaluation: report the test
accuracy of the point-by-point hardware inference, and use compare_hardware to check that both agree.

Checks written to the report:
  * interpolation error: the network evaluated from the surrogate's curves on the same u grid vs the exact simulation
    (shows whether n_grid_u is fine enough);
  * with compare_hardware (a hardware_results.npz of akan_hardware_inference.py for the same kan.pt): reconstruction vs
    direct hardware inference at the same points (same-class fraction, rms output difference).

Saved in the output folder: edge_grid.npz (curves, fields), field_hardware.png/.pdf, field_simulation.png/.pdf,
fields.png (side by side + difference), curves.png (measured vs surrogate per RNPU), edge_grid_report.md, config.yaml.
Without measuring again: `replot:` an earlier edge_grid.npz only redraws its figures (same folder, nothing
recomputed, no model needed); `curves:` an earlier edge_grid.npz re-evaluates the network from its curves (e.g. another
field resolution or interpolation) into a new folder.
"""
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import torch

from akan.train_akan import load_kan
from common.config import save_config
from common.datasets import task_points
from common.metrics import predict_class
from common.plotting import grid_for, save_decision_figure, decision_panel
from common.reporting import load_yaml, make_out_dir

CONFIG_PATH = 'configs/hardware_edge_grid_config.yaml'


# evaluation from curves
def interp_curve(u_grid, curve, u, kind='linear'):
    u = np.clip(u, u_grid[0], u_grid[-1])
    if kind == 'pchip':
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(u_grid, curve)(u)
    return np.interp(u, u_grid, curve)


def evaluate_from_curves(X, hw, u_grid, curves, kind='linear'):
    """Network output for inputs X from one current curve per RNPU (curves[k]: the current used by the KAN, in the
    order of hw['rnpus'], on u_grid). Same arithmetic as akan_hardware_inference.py."""
    lo, hi = np.array(hw['input_normalization']['x_min']), np.array(hw['input_normalization']['x_max'])
    u = np.clip(2 * (np.asarray(X, float) - lo) / np.maximum(hi - lo, 1e-12) - 1, -1, 1)
    dims = hw['layers']
    for l, d_out in enumerate(dims[1:]):
        z = np.zeros((len(u), d_out))
        for k, r in enumerate(hw['rnpus']):
            if r['layer'] == l:
                z[:, r['output']] += r['output_scale'] * interp_curve(u_grid, curves[k], u[:, r['input']], kind)
        u = np.clip(z, -1, 1) if l < len(dims) - 2 else z
    return np.array(hw['output_affine']['scale']) * u + np.array(hw['output_affine']['bias'])


def surrogate_curves(model, hw, u_grid):
    """The surrogate's current (as used by the KAN: absolute, or minus the 0 V current) on u_grid, per RNPU."""
    from akan.akan_hardware_inference import surrogate_currents
    out = []
    for r in hw['rnpus']:
        va, vb = r['input_voltage_at_u_minus1'], r['input_voltage_at_u_plus1']
        I, I0 = surrogate_currents(model, r, va + (vb - va) * (u_grid + 1) / 2)
        out.append(I - I0 if hw['output_mode'] == 'relative_0V' else I)
    return np.array(out)


def measure_curves(cfg, model, hw, u_grid, rng):
    from brainspy.utils.io import load_configs
    from akan.akan_hardware_inference import measure_rnpu, collection_protocol, surrogate_currents, correction_fit
    dev_files = {model.device_labels[0]: cfg['device_config']}
    dev_files.update(cfg.get('device_configs') or {})
    used = sorted({r['device'] for r in hw['rnpus']})
    missing = [d for d in used if d not in dev_files]
    if missing:
        sys.exit(f"no device config for {missing}: give them in device_configs (label: brainspy config file)")
    setups = {}
    for lab in used:
        dc_ = load_configs(dev_files[lab])
        st_ = dc_['driver']['instruments_setup']
        dv_ = dc_['devices'][0]
        setups[lab] = dict(cfg=dc_, act_no=len(st_[dv_]['activation_channels']),
                           v_ranges=np.asarray(st_[dv_]['activation_voltage_ranges'], float),
                           act_freq=float(st_['activation_sampling_frequency']),
                           read_freq=float(st_['readout_sampling_frequency']))
    freqs = {(s['act_freq'], s['read_freq']) for s in setups.values()}
    assert len(freqs) == 1, "sampling frequencies differ between the devices"
    act_freq, read_freq = freqs.pop()
    prot, prot_src = collection_protocol(model.surrogate.meta, cfg.get('protocol_override'))
    p = dict(level_points=int(round(prot['level_ms'] * 1e-3 * act_freq)), slope_len=int(prot['slope_len']),
             slope_controls=int(prot['slope_controls']), wait_points=int(round(prot['wait_ms'] * 1e-3 * act_freq)),
             read_window_ms=list(prot['read_window_ms']), read_freq=read_freq, read_ratio=int(round(read_freq / act_freq)),
             output_col=int(cfg.get('output_col', -1)), max_points_per_call=int(cfg.get('max_points_per_call', 200)),
             pause_s=float(cfg.get('pause_s', 0.2)), point_order=str(cfg.get('point_order', 'random')).lower())
    for r in hw['rnpus']:                                   # safety: every voltage inside the device's ranges
        vr = setups[r['device']]['v_ranges']
        for v in (r['input_voltage_at_u_minus1'], r['input_voltage_at_u_plus1']):
            assert vr[r['input_electrode'], 0] - 1e-9 <= v <= vr[r['input_electrode'], 1] + 1e-9, \
                f"input voltage {v} outside the range of electrode {r['input_electrode']}"
        for e, v in r['control_voltages'].items():
            assert vr[int(e), 0] - 1e-9 <= v <= vr[int(e), 1] + 1e-9, f"control {v} outside the range of electrode {e}"
    gc = str(cfg.get('gain_correction', 'gain_offset')).lower()
    gc = 'none' if gc in ('false', 'null') else gc
    min_span = float(cfg.get('gain_correction_min_span_nA', 1.0))
    reps = int(cfg.get('repeats', 1))
    n_r, n_u = len(hw['rnpus']), len(u_grid)
    print(f"{n_r} RNPUs x {n_u} grid points x {reps} repeats = {n_r * n_u * reps} readings; protocol from {prot_src}")
    res = {k: np.zeros((n_r, reps, n_u)) for k in ('I_x', 'I0_before', 'I0_after', 'I_used')}
    gain, offset = np.ones(n_r), np.zeros(n_r)
    t0 = time.time()
    for k, r in enumerate(hw['rnpus']):
        va, vb = r['input_voltage_at_u_minus1'], r['input_voltage_at_u_plus1']
        v = va + (vb - va) * (u_grid + 1) / 2
        vv, uu = np.tile(v, reps), np.tile(u_grid, reps)        # all repeats in one randomised sequence
        st_ = setups[r['device']]
        ctrl = {int(e): float(c) for e, c in r['control_voltages'].items()}
        I_x, I_b, I_a, _ = measure_rnpu(st_['cfg']['driver'], st_['act_no'], r['input_electrode'], ctrl, vv, p,
                                        float(va + 0.75 * (vb - va)), rng, key=uu)
        I_x, I_b, I_a = (a.reshape(reps, n_u) for a in (I_x, I_b, I_a))
        I_sim, _ = surrogate_currents(model, r, v)
        g, o = correction_fit(np.tile(I_sim, reps), I_x.ravel(), gc, min_span)
        rel = hw['output_mode'] == 'relative_0V'
        res['I_x'][k], res['I0_before'][k], res['I0_after'][k] = I_x, I_b, I_a
        res['I_used'][k] = (I_x - 0.5 * (I_b + I_a)) / g if rel else (I_x - o) / g
        gain[k], offset[k] = g, o
        el = time.time() - t0
        print(f"RNPU {k + 1}/{n_r} (layer {r['layer']}, {r['input']} -> {r['output']} #{r['rnpu']}, {r['device']}) "
              f"done, ~{el / (k + 1) * (n_r - k - 1) / 60:.1f} min left")
    return res, gain, offset, dict(protocol=prot, protocol_source=prot_src, gain_correction=gc)


def plot_fields(out_dir, g0, g1, F_hw, F_sim, X, y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    save_decision_figure(os.path.join(out_dir, 'field_hardware'), F_hw, g0, g1, X, y)
    save_decision_figure(os.path.join(out_dir, 'field_simulation'), F_sim, g0, g1, X, y)
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2))
    decision_panel(axs[0], F_sim, g0, g1, X, y, point_size=10, edge_width=0.4)
    axs[0].set_title('simulation (surrogate)', fontsize=8)
    decision_panel(axs[1], F_hw, g0, g1, X, y, point_size=10, edge_width=0.4)
    axs[1].set_title('from measured RNPU curves', fontsize=8)
    if F_hw.shape[1] <= 2:
        # binary: the logit (one output node), or out_1 - out_0 (two output nodes, softmax)
        lg = (lambda F: F[:, :1]) if F_hw.shape[1] == 1 else (lambda F: F[:, 1:2] - F[:, 0:1])
        F_hw, F_sim = lg(F_hw), lg(F_sim)
        d = (F_hw - F_sim)[:, 0].reshape(len(g1), len(g0))
        lim = float(np.percentile(np.abs(d), 99)) or 1.0
        im = axs[2].imshow(d, origin='lower', extent=[g0[0], g0[-1], g1[0], g1[-1]], aspect='auto', cmap='RdBu_r',
                           vmin=-lim, vmax=lim)
        for F, ls in ((F_sim, '--'), (F_hw, '-')):
            axs[2].contour(g0, g1, F[:, 0].reshape(len(g1), len(g0)), levels=[0], colors='k', linewidths=0.8,
                           linestyles=ls)
        axs[2].set_box_aspect(1)
        fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
        axs[2].set_title('logit difference (measured − simulation)\nboundary: — measured, -- simulation', fontsize=8)
    else:
        same = predict_class(F_hw) == predict_class(F_sim)
        axs[2].imshow(same.reshape(len(g1), len(g0)), origin='lower', extent=[g0[0], g0[-1], g1[0], g1[-1]],
                      aspect='auto', cmap='Greys_r', vmin=0, vmax=1)
        axs[2].set_title('same class (white)', fontsize=8)
        axs[2].set_box_aspect(1)
    for a in axs:
        a.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fields.png'), dpi=200)
    plt.close(fig)


def plot_curves(out_dir, hw, u_grid, I_used, I_sim):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(hw['rnpus'])
    nc = min(6, n)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(1.9 * nc, 1.5 * nr), squeeze=False)
    for k, r in enumerate(hw['rnpus']):
        a = axs.flat[k]
        for rep in I_used[k]:
            a.plot(u_grid, rep, '.', ms=1.5, color='#4477AA', alpha=0.5)
        a.plot(u_grid, I_used[k].mean(0), '-', lw=0.8, color='#004488')
        a.plot(u_grid, I_sim[k], '-', lw=0.8, color='0.5')
        a.set_title(f"L{r['layer']} {r['input']}→{r['output']} #{r['rnpu']}", fontsize=6, pad=2)
        a.tick_params(labelsize=5, length=2, pad=1)
    for a in list(axs.flat)[n:]:
        a.axis('off')
    fig.suptitle('current used by the KAN [nA] vs u: measured (blue, points = readings) and surrogate (grey)', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'curves.png'), dpi=200)
    plt.close(fig)


def replot(npz_path, out_dir=None):
    """Redraw every figure from a saved edge_grid.npz (no device, no model needed). Written next to the npz unless
    out_dir is given. To change the field resolution or the interpolation, use `curves:` instead (re-evaluates)."""
    d = np.load(npz_path, allow_pickle=False)
    out_dir = out_dir or os.path.dirname(os.path.abspath(npz_path))
    os.makedirs(out_dir, exist_ok=True)
    rn = [dict(layer=int(l), output=int(o), input=int(i), rnpu=int(k)) for l, o, i, k in
          zip(d['rnpu_layer'], d['rnpu_output'], d['rnpu_input'], d['rnpu_index'])]
    plot_fields(out_dir, d['g0'], d['g1'], d['field_hardware'], d['field_simulation'], d['X'], d['y'])
    plot_curves(out_dir, dict(rnpus=rn), d['u_grid'], d['I_used'], d['I_sim'])
    print(f"Replotted from {npz_path} into {out_dir}")
    return out_dir


def run(config_path=CONFIG_PATH):
    cfg = load_yaml(config_path)
    if cfg.get('replot'):                                       # only redraw the figures of an earlier run
        return replot(cfg['replot'], cfg.get('replot_dir'))
    rng = np.random.default_rng(int(cfg.get('seed', 0)))
    model = load_kan(cfg['kan'], device='cpu')
    hw = model.hardware_parameters()
    ck = torch.load(cfg['kan'], map_location='cpu')
    fc = cfg.get('field') or {}
    X, y, task = task_points(ck['task'], fc.get('points', 'test'), 100, fc.get('max_points'), rng)
    if task != 'classification' or X.shape[1] != 2:
        sys.exit("hardware_edge_grid: for 2-D classification tasks (moons, spirals, hex_lattice, star, ...)")
    kind = str(cfg.get('interpolation', 'linear')).lower()
    assert kind in ('linear', 'pchip'), "interpolation must be linear or pchip"

    base = cfg.get('output_dir')
    out_dir = make_out_dir(base, None) if base else make_out_dir(
        os.path.join(os.path.dirname(os.path.abspath(cfg['kan'])), 'edge_grid'), None)
    save_config(cfg, out_dir)

    if cfg.get('curves'):                                       # re-evaluate an earlier measurement
        d = np.load(cfg['curves'], allow_pickle=False)
        u_grid, res = d['u_grid'], {k: d[k] for k in ('I_x', 'I0_before', 'I0_after', 'I_used')}
        gain, offset = d['corr_gain'], d['corr_offset']
        info = dict(protocol_source=f"reused from {cfg['curves']}", gain_correction=str(d['gain_correction']))
        assert res['I_used'].shape[0] == len(hw['rnpus']), "the curves file belongs to another network"
    else:
        u_grid = np.linspace(-1, 1, int(cfg.get('n_grid_u', 101)))
        res, gain, offset, info = measure_curves(cfg, model, hw, u_grid, rng)
    I_meas = res['I_used'].mean(1)                              # (n_rnpus, n_u): average over repeats
    I_sim = surrogate_curves(model, hw, u_grid)

    # fields
    g0, g1, G = grid_for(X, int(fc.get('n', 200)), float(fc.get('margin', 0.05)))
    F_hw = evaluate_from_curves(G, hw, u_grid, I_meas, kind)
    with torch.no_grad():
        F_sim = model(torch.tensor(G)).numpy()
    F_sim_grid = evaluate_from_curves(G, hw, u_grid, I_sim, kind)
    interp_err = float(np.max(np.abs(F_sim_grid - F_sim)))
    interp_flip = float(np.mean(predict_class(F_sim_grid) != predict_class(F_sim)))
    P_hw = evaluate_from_curves(X, hw, u_grid, I_meas, kind)
    with torch.no_grad():
        P_sim = model(torch.tensor(X)).numpy()
    acc_hw = float(np.mean(predict_class(P_hw) == y))
    acc_sim = float(np.mean(predict_class(P_sim) == y))
    field_agree = float(np.mean(predict_class(F_hw) == predict_class(F_sim)))

    cmp = None
    if cfg.get('compare_hardware'):
        h = np.load(cfg['compare_hardware'], allow_pickle=False)
        P_rec = evaluate_from_curves(h['X'], hw, u_grid, I_meas, kind)
        ph = h['pred_hardware']
        cmp = dict(file=cfg['compare_hardware'], n=len(ph),
                   same_class=float(np.mean(predict_class(P_rec) == predict_class(ph))),
                   rms_output_difference=float(np.sqrt(np.mean((P_rec - ph) ** 2))),
                   rms_hardware_minus_simulation=float(np.sqrt(np.mean((ph - h['pred_simulation']) ** 2))))
        if len(h['y']):
            cmp['accuracy_direct_hardware'] = float(np.mean(predict_class(ph) == h['y']))
            cmp['accuracy_reconstructed'] = float(np.mean(predict_class(P_rec) == h['y']))

    np.savez_compressed(os.path.join(out_dir, 'edge_grid.npz'), u_grid=u_grid, corr_gain=gain, corr_offset=offset,
                        gain_correction=info['gain_correction'], I_sim=I_sim, I_measured=I_meas, g0=g0, g1=g1,
                        field_hardware=F_hw, field_simulation=F_sim, X=X, y=y,
                        rnpu_layer=np.array([r['layer'] for r in hw['rnpus']]),
                        rnpu_output=np.array([r['output'] for r in hw['rnpus']]),
                        rnpu_input=np.array([r['input'] for r in hw['rnpus']]),
                        rnpu_index=np.array([r['rnpu'] for r in hw['rnpus']]),
                        rnpu_scale=np.array([r['output_scale'] for r in hw['rnpus']]), **res)
    plot_fields(out_dir, g0, g1, F_hw, F_sim, X, y)
    plot_curves(out_dir, hw, u_grid, res['I_used'], I_sim)

    noise_rms = float(np.sqrt(np.mean(res['I_used'].std(1, ddof=1) ** 2))) if res['I_used'].shape[1] > 1 else None
    L = ["# Decision field from measured RNPU curves\n",
         f"{datetime.now():%Y-%m-%d %H:%M}. aKAN `{cfg['kan']}` ({hw['layers']}, {len(hw['rnpus'])} RNPUs, output mode "
         f"{hw['output_mode']}). Every RNPU measured on {len(u_grid)} values of u in [-1, 1] × {res['I_used'].shape[1]} "
         f"repeat(s) (averaged); protocol: {info['protocol_source']}; gain correction {info['gain_correction']}; "
         f"interpolation {kind}. Field: {len(g0)} × {len(g1)} points.\n",
         "The field is reconstructed from the measured transfer curves: it contains the real device shapes and one "
         "(averaged) realisation of the noise per grid value, not the reading-to-reading jitter of a live evaluation.\n",
         "| check | value |", "|---|---|",
         f"| interpolation error (surrogate curves on this grid vs exact simulation): max |Δ output| | {interp_err:.3g} |",
         f"| field points whose class changes by the interpolation alone | {100 * interp_flip:.2f} % |",
         f"| accuracy on the {fc.get('points', 'test')} points: reconstructed from measured curves | {100 * acc_hw:.2f} % |",
         f"| accuracy on the same points: simulation | {100 * acc_sim:.2f} % |",
         f"| field points with the same class as in simulation | {100 * field_agree:.2f} % |"]
    if noise_rms is not None:
        L.append(f"| rms spread between repeats of one grid value (current used) | {noise_rms:.3g} nA |")
    if cmp:
        L += [f"| vs direct hardware inference ({cmp['n']} points of `{os.path.basename(os.path.dirname(cmp['file']))}`):"
              f" same class | {100 * cmp['same_class']:.2f} % |",
              f"| … rms output difference reconstructed − direct | {cmp['rms_output_difference']:.3g} |",
              f"| … for scale: rms output difference direct hardware − simulation | "
              f"{cmp['rms_hardware_minus_simulation']:.3g} |"]
        if 'accuracy_direct_hardware' in cmp:
            L += [f"| … accuracy direct hardware / reconstructed | {100 * cmp['accuracy_direct_hardware']:.2f} % / "
                  f"{100 * cmp['accuracy_reconstructed']:.2f} % |"]
    L += ["", "Reading: a small interpolation error (and almost no class changes) means n_grid_u is fine enough. "
          "Agreement with the direct hardware inference (same class for nearly all points, rms difference not larger "
          "than the hardware−simulation difference) means the field is a faithful picture of the hardware; the "
          "remaining difference is the noise of single readings (the direct run is not averaged) and drift between "
          "the two measurements.",
          "", "Figures: field_hardware.png/.pdf and field_simulation.png/.pdf (paper panels), fields.png (side by "
          "side and the difference), curves.png (measured vs surrogate per RNPU)."]
    with open(os.path.join(out_dir, 'edge_grid_report.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[4:]))
    print(f"Saved to {out_dir}")
    return out_dir


if __name__ == '__main__':
    run(CONFIG_PATH)
