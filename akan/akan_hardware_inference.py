"""
Run a trained RNPU-KAN on the hardware, layer by layer, and compare with the target and with the simulation.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

How it works
------------
For every layer, for every RNPU (one driver call per RNPU, or several if there are many points):
    controls ramp up -> wait at 0 V -> dummy point -> 0 V -> V(u_1) -> 0 V -> V(u_2) -> 0 V -> ... -> controls ramp down
  * exactly the return-to-zero protocol of the surrogate data collection (timing read from its configs_surrogate.yaml)
  * V(u) = input voltage mapping of that RNPU, controls = its trained control voltages (hardware_parameters.json)
  * the points are measured in random order (as in the collection) and put back in order afterwards;
    point_order: sorted / sorted_desc measures them as a sweep in the RNPU's input u instead (diagnostic: slow drift
    then shows as a smooth bend rather than scatter)
  * output_mode absolute: I = I(V(u));  relative_0V: I = I(V(u)) - 0.5 [I(0 V before) + I(0 V after)]
Then, in software: layer output_j = sum_i sum_k scale_ijk * I_ijk, the next layer's inputs = outputs clamped to
[-1, 1], and finally y = out_scale * z + out_bias.

The same points are also evaluated with the surrogate (no noise), and every measured RNPU current is compared with
the surrogate's prediction at the same voltages: that shows directly how well the surrogate describes the device in
the trained configurations (and whether the device drifted since the surrogate data were taken).

Optional gain correction (gain_correction): right after an RNPU is measured, its currents are fitted against the
surrogate at the same voltages (measured ~ gain * surrogate + offset; no targets needed) and converted back to the
surrogate's scale before they are summed and fed to the next layer. This removes gain/offset drift of the device
since the surrogate data were taken, in every layer (recalibration below only touches the last layer).

Optional least-squares recalibration (recalibration.enabled): extra calibration points (by default the training
points) are measured in the same driver calls as the evaluation points. On the calibration points only, the last
layer is refitted to the targets from the measured currents:
  * last_layer: y_j = b_j + sum_k c_k * I_k over the RNPUs of the last layer feeding output j (new per-RNPU scales
    and bias; the voltages and the hidden layers stay as trained)
  * affine:     y_j = b_j + a_j * z_j  (only the final scale and bias, i.e. a global gain/offset correction)
Classification: the same least squares on one-hot targets. The recalibrated KAN is then scored on the evaluation
points, which were not used in the fit, and saved as hardware_parameters_recalibrated.json.

Several devices (RNPUs replaced by akan/replace_rnpu.py): every RNPU is measured on its own device, with the
brainspy config of that device from device_configs ({label: file}; the first device: device_config). If a device is
no longer mounted, reuse_measurements takes its RNPUs' currents from an earlier run (only allowed when they got
exactly the same voltages at the same points, e.g. the other RNPUs of a single-layer KAN).

Saved: results.json (metrics in the same layout as the trainings, common/reporting.py), hardware_results.npz (all measured currents and outputs; per RNPU also u_in, I_used, contribution, scale and
voltages, in the order of hardware_parameters.json['rnpus']), hardware_report.md, hardware_inference.png
"""
import copy
import os
import sys
import json
import time
from datetime import datetime

import numpy as np
import torch

from brainspy.utils.io import load_configs
from brainspy.utils.manager import get_driver

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

from common.datasets import task_points
from common.metrics import predict_class, CLS_METRICS, task_metrics
from common.config import save_config
from common.reporting import load_yaml, find_config, make_out_dir, write_results_json
from akan.train_akan import load_kan, kan_parameter_count

CONFIG_PATH = 'configs/akan_hardware_config.yaml'


# waveforms (same protocol as the data collection)
def ramping(bias_value, slope_points_no, meas_length):
    return np.concatenate((np.linspace(0, bias_value, slope_points_no),
                           np.full(meas_length - 2 * slope_points_no, bias_value),
                           np.linspace(bias_value, 0, slope_points_no)))


def build_activation(act_no, input_idx, controls, levels, p):
    """Input electrode: 0 V during ramp + wait, then the levels (each with an edge of slope_len points), then 0 V."""
    parts, starts, prev = [np.zeros(p['slope_controls'] + p['wait_points'])], [], 0.0
    pos = p['slope_controls'] + p['wait_points']
    for v in levels:
        starts.append(pos)
        parts.append(np.linspace(prev, v, p['slope_len'], endpoint=False))
        parts.append(np.full(p['level_points'] - p['slope_len'], v))
        pos += p['level_points']
        prev = v
    parts.append(np.zeros(p['slope_controls']))
    vin = np.concatenate(parts)
    act = np.zeros((act_no, len(vin)))
    for j in range(act_no):
        if j != input_idx:
            act[j] = ramping(controls.get(j, 0.0), p['slope_controls'], len(vin))
    act[input_idx] = vin
    assert np.allclose(act[:, 0], 0) and np.allclose(act[:, -1], 0), "waveform must start and end at 0 V"
    return act, np.array(starts)


def measurement_order(n, mode, rng, key=None):
    """Order in which the points are measured. random: shuffled (as in the surrogate collection); sorted / sorted_desc:
    ascending / descending `key` (the RNPU's input u), i.e. a sweep: slow drift then bends the curve smoothly instead
    of scattering the points."""
    if mode == 'random':
        return rng.permutation(n)
    o = np.argsort(np.asarray(key, float), kind='stable')
    return o if mode == 'sorted' else o[::-1]


def measure_rnpu(driver_configs, act_no, input_idx, controls, v_points, p, x_dummy, rng, key=None):
    """Measure one RNPU at the input voltages v_points (return-to-zero; order p['point_order'], sorted by `key`).
    Returns I(V), I(0 V before), I(0 V after) in the order of v_points, and the measurement rank of every point
    (0 = measured first)."""
    order = measurement_order(len(v_points), p.get('point_order', 'random'), rng,
                              v_points if key is None else key)
    I_x, I_b, I_a = np.empty(len(v_points)), np.empty(len(v_points)), np.empty(len(v_points))
    for s in range(0, len(order), p['max_points_per_call']):
        chunk = order[s:s + p['max_points_per_call']]
        levels = [x_dummy, 0.0]
        for v in v_points[chunk]:
            levels += [float(v), 0.0]
        act, starts = build_activation(act_no, input_idx, controls, levels, p)
        driver = get_driver(driver_configs)
        try:
            out = np.asarray(driver.forward_numpy(act.T))
        finally:
            driver.close_tasks()
        out = out[:, None] if out.ndim == 1 else out
        assert out.shape[0] == act.shape[1] * p['read_ratio'], "unexpected number of readout samples"
        i = out[:, p['output_col']]
        w0 = int(round(p['read_window_ms'][0] * 1e-3 * p['read_freq']))
        w1 = int(round(p['read_window_ms'][1] * 1e-3 * p['read_freq']))
        means = np.array([i[st * p['read_ratio'] + w0:st * p['read_ratio'] + w1].mean() for st in starts])
        for m, idx in enumerate(chunk):
            kx = 2 + 2 * m
            I_x[idx], I_b[idx], I_a[idx] = means[kx], means[kx - 1], means[kx + 1]
        time.sleep(p['pause_s'])
    rank = np.empty(len(v_points), np.int64)
    rank[order] = np.arange(len(v_points))
    return I_x, I_b, I_a, rank


def collection_protocol(surrogate_meta, override):
    """Timing of the surrogate data collection (configs_surrogate.yaml next to the data), unless overridden."""
    from common.paths import find_file
    prot = None
    for f in surrogate_meta.get('data_files', []):
        # the stored path may come from another computer (other user folder): find_file looks below the akan folder
        cfg = find_file(os.path.join(os.path.dirname(f), 'reproducibility', 'configs_surrogate.yaml'),
                        required=False, min_parts=4)
        if cfg:
            prot = load_yaml(cfg)['protocol']
            src = cfg
            break
    if prot is None:
        prot = dict(level_ms=15.0, read_window_ms=[5.0, 15.0], slope_len=5, wait_ms=1000.0, slope_controls=100)
        src = 'defaults (configs_surrogate.yaml not found)'
        print("WARNING: the timing of the surrogate data collection (reproducibility/configs_surrogate.yaml next to "
              "the surrogate data) was not found; using the default protocol. Set protocol_override if your "
              "collection used other values.")
    prot = dict(prot)
    for k, v in (override or {}).items():
        if v is not None:
            prot[k] = v
    return prot, src


def surrogate_currents(model, r, v):
    """Surrogate prediction for one RNPU (of its own device) at input voltages v: I(V) and I(input electrode at 0 V)."""
    dev = model.device_labels.index(r.get('device', model.device_labels[0]))
    V = np.zeros((len(v), model.n_el), np.float32)
    for c, el in enumerate(model.electrodes):
        V[:, c] = v if el == r['input_electrode'] else r['control_voltages'].get(str(el), 0.0)
    V0 = V.copy()
    V0[:, model.electrodes.index(r['input_electrode'])] = 0.0
    with torch.no_grad():
        return (model.surrogate_current(torch.tensor(V), dev).numpy().astype(float),
                model.surrogate_current(torch.tensor(V0), dev).numpy().astype(float))


def reused_currents(prev, r, v, u_in):
    """Currents of one RNPU taken from an earlier hardware run (hardware_results.npz), e.g. the RNPUs of a device
    that is no longer mounted. Only valid if that RNPU got exactly the same voltages at the same points."""
    k = np.where((prev['rnpu_layer'] == r['layer']) & (prev['rnpu_output'] == r['output'])
                 & (prev['rnpu_input'] == r['input']) & (prev['rnpu_index'] == r['rnpu']))[0]
    if len(k) != 1:
        sys.exit(f"reuse_measurements: RNPU layer {r['layer']} {r['input']}->{r['output']} #{r['rnpu']} not found")
    k = int(k[0])
    n = len(v)
    if prev['v_in'].shape[1] < n or not np.allclose(prev['v_in'][k][:n], v, atol=1e-6) \
            or not np.allclose(prev['u_in'][k][:n], u_in, atol=1e-6):
        sys.exit(f"reuse_measurements: RNPU layer {r['layer']} {r['input']}->{r['output']} #{r['rnpu']} had other "
                 f"input voltages in the earlier run (other points, or its input changed because an RNPU upstream "
                 f"was replaced): measure it again")
    if 'rnpu_controls' in prev.files:
        ctrl_prev = prev['rnpu_controls'][k]
        el = list(prev['electrodes'])
        for e, c in r['control_voltages'].items():
            if not np.isclose(ctrl_prev[el.index(int(e))], c, atol=1e-6):
                sys.exit(f"reuse_measurements: RNPU layer {r['layer']} {r['input']}->{r['output']} #{r['rnpu']} had "
                         f"other control voltages in the earlier run: measure it again")
    return prev['I_x'][k][:n].copy(), prev['I0_before'][k][:n].copy(), prev['I0_after'][k][:n].copy()


def correction_fit(I_sim, I_meas, mode, min_span):
    """measured ~ gain * surrogate + offset for one RNPU. Falls back to an offset only when the surrogate current
    hardly varies over the points (gain undetermined) or the fitted gain is implausible."""
    if mode == 'none':
        return 1.0, 0.0
    if np.ptp(I_sim) >= min_span:
        if mode == 'gain_offset':
            g, o = np.polyfit(I_sim, I_meas, 1)
        else:                                                   # 'gain': through the origin
            g, o = float(I_sim @ I_meas / max(I_sim @ I_sim, 1e-12)), 0.0
        if 0.5 < g < 2.0:
            return float(g), float(o)
    return 1.0, (float(np.mean(I_meas - I_sim)) if mode == 'gain_offset' else 0.0)


def ridge_fit(F, t, ridge):
    """Least squares t ~ b + F @ c on standardised columns, relative ridge on c only (not on b)."""
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Fs = (F - mu) / sd
    w = np.linalg.solve(Fs.T @ Fs + ridge * len(F) * np.eye(F.shape[1]), Fs.T @ (t - t.mean()))
    c = w / sd
    return c, float(t.mean() - mu @ c)


def recalibrate(measured, hw, cal, yc, task, mode, ridge):
    """Refit the last layer on the calibration points. Returns predictions for all points and the new parameters."""
    last = len(hw['layers']) - 2
    d_out = hw['layers'][-1]
    a0 = np.array(hw['output_affine']['scale'], float)
    if task == 'classification':        # one output node: targets -1 / +1 (decision at 0); several: one-hot
        T = (2.0 * yc - 1)[:, None] if d_out == 1 else np.eye(d_out)[yc.astype(np.int64)]
    else:
        T = np.asarray(yc, float).reshape(len(yc), -1)
    new = copy.deepcopy(hw)
    n_all = len(measured[0]['I_used'])
    pred = np.zeros((n_all, d_out))
    coefs = []
    for j in range(d_out):
        ms = [m for m in measured if m['layer'] == last and m['output'] == j]
        F = np.stack([m['I_used'] for m in ms], 1)
        if mode == 'affine':
            z = F @ np.array([m['output_scale'] for m in ms])
            c, b = ridge_fit(z[cal, None], T[:, j], ridge)
            pred[:, j] = b + z * c[0]
            new['output_affine']['scale'][j] = float(c[0])
            coefs.append(dict(output=j, kind='final scale', old=float(a0[j]), new=float(c[0])))
        else:
            c, b = ridge_fit(F[cal], T[:, j], ridge)
            pred[:, j] = b + F @ c
            for m, ck in zip(ms, c):
                s_new = float(ck / a0[j]) if a0[j] != 0 else float(ck)
                for r in new['rnpus']:
                    if (r['layer'], r['input'], r['output'], r['rnpu']) == (m['layer'], m['input'], m['output'], m['rnpu']):
                        r['output_scale'] = s_new
                coefs.append(dict(output=j, kind='RNPU %d->%d #%d' % (m['input'], m['output'], m['rnpu']),
                                  old=float(m['output_scale']), new=s_new))
            if a0[j] == 0:
                new['output_affine']['scale'][j] = 1.0
        new['output_affine']['bias'][j] = float(b)
        coefs.append(dict(output=j, kind='final bias', old=float(hw['output_affine']['bias'][j]), new=float(b)))
    new['recalibration'] = dict(mode=mode, ridge=ridge, n_points=int(cal.sum()))
    return pred, new, coefs


def metrics(pred, y, task):
    return task_metrics(pred, y, task)


def run(config_path=CONFIG_PATH):
    config_path = find_config(config_path, __file__)
    cfg = load_yaml(config_path)
    rng = np.random.default_rng(int(cfg.get('seed', 0)))

    ck = torch.load(cfg['kan'], map_location='cpu')
    model = load_kan(cfg['kan'], device='cpu')
    hw = model.hardware_parameters()
    meta = model.surrogate.meta
    X, y, task = task_points(ck['task'], cfg.get('points', 'test'), cfg.get('n_grid', 100), cfg.get('max_points'), rng)
    rc = cfg.get('recalibration') or {}
    do_rc = bool(rc.get('enabled', False))
    if do_rc:
        rc_mode = rc.get('mode', 'last_layer')
        assert rc_mode in ('last_layer', 'affine'), "recalibration.mode must be last_layer or affine"
        Xc, yc, _ = task_points(ck['task'], rc.get('points', 'train'), cfg.get('n_grid', 100), rc.get('max_points', 200), rng)
        if yc is None:
            sys.exit("recalibration.points must be train, test or all (targets are needed)")
    else:
        Xc, yc = X[:0], None
    n_e = len(X)
    X_all = np.concatenate([X, Xc]).astype(np.float32)
    cal = np.r_[np.zeros(n_e, bool), np.ones(len(Xc), bool)]

    # devices: the first one from device_config, others (RNPUs replaced by akan/replace_rnpu.py) from device_configs
    dev_files = {model.device_labels[0]: cfg['device_config']}
    dev_files.update(cfg.get('device_configs') or {})
    reuse = cfg.get('reuse_measurements') or {}
    reuse_devs = set(reuse.get('devices') or []) if reuse.get('hardware_results') else set()
    used = sorted({r['device'] for r in hw['rnpus']})
    missing = [d for d in used if d not in dev_files and d not in reuse_devs]
    if missing:
        sys.exit(f"no device config for {missing}: give them in device_configs (label: brainspy config file), or "
                 f"reuse their measurements (reuse_measurements)")
    setups = {}
    for lab in used:
        if lab in reuse_devs and lab not in dev_files:
            continue
        dc_ = load_configs(dev_files[lab])
        dv_ = dc_['devices'][0]
        st_ = dc_['driver']['instruments_setup']
        setups[lab] = dict(cfg=dc_, act_no=len(st_[dv_]['activation_channels']),
                           v_ranges=np.asarray(st_[dv_]['activation_voltage_ranges'], float),
                           act_freq=float(st_['activation_sampling_frequency']),
                           read_freq=float(st_['readout_sampling_frequency']))
    first = setups[next(iter(setups))] if setups else None
    if first is None:
        sys.exit("nothing to measure: every RNPU's device is in reuse_measurements.devices")
    v_ranges = first['v_ranges']
    act_freq, read_freq = first['act_freq'], first['read_freq']
    for lab, st_ in setups.items():
        assert (st_['act_freq'], st_['read_freq']) == (act_freq, read_freq), \
            f"device {lab}: sampling frequencies differ from the other devices"
    prev = None
    if reuse_devs:
        prev = np.load(reuse['hardware_results'], allow_pickle=False)
        print(f"Reusing the measurements of devices {sorted(reuse_devs)} from {reuse['hardware_results']}")
    prot, prot_src = collection_protocol(meta, cfg.get('protocol_override'))
    p = dict(level_points=int(round(prot['level_ms'] * 1e-3 * act_freq)), slope_len=int(prot['slope_len']),
             slope_controls=int(prot['slope_controls']), wait_points=int(round(prot['wait_ms'] * 1e-3 * act_freq)),
             read_window_ms=list(prot['read_window_ms']), read_freq=read_freq, read_ratio=int(round(read_freq / act_freq)),
             output_col=int(cfg.get('output_col', -1)), max_points_per_call=int(cfg.get('max_points_per_call', 200)),
             pause_s=float(cfg.get('pause_s', 0.2)), point_order=str(cfg.get('point_order', 'random')).lower())
    assert p['point_order'] in ('random', 'sorted', 'sorted_desc'), "point_order must be random, sorted or sorted_desc"

    # safety: every voltage the KAN can apply must be inside the activation ranges of the RNPU's device
    for r in hw['rnpus']:
        if r['device'] not in setups:
            continue
        v_ranges = setups[r['device']]['v_ranges']
        d = r['input_electrode']
        for v in (r['input_voltage_at_u_minus1'], r['input_voltage_at_u_plus1']):
            assert v_ranges[d, 0] - 1e-9 <= v <= v_ranges[d, 1] + 1e-9, f"input voltage {v} outside range of electrode {d}"
        for e, v in r['control_voltages'].items():
            assert v_ranges[int(e), 0] - 1e-9 <= v <= v_ranges[int(e), 1] + 1e-9, f"control {v} outside range of electrode {e}"

    # a set folder gets the date and time appended, so every run has its own folder: <dir>_<date_time>
    base = cfg.get('output_dir')
    out_dir = make_out_dir(base, None) if base else make_out_dir(
        os.path.join(os.path.dirname(os.path.abspath(cfg['kan'])), 'hardware'), None)
    save_config(cfg, out_dir)      # config.yaml: the settings of this run
    n_r, n_p = len(hw['rnpus']), len(X_all)
    n_calls = int(np.ceil(n_p / p['max_points_per_call']))
    t_call = (n_calls * (2 * p['slope_controls'] + p['wait_points'] + 2 * p['level_points'])
              + 2 * n_p * p['level_points']) / act_freq + n_calls * p['pause_s']
    print(f"KAN {hw['layers']}, {n_r} RNPUs, {n_e} evaluation points ({cfg.get('points', 'test')})"
          + (f" + {len(Xc)} calibration points ({rc.get('points', 'train')})" if do_rc else '')
          + f", protocol from {prot_src}, point order {p['point_order']}\n"
          f"~{n_r * t_call / 60:.1f} min of measurement plus driver overhead. Output: {out_dir}")

    # layer by layer
    xn = 2 * (X_all - np.array(hw['input_normalization']['x_min'])) / \
        np.maximum(np.array(hw['input_normalization']['x_max']) - np.array(hw['input_normalization']['x_min']), 1e-12) - 1
    u = np.clip(xn, -1, 1)
    gc = str(cfg.get('gain_correction', 'none')).lower()
    gc = 'none' if gc in ('false', 'null') else gc
    assert gc in ('none', 'gain', 'gain_offset'), "gain_correction must be none, gain or gain_offset"
    min_span = float(cfg.get('gain_correction_min_span_nA', 1.0))
    measured = []                                   # per RNPU: dict with voltages and currents
    t0, done = time.time(), 0
    for l, (d_in, d_out) in enumerate(zip(hw['layers'][:-1], hw['layers'][1:])):
        z = np.zeros((n_p, d_out))
        z_raw = np.zeros((n_p, d_out))
        for r in [r for r in hw['rnpus'] if r['layer'] == l]:
            va, vb = r['input_voltage_at_u_minus1'], r['input_voltage_at_u_plus1']
            v = va + (vb - va) * (u[:, r['input']] + 1) / 2
            ctrl = {int(e): float(c) for e, c in r['control_voltages'].items()}
            d = r['input_electrode']
            x_dummy = float(va + 0.75 * (vb - va))
            if r['device'] in reuse_devs:
                I_x, I_b, I_a = reused_currents(prev, r, v, u[:, r['input']])
                rank = np.full(len(v), -1, np.int64)
            else:
                st_ = setups[r['device']]
                I_x, I_b, I_a, rank = measure_rnpu(st_['cfg']['driver'], st_['act_no'], d, ctrl, v, p, x_dummy, rng,
                                                   key=u[:, r['input']])
            # gain correction: bring the measured currents back to the surrogate's scale before they are used,
            # fitted on all points of this RNPU against the surrogate at the same voltages (no targets involved)
            I_sim, I0_sim = surrogate_currents(model, r, v)
            g, o = correction_fit(I_sim, I_x, gc, min_span)
            rel = hw['output_mode'] == 'relative_0V'
            I_raw = I_x - 0.5 * (I_b + I_a) if rel else I_x
            I = (I_x - 0.5 * (I_b + I_a)) / g if rel else (I_x - o) / g
            z[:, r['output']] += r['output_scale'] * I
            z_raw[:, r['output']] += r['output_scale'] * I_raw
            measured.append(dict(r, v_in=v, I_x=I_x, I0_before=I_b, I0_after=I_a, I_used=I, I_used_raw=I_raw,
                                 corr_gain=g, corr_offset=o, I_sim=I_sim, I0_sim=I0_sim, u_in=u[:, r['input']].copy(),
                                 rank=rank))
            done += 1
            el = time.time() - t0
            print(f"layer {l} RNPU {done}/{n_r} (in {r['input']} -> out {r['output']}, #{r['rnpu']}, {r['device']}, "
                  f"input electrode {d}) {'reused' if r['device'] in reuse_devs else 'done'}, "
                  f"~{el / done * (n_r - done) / 60:.1f} min left")
        u = np.clip(z, -1, 1) if l < len(hw['layers']) - 2 else z
    pred_hw_all = np.array(hw['output_affine']['scale']) * u + np.array(hw['output_affine']['bias'])
    pred_hw = pred_hw_all[:n_e]
    # without correction: exact only for a single RNPU layer (with hidden layers the next layer's voltages would differ)
    pred_raw = None
    if gc != 'none' and len(hw['layers']) == 2:
        pred_raw = (np.array(hw['output_affine']['scale']) * z_raw + np.array(hw['output_affine']['bias']))[:n_e]

    # simulation of the same points, and surrogate vs measured current for every RNPU
    with torch.no_grad():
        pred_sim_all = model(torch.tensor(X_all, dtype=torch.float32)).numpy()
        pred_sim = pred_sim_all[:n_e]
        sur_err = []
        for m in measured:
            I_sim, I0_sim = m['I_sim'], m['I0_sim']
            I0_meas = 0.5 * (m['I0_before'] + m['I0_after'])
            I_corr = (m['I_x'] - m['corr_offset']) / m['corr_gain']
            gain, off = np.polyfit(I_sim, m['I_x'], 1) if np.ptp(I_sim) > 0 else (np.nan, np.nan)
            sur_err.append(dict(layer=m['layer'], output=m['output'], input=m['input'], rnpu=m['rnpu'],
                                device=m['device'], reused=m['device'] in reuse_devs,
                                electrode=m['input_electrode'], rms_I=float(np.sqrt(np.mean(m['I_x'] ** 2))),
                                rmse=float(np.sqrt(np.mean((m['I_x'] - I_sim) ** 2))),
                                rmse_0V=float(np.sqrt(np.mean((I0_meas - I0_sim) ** 2))), gain=float(gain), offset=float(off),
                                corr_gain=m['corr_gain'], corr_offset=m['corr_offset'],
                                rmse_corrected=float(np.sqrt(np.mean((I_corr - I_sim) ** 2)))))

    res = dict(hardware=metrics(pred_hw, y, task), simulation=metrics(pred_sim, y, task),
               hardware_vs_simulation=float(np.sqrt(np.mean((pred_hw - pred_sim) ** 2))), gain_correction=gc)
    if pred_raw is not None:
        res['hardware_uncorrected'] = metrics(pred_raw, y, task)
    if task == 'classification':
        res['hardware_vs_simulation_agreement'] = float(np.mean(predict_class(pred_hw) == predict_class(pred_sim)))

    # least-squares recalibration of the last layer on the calibration points
    pred_rc, rc_info = None, None
    if do_rc:
        ridge = float(rc.get('ridge', 1e-4))
        pred_rc_all, hw_rc, coefs = recalibrate(measured, hw, cal, yc, task, rc_mode, ridge)
        pred_rc = pred_rc_all[:n_e]
        res['hardware_recalibrated'] = metrics(pred_rc, y, task)
        rc_info = dict(mode=rc_mode, ridge=ridge, points=rc.get('points', 'train'), n=int(cal.sum()), coefs=coefs,
                       overlap=any(cfg.get('points', 'test') in (s, 'all') and rc.get('points', 'train') in (s, 'all')
                                   for s in ('train', 'test')),
                       cal_before=metrics(pred_hw_all[cal], yc, task), cal_after=metrics(pred_rc_all[cal], yc, task),
                       cal_sim=metrics(pred_sim_all[cal], yc, task))
        with open(os.path.join(out_dir, 'hardware_parameters_recalibrated.json'), 'w', encoding='utf-8') as fh:
            json.dump(hw_rc, fh, indent=1, default=float)

    np.savez_compressed(os.path.join(out_dir, 'hardware_results.npz'), X=X, y=(y if y is not None else np.array([])),
                        pred_hardware=pred_hw, pred_simulation=pred_sim, gain_correction=gc,
                        pred_hardware_uncorrected=(pred_raw if pred_raw is not None else np.array([])),
                        correction_gain=np.array([m['corr_gain'] for m in measured]),
                        correction_offset=np.array([m['corr_offset'] for m in measured]),
                        I_used_uncorrected=np.array([m['I_used_raw'] for m in measured]),
                        pred_hardware_recalibrated=(pred_rc if pred_rc is not None else np.array([])),
                        X_calibration=Xc, y_calibration=(yc if yc is not None else np.array([])),
                        point_is_calibration=cal,   # columns of the rnpu arrays below: evaluation points, then calibration
                        rnpu_layer=np.array([m['layer'] for m in measured]),
                        rnpu_output=np.array([m['output'] for m in measured]),
                        rnpu_input=np.array([m['input'] for m in measured]),
                        rnpu_index=np.array([m['rnpu'] for m in measured]),
                        rnpu_device=np.array([m['device'] for m in measured]),
                        measurement_rank=np.array([m['rank'] for m in measured]),   # time order per RNPU (-1: reused)
                        output_affine_scale=np.array(hw['output_affine']['scale'], float),
                        rnpu_input_electrode=np.array([m['input_electrode'] for m in measured]),
                        v_in=np.array([m['v_in'] for m in measured]), I_x=np.array([m['I_x'] for m in measured]),
                        I0_before=np.array([m['I0_before'] for m in measured]),
                        I0_after=np.array([m['I0_after'] for m in measured]),
                        I_surrogate=np.array([m['I_sim'] for m in measured]),
                        u_in=np.array([m['u_in'] for m in measured]),          # KAN input u seen by each RNPU
                        I_used=np.array([m['I_used'] for m in measured]),      # current used by the KAN (output_mode)
                        contribution=np.array([m['output_scale'] * m['I_used'] for m in measured]),
                        rnpu_scale=np.array([m['output_scale'] for m in measured]),
                        rnpu_v_at_u_minus1=np.array([m['input_voltage_at_u_minus1'] for m in measured]),
                        rnpu_v_at_u_plus1=np.array([m['input_voltage_at_u_plus1'] for m in measured]),
                        rnpu_controls=np.array([[m['control_voltages'].get(str(e), np.nan) for e in hw['electrodes']]
                                                for m in measured]),            # NaN = input electrode
                        electrodes=np.array(hw['electrodes']),
                        I0_surrogate=np.array([m['I0_sim'] for m in measured]))
    write_report(out_dir, cfg, config_path, hw, task, res, sur_err, prot, prot_src, n_e, time.time() - t0, rc_info)
    # results.json: same layout as the trainings; split = the measured point set
    split = cfg.get('points', 'test')
    conds = {c: res[c] for c in ('hardware', 'hardware_uncorrected', 'hardware_recalibrated', 'simulation')
             if res.get(c)}
    arch = dict(layers=hw['layers'], hidden=hw['layers'][1:-1], edge_size=hw['edge_size'], n_rnpus=len(hw['rnpus']),
                input_mapping=hw.get('input_mapping', {}).get('type', 'endpoints'), output_mode=hw['output_mode'],
                electrodes=hw['electrodes'])
    ds = dict(ck.get('dataset') or {}, measured_points=split, n_measured=int(n_e),
              n_calibration=int(cal.sum()) if do_rc else 0)
    write_results_json(
        out_dir, 'akan_hardware', task, arch, kan_parameter_count(model), ds, {split: conds}, config=cfg,
        kan=os.path.abspath(cfg['kan']), gain_correction=gc,
        hardware_vs_simulation=dict(rms_output_difference=res['hardware_vs_simulation'],
                                    same_class_fraction=res.get('hardware_vs_simulation_agreement')),
        recalibration=(None if not rc_info else dict(mode=rc_info['mode'], ridge=rc_info['ridge'],
                                                    points=rc_info['points'], n=rc_info['n'],
                                                    overlaps_evaluation=rc_info['overlap'],
                                                    calibration_before=rc_info['cal_before'],
                                                    calibration_after=rc_info['cal_after'],
                                                    calibration_simulation=rc_info['cal_sim'])),
        protocol=dict(prot, source=prot_src), per_rnpu=sur_err, measurement_minutes=(time.time() - t0) / 60)
    make_plots(out_dir, X, y, pred_hw, pred_sim, measured, task, pred_rc, pred_raw, gc)
    print(f"Hardware: {res['hardware']}  simulation: {res['simulation']}"
          + (f"  hardware recalibrated: {res['hardware_recalibrated']}" if do_rc else '') + f"\nSaved to {out_dir}")
    return out_dir


def write_report(out_dir, cfg, config_path, hw, task, res, sur_err, prot, prot_src, n_p, t_total, rc_info=None):
    L = ["# RNPU-KAN on hardware\n",
         f"{datetime.now():%Y-%m-%d %H:%M}, from `{os.path.basename(config_path)}`. KAN `{cfg['kan']}` "
         f"({hw['layers']}, {len(hw['rnpus'])} RNPUs, output mode {hw['output_mode']}), {n_p} points "
         f"({cfg.get('points', 'test')}), {t_total / 60:.1f} min.\n",
         f"Protocol (from {prot_src}): level {prot['level_ms']} ms, read {prot['read_window_ms'][0]}–"
         f"{prot['read_window_ms'][1]} ms, wait {prot['wait_ms']} ms, return to zero.\n",
         "## Result\n"]
    keys = ['rmse', 'r2'] if task == 'regression' else CLS_METRICS
    if res['hardware']:
        L += ["| | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        gc = res.get('gain_correction', 'none')
        labels = dict(hardware='hardware' + ('' if gc == 'none' else f' ({gc} correction)'),
                      hardware_uncorrected='hardware, no correction',
                      hardware_recalibrated='hardware' + ('' if gc == 'none' else ' corrected') + ' + recalibrated',
                      simulation='simulation')
        for name in ('hardware_uncorrected', 'hardware', 'hardware_recalibrated', 'simulation'):
            if res.get(name):
                L.append(f"| {labels[name]} | " + " | ".join(f"{res[name][k]:.4f}" for k in keys) + " |")
    L.append(f"\nHardware vs simulation, RMS difference of the outputs: {res['hardware_vs_simulation']:.4f}"
             + (f"; same predicted class for {100 * res['hardware_vs_simulation_agreement']:.1f} % of the points"
                if 'hardware_vs_simulation_agreement' in res else '') + ".\n")
    gc = res.get('gain_correction', 'none')
    if gc != 'none':
        L += ["## Gain correction\n",
              f"Mode {gc}: right after each RNPU was measured, its currents were fitted against the surrogate at the "
              "same voltages (measured ≈ gain · surrogate + offset, all its points, no targets) and converted back with "
              "(I − offset) / gain before being summed and passed to the next layer. This removes gain/offset drift "
              "of the device since the surrogate data, in every layer; shape errors remain. RNPUs whose surrogate "
              "current varies less than the minimum span, or with an implausible gain, get an offset only."
              + ("" if 'hardware_uncorrected' in res else " With hidden layers the uncorrected result cannot be "
                 "computed from the same run (the next layer's inputs would differ): compare with a run with "
                 "gain_correction: none.") + "\n",
              "| layer | in→out | # | applied gain | applied offset [nA] | RMSE vs surrogate before → after [nA] |",
              "|---|---|---|---|---|---|"]
        for e in sur_err:
            L.append(f"| {e['layer']} | {e['input']}→{e['output']} | {e['rnpu']} | {e['corr_gain']:.4f} | "
                     f"{e['corr_offset']:+.4f} | {e['rmse']:.4f} → {e['rmse_corrected']:.4f} |")
        L.append("")
    if rc_info:
        L += ["## Recalibration\n",
              f"Least squares ({rc_info['mode']}, ridge {rc_info['ridge']:g}) on {rc_info['n']} calibration points "
              f"({rc_info['points']}), measured in the same calls; the table above scores it on the evaluation points"
              + (" — **the evaluation and calibration point sets overlap, so the recalibrated score is optimistic**"
                 if rc_info['overlap'] else ", which were not used in the fit") + ".\n",
              "On the calibration points: hardware " + ", ".join(f"{k} {v:.4f}" for k, v in rc_info['cal_before'].items())
              + " → recalibrated " + ", ".join(f"{k} {v:.4f}" for k, v in rc_info['cal_after'].items())
              + " (simulation " + ", ".join(f"{k} {v:.4f}" for k, v in rc_info['cal_sim'].items()) + ").\n",
              "| output | parameter | trained | recalibrated | ratio |", "|---|---|---|---|---|"]
        for c in rc_info['coefs']:
            ratio = f"{c['new'] / c['old']:.3f}" if c['old'] != 0 and c['kind'] != 'final bias' else ''
            L.append(f"| {c['output']} | {c['kind']} | {c['old']:.5g} | {c['new']:.5g} | {ratio} |")
        L.append("\nA common ratio for all RNPU scales ≈ 1/gain of the table below means the device mostly changed "
                 "its gain (drift); very different ratios mean the fit is compensating for shape errors of the "
                 "surrogate. If the recalibrated result is much better than the hardware result, the trained "
                 "voltages are still good and only the readout mapping was off. Parameters: "
                 "`hardware_parameters_recalibrated.json` (the hidden layers and all voltages are unchanged).\n")
    L += ["## Measured currents vs surrogate, per RNPU\n",
          "Same voltages, measured current vs surrogate prediction. gain/offset = linear fit measured ≈ gain · "
          "surrogate + offset: a gain different from 1 for all RNPUs points to device drift since the surrogate data "
          "were taken; large errors for single RNPUs point to configurations the surrogate describes poorly.\n",
          "| layer | in→out | # | device | input el. | rms current [nA] | RMSE I(V) [nA] | RMSE I(0 V) [nA] | gain | "
          "offset [nA] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for e in sur_err:
        dev = e.get('device', '') + (' (reused)' if e.get('reused') else '')
        L.append(f"| {e['layer']} | {e['input']}→{e['output']} | {e['rnpu']} | {dev} | {e['electrode']} | {e['rms_I']:.3f} | "
                 f"{e['rmse']:.4f} | {e['rmse_0V']:.4f} | {e['gain']:.4f} | {e['offset']:+.4f} |")
    g = np.array([e['gain'] for e in sur_err])
    if len(g) and np.all(np.isfinite(g)):
        L.append(f"\nMedian gain {np.median(g):.4f} (range {g.min():.4f}–{g.max():.4f}).")
    with open(os.path.join(out_dir, 'hardware_report.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")


def make_plots(out_dir, X, y, pred_hw, pred_sim, measured, task, pred_rc=None, pred_raw=None, gc='none'):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    if task == 'regression' and X.shape[1] == 1:
        o = np.argsort(X[:, 0])
        if y is not None:
            ax[0].plot(X[o, 0], y[o], '.', ms=3, color='0.6', label='target')
        ax[0].plot(X[o, 0], pred_sim[o, 0], 'C0-', label='simulation')
        if pred_raw is not None:
            ax[0].plot(X[o, 0], pred_raw[o, 0], '.-', color='C1', ms=2, lw=0.6, label='hardware, no correction')
        ax[0].plot(X[o, 0], pred_hw[o, 0], 'C3.-', ms=3, lw=0.8,
                   label='hardware' + ('' if gc == 'none' else ' (corrected)'))
        if pred_rc is not None:
            ax[0].plot(X[o, 0], pred_rc[o, 0], 'C2.-', ms=3, lw=0.8, label='hardware recalibrated')
        ax[0].set_xlabel('x'); ax[0].set_ylabel('y'); ax[0].legend()
    elif task == 'regression':
        if y is not None:
            if pred_raw is not None:
                ax[0].plot(y, pred_raw[:, 0], '.', color='C1', ms=2, label='hardware, no correction')
            ax[0].plot(y, pred_hw[:, 0], 'C3.', ms=3, label='hardware' + ('' if gc == 'none' else ' (corrected)'))
            ax[0].plot(y, pred_sim[:, 0], 'C0.', ms=3, label='simulation')
            if pred_rc is not None:
                ax[0].plot(y, pred_rc[:, 0], 'C2.', ms=3, label='hardware recalibrated')
            lim = [y.min(), y.max()]
            ax[0].plot(lim, lim, 'k-', lw=0.8)
            ax[0].set_xlabel('target'); ax[0].legend()
    else:
        ok = predict_class(pred_hw) == y if y is not None else np.ones(len(X), bool)
        if X.shape[1] == 2:
            from common.plotting import CLASS_COLORS
            cls = predict_class(pred_hw)
            for c in np.unique(cls[ok]):
                k = ok & (cls == c)
                ax[0].scatter(X[k, 0], X[k, 1], s=26, color=CLASS_COLORS[c % len(CLASS_COLORS)], edgecolors='k',
                              linewidths=0.7, label=f'correct, class {c}')
            ax[0].scatter(X[~ok, 0], X[~ok, 1], marker='x', c='k', s=30, linewidths=1.2, label='wrong (hardware)')
            ax[0].legend()
        ax[0].set_title('Hardware classification' + (
            '' if y is None else ': accuracy %.3f' % np.mean(predict_class(pred_hw) == y)
            + ('' if pred_rc is None else ', recalibrated %.3f' % np.mean(predict_class(pred_rc) == y))))
    ax[0].set_title(ax[0].get_title() or 'KAN output')
    for m in measured:
        ax[1].plot(m['I_sim'], m['I_x'], '.', ms=2)
    allI = np.concatenate([np.r_[m['I_sim'], m['I_x']] for m in measured])
    ax[1].plot([allI.min(), allI.max()], [allI.min(), allI.max()], 'k-', lw=0.8)
    ax[1].set_xlabel('surrogate current [nA]'); ax[1].set_ylabel('measured current [nA]')
    ax[1].set_title('Every RNPU: measured vs surrogate')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'hardware_inference.png'), dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    run(CONFIG_PATH)
