"""
Inference waveforms of the RNPU: for a few control configurations, step one electrode through a few input levels
with exactly the protocol of the KAN hardware inference, and keep the complete raw traces (every sample of every
electrode and of the output current, no averaging). For the protocol figure (voltages and current vs time) and the
transfer curves of the same measurement (plot_inference_waveforms.py makes both).

Run this file (e.g. the Run button in VS Code); the settings are in __main__ below.

Protocol per configuration (one driver call, the same as surrogate/surrogate_data_collection.py and
akan/akan_hardware_inference.py):
    controls ramp up -> wait (controls held, input at 0 V) -> dummy level -> 0 V -> x1 -> 0 V -> x2 -> 0 V ... -> ramp down
  every level lasts level_ms; the averaged current of a level is read read_window_ms after its edge (the transfer
  curves); the raw traces are saved as they are.

Configurations of the controls:
  control_values = None      control_sampling 'grid' (1 control: n_curves values over its range; 2 controls: a grid of
                             ~sqrt(n_curves) x sqrt(n_curves)), 'random' (Sobol) or 'auto' (grid for 1-2 controls)
  control_values = {e: [..]} explicit values per control electrode (all combinations): a coarse sweep over the full
                             range, or a fine sweep over a small range
  fixed_controls = {e: v}    electrodes held at a fixed voltage in every configuration (not swept, not sampled)

Saved in results/inference_waveforms/<date_time>/:
  raw/config_<k>.npz     activation (samples x electrodes, at the activation rate), readout (samples x outputs, at the
                         readout rate), level_starts, levels (the voltage vector of every level)
  transfer_curves.npz    the averaged readings in the format of the surrogate data (plot_transfer_curves.py reads it)
  protocol.json          timing and electrodes, for plotting without the device configs
  points.csv, reproducibility/configs_inference_waveforms.yaml, and the figures of plot_inference_waveforms.py
"""
import os
import sys
import json
import time
import itertools

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from brainspy.utils.io import load_configs, save_configs

from surrogate.surrogate_data_collection import (sample_unit, run_sequence, config_noise, save_npz, append_csv,
                                                 init_dirs)


def control_configs(lo, hi, controls, n_curves, sampling, seed, control_values, fixed):
    """Control voltages (n, len(controls)) for one input electrode."""
    free = [c for c in controls if c not in fixed]
    if control_values:
        vals = [list(control_values.get(c, [0.5 * (lo[c] + hi[c])])) for c in free]
        for c, v in zip(free, vals):
            assert all(lo[c] <= x <= hi[c] for x in v), f"control_values of electrode {c} outside its range"
        U = np.array(list(itertools.product(*vals))) if free else np.zeros((1, 0))
    else:
        d = len(free)
        if sampling == 'auto':
            sampling = 'grid' if d <= 2 else 'random'
        if d == 0:
            U = np.zeros((1, 0))
        elif sampling == 'grid':
            if d == 1:
                g = np.linspace(0, 1, n_curves)[:, None]
            elif d == 2:
                k = max(2, int(round(np.sqrt(n_curves))))
                g = np.array([[a, b] for a in np.linspace(0, 1, k) for b in np.linspace(0, 1, k)])
            else:
                raise SystemExit("control_sampling 'grid' is for 1 or 2 free controls; use 'random' or control_values")
            U = lo[free] + g * (hi[free] - lo[free])
        else:
            U = lo[free] + sample_unit(n_curves, d, 'sobol', seed) * (hi[free] - lo[free])
    out = np.zeros((len(U), len(controls)))
    for k, c in enumerate(controls):
        out[:, k] = fixed[c] if c in fixed else U[:, free.index(c)]
    return out


if __name__ == '__main__':
    configs = load_configs('configs/B1_22_dev2_NNwS.yaml')

    input_electrode = 2             # the electrode stepped as the input
    n_levels = 11                   # input levels, evenly spaced over the input range
    input_range = None              # [min, max] of the input levels; None = the electrode's activation range
    input_order = 'ascending'       # 'ascending' (as in a figure) or 'random' (as in the data collection / inference)

    # control configurations (one transfer curve each)
    control_values = None           # e.g. {0: np.linspace(-1.2, 0.8, 9)} (coarse) or {0: np.linspace(-0.2, 0.2, 9)}
    fixed_controls = {}             # e.g. {3: 0.0}: held at this voltage in every configuration
    n_curves = 9                    # without control_values: configurations from control_sampling
    control_sampling = 'auto'       # 'auto', 'grid' or 'random'
    voltage_ranges = None           # {electrode: [min, max]} to narrow the activation ranges; None = full ranges
    seed = 0

    # Timing: the inference / data collection protocol
    level_ms = 15.0
    read_window_ms = (5.0, 15.0)
    slope_len = 5
    wait_ms = 1000.0
    slope_controls = 100
    pause_s = 0.2
    output_col = -1

    # end of settings
    device = configs["devices"][0]
    setup = configs['driver']['instruments_setup']
    v_ranges = np.asarray(setup[device]['activation_voltage_ranges'], float)
    act_no = len(setup[device]['activation_channels'])
    act_freq = float(setup['activation_sampling_frequency'])
    read_freq = float(setup['readout_sampling_frequency'])
    electrodes = list(range(act_no))
    lo, hi = v_ranges[:, 0].copy(), v_ranges[:, 1].copy()
    for e, (a, b) in (voltage_ranges or {}).items():
        assert v_ranges[int(e), 0] <= a < b <= v_ranges[int(e), 1], f"range of electrode {e} outside its activation range"
        lo[int(e)], hi[int(e)] = a, b
    s = int(input_electrode)
    x_lo, x_hi = (input_range if input_range is not None else (lo[s], hi[s]))
    assert lo[s] <= x_lo < x_hi <= hi[s], "input_range outside the input electrode's range"
    assert lo[s] <= 0 <= hi[s], "return to zero needs 0 V inside the range of the input electrode"
    fixed = {int(e): float(v) for e, v in (fixed_controls or {}).items()}
    cvals = {int(e): np.asarray(v, float) for e, v in (control_values or {}).items()}
    p = dict(act_no=act_no, level_points=int(round(level_ms * 1e-3 * act_freq)), slope_len=slope_len,
             slope_controls=slope_controls, act_freq=act_freq, read_freq=read_freq,
             read_ratio=int(round(read_freq / act_freq)), read_window_ms=read_window_ms, output_col=output_col,
             level_ms=level_ms)
    wait_points = int(round(wait_ms * 1e-3 * act_freq))
    rng = np.random.default_rng(seed)

    ctrl = [j for j in electrodes if j != s]
    plan = control_configs(lo, hi, ctrl, n_curves, control_sampling, seed, cvals, fixed)
    xs0 = np.linspace(x_lo, x_hi, n_levels)
    n_lv = 2 * n_levels + 2
    t_one = (2 * slope_controls + wait_points + n_lv * p['level_points']) / act_freq
    main_dir, rep_dir = init_dirs('inference_waveforms', 'results/inference_waveforms')
    raw_dir = os.path.join(main_dir, 'raw')
    os.makedirs(raw_dir, exist_ok=True)
    print(f"{len(plan)} configurations, input electrode {s}, {n_levels} levels in [{x_lo:g}, {x_hi:g}] V, "
          f"~{t_one:.1f} s each, ~{len(plan) * (t_one + pause_s) / 60:.1f} min. Saving to {main_dir}")
    save_configs({'configs_device': {'device': device, 'activation_voltage_ranges': v_ranges.tolist(),
                                     'activation_sampling_frequency': act_freq, 'readout_sampling_frequency': read_freq,
                                     'electrodes': electrodes},
                  'protocol': {'level_ms': level_ms, 'read_window_ms': list(read_window_ms), 'slope_len': slope_len,
                               'wait_ms': wait_ms, 'slope_controls': slope_controls, 'return_to_zero': True},
                  'plan': {'input_electrode': s, 'n_levels': n_levels, 'input_range': [float(x_lo), float(x_hi)],
                           'input_order': input_order, 'control_values': {k: v.tolist() for k, v in cvals.items()},
                           'fixed_controls': fixed, 'n_curves': n_curves, 'control_sampling': control_sampling,
                           'voltage_ranges': np.c_[lo, hi].tolist(), 'seed': seed}},
                 os.path.join(rep_dir, 'configs_inference_waveforms.yaml'))
    with open(os.path.join(main_dir, 'protocol.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(electrodes=electrodes, input_electrode=s, act_freq=act_freq, read_freq=read_freq,
                       level_ms=level_ms, read_window_ms=list(read_window_ms), slope_len=slope_len, wait_ms=wait_ms,
                       slope_controls=slope_controls, output_col=output_col, n_levels=n_levels,
                       input_order=input_order, voltage_ranges=np.c_[lo, hi].tolist(),
                       fixed_controls={str(k): v for k, v in fixed.items()}), fh, indent=1)

    npz_path = os.path.join(main_dir, 'transfer_curves.npz')
    csv_path = os.path.join(main_dir, 'points.csv')
    rows_all, levels_all, base_by_id, t0 = [], [], {}, time.time()
    for cid, c in enumerate(plan):
        base = np.zeros(act_no)
        base[ctrl] = c
        base_by_id[cid] = base
        xs = xs0[rng.permutation(n_levels)] if input_order == 'random' else xs0.copy()
        V = np.tile(base, (len(xs), 1))
        V[:, s] = xs
        dummy = base.copy()
        dummy[s] = lo[s] + 0.75 * (hi[s] - lo[s])
        rows, lv = run_sequence(configs['driver'], base, V, -np.ones(len(xs), int), s, True, dummy, p, wait_points,
                                cid, False, t0, raw_path=os.path.join(raw_dir, f'config_{cid:03d}.npz'))
        rows_all += rows
        levels_all.append(lv)
        append_csv(csv_path, rows, electrodes)
        save_npz(npz_path, rows_all, levels_all, electrodes, 'inference_waveforms', base_by_id, config_noise(rows_all))
        el = time.time() - t0
        print(f"{cid + 1}/{len(plan)} controls {np.round(c, 3).tolist()} done, "
              f"~{el / (cid + 1) * (len(plan) - cid - 1) / 60:.1f} min left")
        time.sleep(pause_s)

    try:
        from measurements.plot_inference_waveforms import plot_folder
        plot_folder(main_dir, out_prefix=os.path.join(main_dir, 'inference_waveforms'))
    except Exception as e:                       # the figure must never lose a measurement
        print(f"plot failed: {e}")
    print(f"Finished: {main_dir}")
