"""
Transfer curves of the RNPU: for a few control configurations, sweep one input electrode and measure the current.
For the device figure (nonlinear shapes) and, with repeats, for the noise figure (plot_noise.py).

Run this file (e.g. the Run button in VS Code); the settings are in __main__ below.

Protocol: exactly the one of the surrogate data collection and the KAN inference (surrogate/surrogate_data_collection.py):
controls ramp up, wait, dummy point, then x1, 0 V, x2, 0 V, ... (return to zero), every level `level_ms` long and read
`read_window_ms` after its edge; only averaged readings are saved. Every input value can be measured n_repeats times
(in random order within the curve), which gives the noise of every point.

Configurations per input electrode:
  control_sampling 'grid'    1 control: n_curves values evenly over its range; 2 controls: a grid of
                             ~sqrt(n_curves) x sqrt(n_curves) values
  control_sampling 'random'  n_curves Sobol points over all controls (better for 3+ controls)
  control_sampling 'auto'    grid for 1-2 controls, random otherwise

Saved in results/transfer_curves/<date_time>/: transfer_curves.npz (the same format as surrogate_data.npz, so
plot_transfer_curves.py and plot_noise.py read both), points.csv, summary.md, reproducibility/configs_transfer.yaml,
transfer_curves.png (quick look).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from brainspy.utils.io import load_configs, save_configs

from surrogate.surrogate_data_collection import (sample_unit, run_sequence, config_noise, save_npz, append_csv,
                                                 write_summary, init_dirs)


def control_plan(lo, hi, controls, n_curves, sampling, seed):
    """Control values (n, len(controls)) for one input electrode."""
    d = len(controls)
    if sampling == 'auto':
        sampling = 'grid' if d <= 2 else 'random'
    if d == 0:
        return np.zeros((1, 0))
    if sampling == 'grid':
        if d == 1:
            u = np.linspace(0, 1, n_curves)[:, None]
        elif d == 2:
            k = max(2, int(round(np.sqrt(n_curves))))
            g = np.linspace(0, 1, k)
            u = np.array([[a, b] for a in g for b in g])
        else:
            raise SystemExit("control_sampling 'grid' is for 1 or 2 controls; use 'random'")
    else:
        u = sample_unit(n_curves, d, 'sobol', seed)
    return lo[controls] + u * (hi[controls] - lo[controls])


if __name__ == '__main__':
    configs = load_configs('configs/B1_22_dev2_NNwS.yaml')

    input_electrodes = [1]          # electrodes to sweep as input, one set of curves each (None = all)
    n_curves = 10                   # configurations (curves) per input electrode
    control_sampling = 'auto'       # 'auto', 'grid' or 'random'
    n_points = 81                   # input values per curve, evenly spaced over the input range
    n_repeats = 3                   # every input value measured this many times (noise of every point)
    voltage_ranges = None           # {electrode: [min, max]} to narrow the activation ranges; None = full ranges
    seed = 0

    # Timing: as in the surrogate data collection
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
    p = dict(act_no=act_no, level_points=int(round(level_ms * 1e-3 * act_freq)), slope_len=slope_len,
             slope_controls=slope_controls, act_freq=act_freq, read_freq=read_freq,
             read_ratio=int(round(read_freq / act_freq)), read_window_ms=read_window_ms, output_col=output_col,
             level_ms=level_ms)
    wait_points = int(round(wait_ms * 1e-3 * act_freq))
    rng = np.random.default_rng(seed)
    inputs = electrodes if input_electrodes is None else [int(e) for e in input_electrodes]

    plan, base_by_id = [], {}
    for s in inputs:
        assert lo[s] <= 0 <= hi[s], f"return to zero needs 0 V inside the range of electrode {s}"
        ctrl = [j for j in electrodes if j != s]
        for c in control_plan(lo, hi, ctrl, n_curves, control_sampling, seed + s):
            b = np.zeros(act_no)
            b[ctrl] = c
            cid = len(plan)
            base_by_id[cid] = b
            plan.append((cid, s))
    n_lv = 2 * n_points * n_repeats + 2
    t_one = (2 * slope_controls + wait_points + n_lv * p['level_points']) / act_freq
    main_dir, rep_dir = init_dirs('transfer_curves', 'results/transfer_curves')
    print(f"{len(plan)} curves ({len(inputs)} input electrode(s) x {n_curves}), {n_points} points x {n_repeats} repeats, "
          f"~{t_one:.1f} s each, ~{len(plan) * (t_one + pause_s) / 60:.0f} min. Saving to {main_dir}")
    save_configs({'configs_device': {'device': device, 'activation_voltage_ranges': v_ranges.tolist(),
                                     'activation_sampling_frequency': act_freq, 'readout_sampling_frequency': read_freq,
                                     'electrodes': electrodes},
                  'protocol': {'level_ms': level_ms, 'read_window_ms': list(read_window_ms), 'slope_len': slope_len,
                               'wait_ms': wait_ms, 'slope_controls': slope_controls, 'return_to_zero': True},
                  'plan': {'input_electrodes': inputs, 'n_curves': n_curves, 'control_sampling': control_sampling,
                           'n_points': n_points, 'n_repeats': n_repeats, 'voltage_ranges': np.c_[lo, hi].tolist(),
                           'seed': seed}},
                 os.path.join(rep_dir, 'configs_transfer.yaml'))

    npz_path = os.path.join(main_dir, 'transfer_curves.npz')
    csv_path = os.path.join(main_dir, 'points.csv')
    rows_all, levels_all, t0 = [], [], time.time()
    for k, (cid, s) in enumerate(plan):
        base = base_by_id[cid]
        xs = np.repeat(np.linspace(lo[s], hi[s], n_points), n_repeats)
        groups = np.repeat(np.arange(n_points), n_repeats) if n_repeats > 1 else -np.ones(len(xs), int)
        order = rng.permutation(len(xs))
        xs, groups = xs[order], groups[order]
        V = np.tile(base, (len(xs), 1))
        V[:, s] = xs
        dummy = base.copy()
        dummy[s] = lo[s] + 0.75 * (hi[s] - lo[s])
        rows, lv = run_sequence(configs['driver'], base, V, groups, s, True, dummy, p, wait_points, cid, False, t0)
        rows_all += rows
        levels_all.append(lv)
        append_csv(csv_path, rows, electrodes)
        save_npz(npz_path, rows_all, levels_all, electrodes, 'transfer_curves', base_by_id, config_noise(rows_all))
        others = [j for j in electrodes if j != s]
        el = time.time() - t0
        print(f"{k + 1}/{len(plan)} input el{s}, controls {np.round(base[others], 3).tolist()} done, "
              f"~{el / (k + 1) * (len(plan) - k - 1) / 60:.1f} min left")
        time.sleep(pause_s)

    noise = config_noise(rows_all)
    save_npz(npz_path, rows_all, levels_all, electrodes, 'transfer_curves', base_by_id, noise)
    write_summary(os.path.join(main_dir, 'summary.md'), rows_all, noise, p, 'transfer_curves', len(plan),
                  time.time() - t0)
    try:
        from measurements.plot_transfer_curves import plot_file
        plot_file(npz_path, os.path.join(main_dir, 'transfer_curves'), n_curves=None)
    except Exception as e:                       # the quick look must never lose a measurement
        print(f"quick-look plot failed: {e}")
    print(f"Finished: {npz_path}")
