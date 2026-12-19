import os
import time
import numpy as np

from brainspy.utils.io import load_configs, save_configs, create_directory, create_directory_timestamp
from brainspy.utils.manager import get_driver

##############################
# Surrogate-model data collection for an RNPU (2-7 activation electrodes).
#
# Three sampling modes (sampling_mode in __main__):
#
#   'fixed_input'  One electrode (input_idx) is the input in every configuration: the others are controls set from a
#                  Sobol plan, and the input is swept (return-to-zero) inside each configuration. The surrogate is
#                  accurate along the input electrode and interpolates along the controls.
#   'rotate'       Same protocol, but the swept electrode changes from configuration to configuration (balanced over
#                  `swept_electrodes`). No electrode is special: every electrode gets dense sweeps in some
#                  configurations, and the protocol (controls held, one electrode stepping with return to zero) is
#                  exactly the one used in KAN inference.
#   'joint'        Every point is a full voltage vector from one Sobol plan over all electrodes; all electrodes step
#                  together (optionally back to 0 V between points). Uniform coverage and fast, but every reading is
#                  taken 5-15 ms after all electrodes moved, unlike KAN inference (controls held for seconds):
#                  check against a few 'rotate' configurations before relying on it.
#
# Swept modes, per configuration (one driver call):
#   [controls ramp up] [wait] [dummy point, 0 V] [x1, 0 V, x2, 0 V, ..., xM, 0 V] [controls ramp down]
# Joint mode, per call:
#   [wait at 0 V] [dummy vector, 0] [v1, 0, v2, 0, ...] [ramp down]       (without return to zero: v1, v2, ...)
#   - every level lasts `level_ms`; the mean current is read from read_window_ms[0] to read_window_ms[1] after the
#     start of its edge (5-15 ms validated for this device)
#   - value_i = I(x_i) - 0.5 * [I(0 V before) + I(0 V after)] with return to zero (cancels baseline wander)
#   - the dummy point after the wait is measured but not used (first point after a rest differs)
# Reference: fixed voltages measured at the start, every `reference_every` configurations/calls and at the end
#   -> device drift during the collection (used for drift correction in surrogate_training.py).
#
# Saved (only averaged readings):
#   surrogate_data.npz : per point the full voltage vector (points_V, columns = `electrodes`), I_x, baselines, value,
#                        which electrode was swept, time; every level read (levels_*, incl. the 0 V levels) with its
#                        voltage vector; noise information (noise_*)
#   points.csv, summary.md, reproducibility/configs_surrogate.yaml
##############################

FORMAT_VERSION = 2


def sample_unit(n, d, method='sobol', seed=None, start_at=0):
    rng = np.random.default_rng(seed)
    if d == 0:
        return np.zeros((n, 0))
    if method == 'sobol':
        from scipy.stats import qmc
        import warnings
        sob = qmc.Sobol(d, scramble=True, seed=seed)
        if start_at:
            sob.fast_forward(start_at)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return sob.random(n)
    if method == 'lhs':
        u = np.empty((n, d))
        for k in range(d):
            u[:, k] = (rng.permutation(n) + rng.uniform(size=n)) / n
        return u
    if method == 'random':
        return rng.uniform(size=(n, d))
    raise ValueError("method must be 'sobol', 'lhs' or 'random'")


def input_sequence(rng, lo, hi, n_points, n_repeat_values, n_repeats):
    """Stratified input values (one per bin, random order) + some values repeated n_repeats times in total.
    Returns values and a repeat-group id per point (-1 = not repeated)."""
    x = lo + (rng.permutation(n_points) + rng.uniform(size=n_points)) / n_points * (hi - lo)
    group = -np.ones(n_points, int)
    rep = rng.choice(n_points, size=min(n_repeat_values, n_points), replace=False) if n_repeat_values else []
    extra_x, extra_g = [], []
    for g, k in enumerate(rep):
        group[k] = g
        extra_x += [x[k]] * (n_repeats - 1)
        extra_g += [g] * (n_repeats - 1)
    x = np.r_[x, extra_x]
    group = np.r_[group, np.array(extra_g, int)]
    order = rng.permutation(len(x))
    return x[order], group[order]


def repeat_vectors(rng, V, n_repeat_values, n_repeats):
    """Joint mode: some vectors measured n_repeats times in total, all in random order."""
    group = -np.ones(len(V), int)
    rep = rng.choice(len(V), size=min(n_repeat_values, len(V)), replace=False) if n_repeat_values else []
    extra_v, extra_g = [], []
    for g, k in enumerate(rep):
        group[k] = g
        extra_v += [V[k]] * (n_repeats - 1)
        extra_g += [g] * (n_repeats - 1)
    if extra_v:
        V = np.vstack([V, np.array(extra_v)])
    group = np.r_[group, np.array(extra_g, int)]
    order = rng.permutation(len(V))
    return V[order], group[order]


def build_activation(base, level_vectors, p, wait_points):
    """All electrodes: ramp 0 -> base, hold base (wait), then every level vector (edge of slope_len points from the
    previous vector, then held), then ramp to 0. Returns activation (act_no, n_pts) and the edge start of each level."""
    sc, lp, sl = p['slope_controls'], p['level_points'], p['slope_len']
    L = len(level_vectors)
    act = np.zeros((p['act_no'], 2 * sc + wait_points + L * lp))
    act[:, :sc] = np.linspace(np.zeros_like(base), base, sc).T
    act[:, sc:sc + wait_points] = base[:, None]
    prev, pos, starts = base, sc + wait_points, []
    for v in level_vectors:
        starts.append(pos)
        act[:, pos:pos + sl] = np.linspace(prev, v, sl, endpoint=False).T
        act[:, pos + sl:pos + lp] = v[:, None]
        prev, pos = v, pos + lp
    act[:, pos:] = np.linspace(prev, np.zeros_like(prev), sc).T
    assert np.allclose(act[:, 0], 0) and np.allclose(act[:, -1], 0), "waveform must start and end at 0 V"
    return act, np.array(starts)


def read_levels(output, starts, p):
    """Mean and std of the current in the read window of every level."""
    i = output[:, p['output_col']] if output.ndim > 1 else output
    r = p['read_ratio']
    w0 = int(round(p['read_window_ms'][0] * 1e-3 * p['read_freq']))
    w1 = int(round(p['read_window_ms'][1] * 1e-3 * p['read_freq']))
    means, stds = np.empty(len(starts)), np.empty(len(starts))
    for k, s in enumerate(starts):
        seg = i[s * r + w0:s * r + w1]
        means[k], stds[k] = seg.mean(), seg.std(ddof=1)
    return means, stds, w1 - w0


def measure(driver_configs, base, level_vectors, p, wait_points, raw_path=None):
    act, starts = build_activation(base, level_vectors, p, wait_points)
    driver = get_driver(driver_configs)
    try:
        output = driver.forward_numpy(act.T)
    finally:
        driver.close_tasks()
    output = np.asarray(output)
    if output.ndim == 1:
        output = output[:, None]
    expected = act.shape[1] * p['read_ratio']
    assert output.shape[0] == expected, f"readout has {output.shape[0]} samples, expected {expected}"
    if raw_path:
        np.savez_compressed(raw_path, activation=act.T, readout=output, level_starts=starts, levels=level_vectors)
    return read_levels(output, starts, p)


def run_sequence(driver_configs, base, point_vectors, groups, swept, rz, dummy, p, wait_points, cfg_id, is_ref, t0,
                 raw_path=None):
    """Measure point_vectors (with return to `base` between points if rz) after a dummy vector.
    Returns per-point rows and the per-level records."""
    levels, kinds, kx = [dummy], [2], []
    if rz:
        levels.append(base)
        kinds.append(0)
    for v in point_vectors:
        kx.append(len(levels))
        levels.append(v)
        kinds.append(1)
        if rz:
            levels.append(base)
            kinds.append(0)
    levels = np.array(levels)
    means, stds, n_samp = measure(driver_configs, base, levels, p, wait_points, raw_path)
    t_meas = time.time() - t0
    rows = []
    for m, k in enumerate(kx):
        i0b, i0a = (means[k - 1], means[k + 1]) if rz else (np.nan, np.nan)
        rows.append(dict(config_id=cfg_id, is_ref=int(is_ref), t_s=t_meas, seq=m, swept=int(swept),
                         x=float(point_vectors[m][swept]) if swept >= 0 else np.nan, V=np.array(point_vectors[m]),
                         I_x=means[k], I0_before=i0b, I0_after=i0a,
                         value=means[k] - 0.5 * (i0b + i0a) if rz else means[k],
                         std_x=stds[k], std_0=0.5 * (stds[k - 1] + stds[k + 1]) if rz else np.nan,
                         n_samples=n_samp, repeat_group=int(groups[m])))
    lv = dict(config_id=np.full(len(levels), cfg_id), is_ref=np.full(len(levels), int(is_ref)),
              t_s=np.full(len(levels), t_meas), seq=np.arange(len(levels)), V=levels, mean=means, std=stds,
              kind=np.array(kinds), swept=np.full(len(levels), int(swept)))
    return rows, lv


# noise information
def config_noise(rows):
    """Per configuration/call: spread of repeated points and (return to zero) of the 0 V readings."""
    out = []
    by_cfg = {}
    for r in rows:
        by_cfg.setdefault((r['config_id'], r['t_s']), []).append(r)
    for (cid, _), rr in by_cfg.items():
        groups = {}
        for r in rr:
            if r['repeat_group'] >= 0:
                groups.setdefault(r['repeat_group'], []).append(r)
        for g, gg in groups.items():
            if len(gg) > 1:
                v = np.array([r['value'] for r in gg])
                ix = np.array([r['I_x'] for r in gg])
                i0 = np.array([0.5 * (r['I0_before'] + r['I0_after']) for r in gg])
                i0m = float(np.mean(np.abs(i0))) if np.all(np.isfinite(i0)) else 0.0
                out.append(dict(kind='repeat', config_id=cid, x=gg[0]['x'], I=float(np.mean(np.abs(ix))), I0=i0m,
                                I_eff=float(max(np.mean(np.abs(ix)), i0m)),
                                sigma=float(v.std(ddof=1)), sigma_level=float(ix.std(ddof=1)), n=len(gg)))
        srt = sorted(rr, key=lambda r: r['seq'])
        z = np.array([r['I0_before'] for r in srt] + [srt[-1]['I0_after']])
        if len(z) > 3 and np.all(np.isfinite(z)):          # 0 V readings in measurement order, trend removed
            tt = np.arange(len(z))
            res = z - np.polyval(np.polyfit(tt, z, 1), tt)
            out.append(dict(kind='zero', config_id=cid, x=0.0, I=float(np.mean(np.abs(z))), I0=float(np.mean(np.abs(z))),
                            I_eff=float(np.mean(np.abs(z))),
                            sigma=float(res.std(ddof=2)), sigma_level=float(res.std(ddof=2)), n=len(z)))
    return out


EDGES = (0, 1, 3, 10, 30, 100, 300, 1000, np.inf)


def _med(a):
    return float(np.median(a)) if len(a) else np.nan


def _fmt(v):
    return '—' if v is None or np.isnan(v) else f'{v:.4f}'


def noise_tables(noise, rows, edges=EDGES):
    """Table A: noise of the value (what was measured as a difference, or I_x without return to zero), binned by
    the larger current involved. Table B: noise of absolute levels, binned by |I|."""
    rep = [x for x in noise if x['kind'] == 'repeat']
    zer = [x for x in noise if x['kind'] == 'zero']
    a = ["| max(|I_x|, |I_0V|) [nA] | repeat groups | σ of value, median [nA] | σ of value, 90th pct [nA] |",
         "|---|---|---|---|"]
    b = ["| |I| [nA] | repeats: σ of level [nA] | 0 V: σ detrended [nA] | within-window σ per sample [nA] |",
         "|---|---|---|---|"]
    model = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        hi_txt = '' if np.isinf(hi) else f'{hi:g}'
        r = [x['sigma'] for x in rep if lo <= x['I_eff'] < hi]
        if r:
            a.append(f"| {lo:g}–{hi_txt} | {len(r)} | {_fmt(_med(r))} | {_fmt(np.percentile(r, 90))} |")
            model.append((lo, hi, _med([x['I_eff'] for x in rep if lo <= x['I_eff'] < hi]), _med(r)))
        rl = [x['sigma_level'] for x in rep if lo <= x['I'] < hi]
        z = [x['sigma'] for x in zer if lo <= x['I'] < hi]
        w = [x['std_x'] for x in rows if lo <= abs(x['I_x']) < hi and not x['is_ref']]
        if rl or z:
            b.append(f"| {lo:g}–{hi_txt} | {_fmt(_med(rl))} | {_fmt(_med(z))} | {_fmt(_med(w))} |")
    return a, b, model


POINT_FIELDS = ['config_id', 'is_ref', 't_s', 'seq', 'swept', 'x', 'I_x', 'I0_before', 'I0_after', 'value', 'std_x',
                'std_0', 'n_samples', 'repeat_group']


def append_csv(path, rows, electrodes):
    new = not os.path.isfile(path)
    with open(path, 'a', encoding='utf-8') as fh:
        if new:
            fh.write(','.join(['config_id', 'is_ref', 't_s', 'seq', 'swept'] + [f'V_el{e}' for e in electrodes] +
                              ['I_x', 'I0_before', 'I0_after', 'value', 'std_x', 'std_0', 'n_samples',
                               'repeat_group']) + '\n')
        for r in rows:
            vals = [r['config_id'], r['is_ref'], f"{r['t_s']:.3f}", r['seq'], r['swept']] + \
                   [f'{v:.6f}' for v in r['V']] + \
                   [f"{r['I_x']:.6f}", f"{r['I0_before']:.6f}", f"{r['I0_after']:.6f}", f"{r['value']:.6f}",
                    f"{r['std_x']:.6f}", f"{r['std_0']:.6f}", r['n_samples'], r['repeat_group']]
            fh.write(','.join(str(v) for v in vals) + '\n')


def save_npz(path, rows, levels, electrodes, mode, base_by_id, noise):
    n_el = len(electrodes)
    pts = {f'points_{k}': np.array([r[k] for r in rows]) for k in POINT_FIELDS}
    pts['points_V'] = np.array([r['V'] for r in rows]) if rows else np.zeros((0, n_el))
    lv = {f'levels_{k}': (np.concatenate([l[k] for l in levels]) if levels else np.zeros(0))
          for k in ('config_id', 'is_ref', 't_s', 'seq', 'mean', 'std', 'kind', 'swept')}
    lv['levels_V'] = np.vstack([l['V'] for l in levels]) if levels else np.zeros((0, n_el))
    nz = {f'noise_{k}': np.array([x[k] for x in noise])
          for k in ('kind', 'config_id', 'x', 'I', 'I0', 'I_eff', 'sigma', 'sigma_level', 'n')} if noise else {}
    ids = sorted(base_by_id)
    np.savez_compressed(path, format_version=FORMAT_VERSION, sampling_mode=mode, electrodes=np.array(electrodes),
                        config_ids=np.array(ids), config_base=np.array([base_by_id[c] for c in ids]),
                        **pts, **lv, **nz)


def write_summary(path, rows, noise, p, mode, n_units, t_total):
    unit = 'calls' if mode == 'joint' else 'configurations'
    lines = ["# Surrogate data collection — summary\n",
             f"Sampling mode **{mode}**: {n_units} {unit} + reference runs, {len(rows)} points, {t_total / 60:.1f} min. "
             f"Level {p['level_ms']:g} ms, read window {p['read_window_ms'][0]:g}–{p['read_window_ms'][1]:g} ms.\n"]
    sw = np.array([r['swept'] for r in rows if not r['is_ref']])
    if mode != 'joint' and len(sw):
        lines.append("Points per swept electrode: " + ", ".join(
            f"electrode {e}: {int((sw == e).sum())}" for e in np.unique(sw)) + "\n")
    lines += ["## Noise of the value\n",
              "Spread of the same point measured several times within one configuration/call: the return-to-zero "
              "difference I(x) − ½[I(0 V before) + I(0 V after)], or I_x without return to zero. Binned by the larger "
              "of the currents involved.\n"]
    t_a, t_b, model = noise_tables(noise, rows)
    lines += t_a
    lines += ["\n## Noise of absolute levels (what an I_x surrogate sees)\n",
              "- **repeats: σ of level** — spread of the absolute current I_x for repeated points.",
              "- **0 V: σ** — spread of the 0 V readings in one configuration after removing a linear trend.",
              "- **within-window σ** — std of the samples inside one read window (fast noise only).\n"]
    lines += t_b
    ref = [r for r in rows if r['is_ref']]
    if ref:
        lines += ["\n## Reference (drift during the collection)\n",
                  "| reference run | time [min] | mean |value| [nA] | change vs first [%] |", "|---|---|---|---|"]
        runs = {}
        for r in ref:
            runs.setdefault(r['t_s'], []).append(r)
        first = None
        for k, (t, rr) in enumerate(sorted(runs.items())):
            m = float(np.mean([abs(r['value']) for r in rr]))
            first = m if first is None else first
            lines.append(f"| {k} | {t / 60:.1f} | {m:.4f} | {100 * (m - first) / first:+.2f} |")
        lines.append("\nThe reference has the same voltages every time, so changes are device drift "
                     "(surrogate_training.py can correct it: drift_correction).")
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write("\n".join(lines) + "\n")


def init_dirs(fun_name, base_dir):
    base_dir = create_directory_timestamp(base_dir, fun_name)
    reproducibility_dir = os.path.join(base_dir, "reproducibility")
    create_directory(reproducibility_dir)
    return base_dir, reproducibility_dir


if __name__ == '__main__':
    configs = load_configs('configs/B1_22_dev2_NNwS.yaml')

    sampling_mode = 'rotate'        # 'fixed_input', 'rotate' or 'joint' (see the top of this file)
    input_idx = 1                   # fixed_input: the input electrode; rotate: electrode swept in the reference
    swept_electrodes = None         # rotate: electrodes that take turns being swept (None = all)

    # Timing (validated with the pulse measurements)
    level_ms = 15.0                 # duration of every level (point or 0 V), edge included
    read_window_ms = (5.0, 15.0)    # averaging window after the start of each edge
    slope_len = 5                   # edge length [activation points]
    wait_ms = 1000.0                # swept modes: wait after the controls reach their values
    slope_controls = 100            # ramp up/down at the start/end of every driver call [activation points]

    # Voltage ranges
    voltage_ranges = None           # {electrode: [min, max]} to narrow the activation ranges; None = full ranges

    # Swept modes ('fixed_input', 'rotate'): configurations
    # Rough guide fixed_input: 1 control 32-64, 2-3 controls 128-256, 6 controls 512-1024.
    # rotate: each electrode is swept in 1/len(swept_electrodes) of the configurations -> use correspondingly more.
    n_configs = 128
    n_points = 60                   # distinct values of the swept electrode per configuration (stratified)
    n_repeat_values = 3             # how many of them are measured repeatedly ...
    n_repeats = 4                   # ... and how many times in total (noise information)

    # Joint mode
    n_joint_points = 4000           # Sobol points over all electrodes
    joint_points_per_call = 200     # points per driver call
    joint_return_to_zero = True     # all electrodes back to 0 V between points (value = I - baseline)
    joint_wait_ms = 200.0           # wait at 0 V at the start of every call
    joint_repeat_values = 3         # per call: points measured repeatedly ...
    joint_repeats = 4               # ... and how many times in total

    sampling = 'sobol'              # 'sobol', 'lhs' or 'random'
    seed = 1
    start_at = 0                    # to extend a plan: configurations (or joint points) already measured with this seed

    # Drift reference
    reference_voltages = None       # swept modes: list with one value per electrode (input_idx's value is ignored);
                                    # None = middle of the ranges
    reference_points = 10           # points of the reference (swept: values of input_idx; joint: fixed vectors)
    reference_every = 20            # measure the reference every N configurations/calls (0 = only at start and end)

    save_raw_every = 0              # also save raw traces of every N-th configuration/call (0 = never)
    pause_s = 0.2                   # pause between driver calls (all electrodes at 0 V)
    output_col = -1

    # end of settings
    assert sampling_mode in ('fixed_input', 'rotate', 'joint'), "sampling_mode must be fixed_input, rotate or joint"
    device = configs["devices"][0]
    setup = configs['driver']['instruments_setup']
    v_ranges = np.asarray(setup[device]['activation_voltage_ranges'], float)
    act_no = len(setup[device]['activation_channels'])
    act_freq = float(setup['activation_sampling_frequency'])
    read_freq = float(setup['readout_sampling_frequency'])
    ratio = read_freq / act_freq
    assert abs(ratio - round(ratio)) < 1e-9, "readout frequency must be an integer multiple of the activation frequency"
    electrodes = list(range(act_no))
    lo, hi = v_ranges[:, 0].copy(), v_ranges[:, 1].copy()
    for e, (a, b) in (voltage_ranges or {}).items():
        assert v_ranges[int(e), 0] <= a < b <= v_ranges[int(e), 1], f"range of electrode {e} outside its activation range"
        lo[int(e)], hi[int(e)] = a, b
    level_points = int(round(level_ms * 1e-3 * act_freq))
    assert read_window_ms[1] <= level_ms and read_window_ms[0] < read_window_ms[1]
    p = dict(act_no=act_no, level_points=level_points, slope_len=slope_len, slope_controls=slope_controls,
             act_freq=act_freq, read_freq=read_freq, read_ratio=int(round(ratio)), read_window_ms=read_window_ms,
             output_col=output_col, level_ms=level_ms)
    wait_points = int(round(wait_ms * 1e-3 * act_freq))
    joint_wait_points = int(round(joint_wait_ms * 1e-3 * act_freq))
    rng = np.random.default_rng(seed)
    ref_id = -1

    # plan: a list of 'units' (one driver call each): (id, is_ref, base vector, swept electrode)
    base_by_id, swept_by_id, units = {}, {}, []
    if sampling_mode in ('fixed_input', 'rotate'):
        swept_set = [input_idx] if sampling_mode == 'fixed_input' else \
            [int(e) for e in (swept_electrodes if swept_electrodes is not None else electrodes)]
        for e in swept_set:
            assert lo[e] <= 0 <= hi[e], f"return to zero needs 0 V inside the range of electrode {e}"
        if sampling_mode == 'fixed_input':     # Sobol over the controls only (as in the original plan)
            ctrl = [j for j in electrodes if j != input_idx]
            u = np.zeros((n_configs, act_no))
            u[:, ctrl] = sample_unit(n_configs, len(ctrl), sampling, seed, start_at)
        else:                                  # Sobol over all electrodes; the swept one's coordinate is not used
            u = sample_unit(n_configs, act_no, sampling, seed, start_at)
        order = rng.permutation(n_configs)
        for n, k in enumerate(order):
            cid = start_at + int(k)
            s = swept_set[(start_at + int(k)) % len(swept_set)]    # balanced over the plan
            b = lo + u[k] * (hi - lo)
            b[s] = 0.0
            base_by_id[cid], swept_by_id[cid] = b, s
            units.append(cid)
        ref_b = np.asarray(reference_voltages, float) if reference_voltages is not None else 0.5 * (lo + hi)
        ref_b = ref_b.copy()
        ref_b[input_idx] = 0.0
        base_by_id[ref_id], swept_by_id[ref_id] = ref_b, input_idx
        ref_x = np.linspace(lo[input_idx], hi[input_idx], reference_points + 2)[1:-1]
        ref_x = ref_x[np.argsort(np.random.default_rng(12345).uniform(size=len(ref_x)))]
        n_units = n_configs
    else:
        U = sample_unit(n_joint_points, act_no, sampling, seed, start_at)
        Vj = lo + U * (hi - lo)
        Vj = Vj[rng.permutation(len(Vj))]
        chunks = [Vj[s:s + joint_points_per_call] for s in range(0, len(Vj), joint_points_per_call)]
        for k in range(len(chunks)):
            cid = start_at // max(joint_points_per_call, 1) + k
            base_by_id[cid], swept_by_id[cid] = np.zeros(act_no), -1
            units.append(cid)
        chunk_of = dict(zip(units, chunks))
        base_by_id[ref_id], swept_by_id[ref_id] = np.zeros(act_no), -1
        ref_V = lo + sample_unit(reference_points, act_no, 'sobol', 12345) * (hi - lo)
        if joint_return_to_zero:
            assert np.all(lo <= 0) and np.all(hi >= 0), "joint return to zero needs 0 V inside every range"
        n_units = len(units)
    schedule = [ref_id]
    for k, cid in enumerate(units):
        schedule.append(cid)
        if reference_every and (k + 1) % reference_every == 0 and k + 1 < len(units):
            schedule.append(ref_id)
    schedule.append(ref_id)

    main_dir, rep_dir = init_dirs('surrogate_data', 'results/surrogate')
    raw_dir = os.path.join(main_dir, 'raw')
    if save_raw_every:
        create_directory(raw_dir)
    if sampling_mode == 'joint':
        n_lv = (2 if joint_return_to_zero else 1) * (joint_points_per_call + joint_repeat_values * (joint_repeats - 1)) + 2
        t_unit = (2 * slope_controls + joint_wait_points + n_lv * level_points) / act_freq
    else:
        n_lv = 2 * (n_points + n_repeat_values * (n_repeats - 1)) + 2
        t_unit = (2 * slope_controls + wait_points + n_lv * level_points) / act_freq
    print(f"Mode {sampling_mode}: {n_units} {'calls' if sampling_mode == 'joint' else 'configurations'} + "
          f"{schedule.count(ref_id)} reference runs, ~{t_unit:.1f} s of waveform each, "
          f"~{len(schedule) * (t_unit + pause_s) / 60:.0f} min plus driver overhead. Saving to {main_dir}")

    save_configs({'configs_device': {'device': device, 'activation_channels': setup[device]['activation_channels'],
                                     'activation_voltage_ranges': v_ranges.tolist(),
                                     'readout_channels': setup[device]['readout_channels'],
                                     'activation_sampling_frequency': act_freq, 'readout_sampling_frequency': read_freq,
                                     'electrodes': electrodes},
                  # protocol = timing for KAN inference (akan_hardware_inference.py reads it): always the swept protocol
                  'protocol': {'level_ms': level_ms, 'read_window_ms': list(read_window_ms), 'slope_len': slope_len,
                               'wait_ms': wait_ms, 'slope_controls': slope_controls, 'return_to_zero': True,
                               'value': 'I(x) - 0.5*(I(0 V before) + I(0 V after))'},
                  'plan': {'sampling_mode': sampling_mode, 'sampling': sampling, 'seed': seed, 'start_at': start_at,
                           'voltage_ranges': np.c_[lo, hi].tolist(), 'input_idx': input_idx,
                           'swept_electrodes': None if sampling_mode == 'joint' else swept_set,
                           'n_configs': n_configs, 'n_points': n_points, 'n_repeat_values': n_repeat_values,
                           'n_repeats': n_repeats, 'n_joint_points': n_joint_points,
                           'joint_points_per_call': joint_points_per_call, 'joint_return_to_zero': joint_return_to_zero,
                           'joint_wait_ms': joint_wait_ms, 'joint_repeat_values': joint_repeat_values,
                           'joint_repeats': joint_repeats, 'reference_points': reference_points,
                           'reference_every': reference_every}},
                 os.path.join(rep_dir, 'configs_surrogate.yaml'))

    csv_path = os.path.join(main_dir, 'points.csv')
    npz_path = os.path.join(main_dir, 'surrogate_data.npz')
    all_rows, all_levels = [], []
    t0 = time.time()
    n_done = 0
    for k, cid in enumerate(schedule):
        is_ref = cid == ref_id
        base, s = base_by_id[cid], swept_by_id[cid]
        save_raw = save_raw_every and ((k == 0) or (not is_ref and n_done % save_raw_every == 0))
        raw = os.path.join(raw_dir, f'run_{k}_config_{cid}.npz') if save_raw else None
        n_done += 0 if is_ref else 1
        if sampling_mode == 'joint':
            V = ref_V if is_ref else chunk_of[cid]
            groups = -np.ones(len(V), int)
            if not is_ref:
                V, groups = repeat_vectors(rng, V, joint_repeat_values, joint_repeats)
            dummy = lo + 0.75 * (hi - lo)
            rows, lv = run_sequence(configs['driver'], base, V, groups, -1, joint_return_to_zero, dummy, p,
                                    joint_wait_points, cid, is_ref, t0, raw)
            desc = 'reference' if is_ref else f'call {cid}'
        else:
            if is_ref:
                xs, groups = ref_x, -np.ones(len(ref_x), int)
            else:
                xs, groups = input_sequence(rng, lo[s], hi[s], n_points, n_repeat_values, n_repeats)
            V = np.tile(base, (len(xs), 1))
            V[:, s] = xs
            dummy = base.copy()
            dummy[s] = lo[s] + 0.75 * (hi[s] - lo[s])
            rows, lv = run_sequence(configs['driver'], base, V, groups, s, True, dummy, p, wait_points,
                                    cid, is_ref, t0, raw)
            others = [j for j in electrodes if j != s]
            desc = ('reference' if is_ref else f'config {cid}') + \
                f" swept el{s}, others {np.round(base[others], 3).tolist()}"
        all_rows += rows
        all_levels.append(lv)
        append_csv(csv_path, rows, electrodes)
        if (k + 1) % 10 == 0 or k + 1 == len(schedule):
            save_npz(npz_path, all_rows, all_levels, electrodes, sampling_mode, base_by_id, config_noise(all_rows))
        el = time.time() - t0
        print(f"{k + 1}/{len(schedule)} {desc} done, ~{el / (k + 1) * (len(schedule) - k - 1) / 60:.1f} min left")
        time.sleep(pause_s)

    noise = config_noise(all_rows)
    save_npz(npz_path, all_rows, all_levels, electrodes, sampling_mode, base_by_id, noise)
    write_summary(os.path.join(main_dir, 'summary.md'), all_rows, noise, p, sampling_mode, n_units, time.time() - t0)
    print(f"Finished: {npz_path}, {csv_path}, summary.md")
