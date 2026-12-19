"""
Energy per inference, latency and area of one chosen design per family, for a comparison table:
  akan        analogue KAN of RNPUs (projection for an evaluation time tau; no technology node)
  mlp_digital fixed-point MLP on digital SIMD-MAC units (calibrated on your OpenROAD NanGate45 reports)
  spline_kan  B-spline KAN on the same digital units (same calibration; not synthesised)
  hermes      MLP on the IBM HERMES chip (published figures, 14 nm, 4-phase read mode)

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH. For every family you
point to the training run of the chosen design (its folder or results.json): the architecture and the test error are
read from it, so the table always matches your runs. Every hardware number used is in the config with its source;
values given as [low, high] are carried through as a range (nominal = geometric mean).

System boundary (all families): digital input -> digital output of one inference, including converters and digital
processing; excluded: training, one-time programming of weights / control voltages, off-chip I/O, routing and
system control. Each family is reported at its own technology (column 'basis').

Saved in output_dir: hw_compare.md (configuration, equations, assumptions, results), hw_compare.csv and
hw_compare.tex (the table).
"""
import os
import sys
import json
import math
import csv
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

CONFIG_PATH = 'configs/hw_compare_config.yaml'
TAU_TEX, MU_TEX = '$\\tau$', '$\\mu$'


def rng(v):
    """Config value -> (low, nominal, high). A number, or [low, high] (nominal = geometric mean)."""
    if isinstance(v, (list, tuple)):
        lo, hi = float(v[0]), float(v[-1])
        nom = math.sqrt(lo * hi) if lo > 0 and hi > 0 else (lo + hi) / 2
        return lo, nom, hi
    v = float(v)
    return v, v, v


def tri(f, *args):
    """Apply f to the low, nominal and high values of range arguments (f increasing in every argument)."""
    return tuple(f(*[a[i] if isinstance(a, tuple) else a for a in args]) for i in range(3))


def add(*ts):
    return tuple(sum(t[i] for t in ts) for i in range(3))


def load_run(path):
    from common.paths import find_file
    p = find_file(path)
    folder = p if os.path.isdir(p) else os.path.dirname(p)
    with open(os.path.join(folder, 'results.json'), encoding='utf-8') as fh:
        return json.load(fh), folder


_WARNED = set()


def test_error(d, metric):
    """Test error of a run: metric 'noisy' / 'clean' / ..., key rmse (regression) or accuracy."""
    key = 'rmse' if (d.get('task') or {}).get('type', 'regression') == 'regression' else 'accuracy'
    r = ((d.get('results') or {}).get('test') or {})
    for m in ([metric] if metric else []) + ['noisy', 'clean']:
        if m in r and key in r[m]:
            if metric and m != metric and metric not in _WARNED:
                _WARNED.add(metric)
                print(f"Warning: metric '{metric}' not in a run's results.json, '{m}' used instead"
                      + (" (run spline_kan/eval_fixed_point.py on it)" if metric.startswith('fixed') else ""))
            return float(r[m][key]), key, m
    return None, key, None


def fmt(x, unit):
    """Engineering format: 1.23e-9 J -> '1.23 nJ'."""
    if x is None or not np.isfinite(x):
        return '-'
    pre = [(1e-15, 'f'), (1e-12, 'p'), (1e-9, 'n'), (1e-6, 'µ'), (1e-3, 'm'), (1, ''), (1e3, 'k')]
    if unit in ('mm²',):
        return f"{x:.3g} mm²"
    s, p = pre[0]
    for s_, p_ in pre:
        if abs(x) >= s_:
            s, p = s_, p_
    return f"{x / s:.3g} {p}{unit}"


SHOW_RANGES = True      # set from the config (show_ranges); False: nominal values only


def frange(t, unit):
    lo, nom, hi = t
    if not SHOW_RANGES or np.isclose(lo, hi, rtol=1e-9, atol=0.0):
        return fmt(nom, unit)
    return f"{fmt(nom, unit)} ({fmt(lo, unit)}–{fmt(hi, unit)})"


# aKAN (projection)
def tia_info(tia, n_rnpu_node, t_s, ntc):
    """Summing TIA of one node: R_f from full-scale current and output swing, C_f from the settling time
    (R_f C_f = t_s / n_tc), noise gain 1 + C_in / C_f with C_in = RNPU outputs + wiring."""
    Rf = float(tia['swing_V']) / (float(tia['full_scale_nA']) * 1e-9)
    Cf = t_s / ntc / Rf
    cin, cw = rng(tia['input_fF_per_rnpu']), rng(tia['wire_fF'])
    return Rf, Cf, cin, cw


def tia_energy(tia, n_nodes, n_rnpu_node, hold_t, t_s, ntc, CL, gmi, hold, I_hold):
    """Energy of the summing TIAs of one layer; hold_t = (low, nominal, high) time from settling to the end of the
    observation at the output."""
    vdd = rng(tia['vdd_V'])
    out = []
    for i in range(3):
        j = 2 - i
        Rf, Cf, cin, cw = tia_info(tia, n_rnpu_node, t_s[j], ntc)    # longer settling -> larger C_f -> lower energy
        ng = 1 + (n_rnpu_node * cin[i] + cw[i]) * 1e-15 / Cf
        E_s = vdd[i] * ntc * ng * CL[i] * 1e-15 / gmi[j]
        I_fs = float(tia['full_scale_nA']) * 1e-9               # the output stage must also carry the signal current
        if hold == 'full':
            E = E_s * (t_s[j] + hold_t[j]) / t_s[j]
        else:
            E = E_s + vdd[i] * max(I_hold[i] * 1e-9, I_fs) * hold_t[i]
        out.append(n_nodes * E * tia_diff_factor(tia)[i])
    return tuple(out)


def tia_diff_factor(tia):
    """Fully differential TIA (two virtual-ground summing lines per node, for signed output gains):
    energy and area x differential_factor relative to one single-ended TIA."""
    return rng(tia.get('differential_factor', [1.5, 2.0])) if tia and tia.get('differential') else (1.0, 1.0, 1.0)


def n_source_amps(c, eff, mapping):
    """Amplifiers per source node: 'all' / true = an inverter (-x) for every source node (inputs and hidden);
    'inputs' = only a buffer after every input DAC (signs then set by switching each mapping stage between
    inverting and non-inverting configuration); false = none."""
    mode = c.get('node_inverters', True)
    if not mapping.endswith('wb') or mode in (False, None, 'none'):
        return 0
    return eff[0] if mode == 'inputs' else sum(eff[:-1])


def akan_estimate(c):
    d, folder = load_run(c['run'])
    hw = json.load(open(os.path.join(folder, 'hardware_parameters.json'), encoding='utf-8'))
    rn = [r for r in hw['rnpus'] if not r.get('pruned')]
    eff = (d.get('architecture') or {}).get('effective_layers') or hw['layers']
    n_layers = len(eff) - 1
    mapping = hw.get('input_mapping', 'endpoints')
    if isinstance(mapping, dict):
        mapping = mapping.get('type', 'endpoints')
    # mean |current| and driving voltage of every active RNPU
    I_mean, V_eff = [], []
    z_path = os.path.join(folder, 'rnpu_outputs.npz')
    z = np.load(z_path) if os.path.isfile(z_path) else None
    for r in rn:
        V_eff.append(max([abs(float(v)) for v in r['control_voltages'].values()]
                         + [abs(r['input_voltage_at_u_minus1']), abs(r['input_voltage_at_u_plus1'])]))
        if z is not None:
            row = np.where((z['rnpu_layer'] == r['layer']) & (z['rnpu_output'] == r['output'])
                           & (z['rnpu_input'] == r['input']) & (z['rnpu_index'] == r['rnpu']))[0]
            I_mean.append(float(np.mean(np.abs(z['point_current'][row[0]]))) * 1e-9 if len(row) else np.nan)
    if c.get('current_nA') is not None or not I_mean:
        I_mean = [None] * len(rn)
    if c.get('voltage_V') is not None:
        V_eff = [float(c['voltage_V'])] * len(rn)
    n_ctrl = sum(len(r['control_voltages']) for r in rn)
    per_layer = []
    for l in range(n_layers):
        rl = [i for i, r in enumerate(rn) if r['layer'] == l]
        edges = {(rn[i]['output'], rn[i]['input']) for i in rl}
        nodes = len({rn[i]['output'] for i in rl})
        n_map = len(edges) if mapping.startswith('edge') else len(rl)
        per_layer.append(dict(rnpus=len(rl), edges=len(edges), nodes=nodes, maps=n_map))
    n_in, n_out = eff[0], eff[-1]
    p = {k: rng(v) for k, v in c['peripherals'].items() if k not in ('sources',)}
    I_cfg = rng(c['current_nA']) if c.get('current_nA') is not None else None

    rows = []
    for tau in c['tau_s']:
        tau = float(tau)
        # continuous analogue chain: the hidden layers are never sampled; the stages settle one after the other:
        # input-DAC buffer (t_s), then per layer: input mapping (t_s), RNPU outputs (t_RNPU, rnpu_settle_ns),
        # summing TIA (t_s; or, with tia_settle: with_rnpu, together with the RNPUs in max(t_RNPU, t_s)); the output
        # is then observed during tau (0 = a single conversion). All stages stay biased until the end.
        n_inv = n_source_amps(c, eff, mapping)
        t_s = tri(lambda x: x * 1e-9, p['settle_ns'])
        t_r = tri(lambda x: x * 1e-9, rng(c.get('rnpu_settle_ns', 0)))
        with_rnpu = c.get('tia_settle', 'separate') == 'with_rnpu'
        t_tia = tuple(max(t_r[i], t_s[i]) for i in range(3)) if with_rnpu else t_s
        seq = [('inv', None, t_s)] if n_inv else []
        for l in range(n_layers):
            seq.append(('map', l, t_s))
            if not with_rnpu and t_r[2] > 0:
                seq.append(('rnpu', l, t_r))
            seq.append(('tia', l, t_tia))
        t_chain = add(*[dur for _, _, dur in seq])
        latency = add(t_chain, (tau, tau, tau), tri(lambda x: x * 1e-9, p['dac_ns']), tri(lambda x: x * 1e-9, p['adc_ns']))
        t_end, acc = {}, (0.0, 0.0, 0.0)
        for name, l, dur in seq:
            acc = add(acc, dur)
            t_end[(name, l)] = acc

        def hold_time(key):           # from the end of this stage's settling to the end of the observation
            return tuple(t_chain[i] - t_end[key][i] + tau for i in range(3))
        # devices: P = |I| x V for the whole inference period (the electrodes stay biased by the held control
        # voltages and the input mapping stages also between inferences)
        if c.get('power_nW') is not None:              # fixed average power per RNPU
            P_dev = len(rn) * float(rng(c['power_nW'])[1]) * 1e-9
        else:
            P_dev = sum((I_cfg[1] * 1e-9 * V_eff[k]) if I_cfg else I_mean[k] * V_eff[k] for k in range(len(rn)))
        sc = tuple(I_cfg[i] / I_cfg[1] for i in range(3)) if (I_cfg and c.get('power_nW') is None) else (1.0, 1.0, 1.0)
        E_dev = tuple(P_dev * sc[i] * latency[i] for i in range(3))
        n_amp = sum(L['nodes'] for L in per_layer)
        n_map = sum(L['maps'] for L in per_layer)
        am = c.get('amplifier_model')
        if am:
            # settling model: settle to `bits` within t_s (closed-loop gain G, load C_L, effective gm/I from
            # published designs), then hold the output until the observation at the output ends
            vdd, CL, gmi = rng(am['vdd_V']), rng(am['load_fF']), rng(am['gm_over_I_eff'])
            ntc = math.log(2 ** (int(am.get('bits', 10)) + 1))
            hold = am.get('hold', 'dynamic')
            I_hold = rng(am.get('hold_nA', [50, 200]))

            def stage(n, noise_gain, key):
                g = rng(noise_gain)
                ht = hold_time(key)
                out = []
                for i in range(3):                       # i = 0 low, 1 nominal, 2 high
                    j = 2 - i                            # inputs that LOWER the energy when larger
                    E_s = vdd[i] * ntc * g[i] * CL[i] * 1e-15 / gmi[j]
                    if hold == 'full':                   # settling current kept on while holding
                        E = E_s * (t_s[j] + ht[j]) / t_s[j]
                    else:                                # dynamic bias: low current while holding
                        E = E_s + vdd[i] * I_hold[i] * 1e-9 * ht[i]
                    out.append(n * E)
                return tuple(out)
            G = am.get('gains') or {}
            tia = am.get('tia')
            half = float(am.get('electrode_half_range_V', 2.0))
            g_first = 1 + float(G.get('map_first', 6.7))
            # hidden layers: the mapping gain follows from the TIA output swing (+-swing -> +-half range)
            g_map = 1 + (half / float(tia['swing_V']) if tia else float(G.get('map', 1.0)))
            E_map, E_sum = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            for l, L in enumerate(per_layer):
                E_map = add(E_map, stage(L['maps'], g_first if l == 0 else g_map, ('map', l)))
                if tia:
                    E_sum = add(E_sum, tia_energy(tia, L['nodes'], L['rnpus'] / max(L['nodes'], 1),
                                                  hold_time(('tia', l)), t_tia, ntc, CL, gmi, hold,
                                                  I_hold))
                else:
                    E_sum = add(E_sum, stage(L['nodes'], am.get('tia_noise_gain', [2, 10]),
                                             ('tia', l)))
            E_inv = stage(n_inv, 1 + float(G.get('source', 0.0)), ('inv', None)) if n_inv else (0.0, 0.0, 0.0)
        else:
            def amp_energy(n, name):
                if f'{name}_pJ' in p:
                    return tri(lambda e: n * e * 1e-12, p[f'{name}_pJ'])
                return tri(lambda P, t: n * P * 1e-6 * t, p[f'{name}_uW'], latency)
            E_sum = amp_energy(n_amp, 'sum_amp')
            if 'map_amp_pJ_first' in p:          # first layer: larger gain (DAC range -> RNPU input range)
                n0 = per_layer[0]['maps']
                E_map = add(tri(lambda e: n0 * e * 1e-12, p['map_amp_pJ_first']), amp_energy(n_map - n0, 'map_amp'))
            else:
                E_map = amp_energy(n_map, 'map_amp')
            E_inv = amp_energy(n_inv, 'map_amp') if n_inv else (0.0, 0.0, 0.0)
        E_hold = tri(lambda P, t: n_ctrl * P * 1e-6 * t, p['ctrl_hold_uW'], latency)
        # control voltages: stored on hold capacitors and refreshed by shared DAC(s); every refresh rewrites all
        # n_ctrl controls, its energy is shared by the inferences between two refreshes (continuous operation:
        # refresh interval / latency, unless ctrl_inferences_per_refresh is set)
        if 'ctrl_dac_pJ' in p:
            if 'ctrl_inferences_per_refresh' in p:
                n_inf = p['ctrl_inferences_per_refresh']
                E_ref = tuple(n_ctrl * p['ctrl_dac_pJ'][i] * 1e-12 / n_inf[2 - i] for i in range(3))
            else:
                E_ref = tuple(n_ctrl * p['ctrl_dac_pJ'][i] * 1e-12 * latency[i] / p['ctrl_refresh_s'][2 - i]
                              for i in range(3))
        else:
            E_ref = (0.0, 0.0, 0.0)
        n_cdac = int(p['ctrl_dac_count'][1]) if 'ctrl_dac_count' in p else (1 if 'ctrl_dac_pJ' in p else 0)
        E_dac = tri(lambda e: n_in * e * 1e-12, p['dac_pJ'])
        # output ADC: n_samples conversions per output and inference (e.g. 10 samples of 0.1 µs averaged digitally;
        # 1 = a single conversion); conversions overlap with the evaluation, only the last adds latency
        n_smp = int(p['adc_samples_per_point'][1]) if 'adc_samples_per_point' in p else 1
        E_adc = tri(lambda f, b: n_out * n_smp * f * 1e-15 * 2 ** b, p['adc_fom_fJ_per_step'], p['adc_bits'])
        energy = add(E_dev, E_sum, E_map, E_inv, E_hold, E_ref, E_dac, E_adc)
        Z = (0.0, 0.0, 0.0)
        area_parts = dict(                                         # µm² (low, nominal, high)
            devices=tri(lambda a: len(rn) * a, p['rnpu_um2']),
            output_gains=tri(lambda a: len(rn) * a, p['gain_um2']),
            summing_amplifiers=tuple(n_amp * a * f for a, f in zip(rng(p['sum_amp_um2']), tia_diff_factor(
                (c.get('amplifier_model') or {}).get('tia')))),
            input_mapping=tri(lambda a: n_map * a, p['map_amp_um2']),
            node_inverters=tri(lambda a: n_inv * a, p['map_amp_um2']) if n_inv else Z,
            control_hold=tri(lambda a: n_ctrl * a, p['ctrl_hold_um2']),
            control_refresh=add(tri(lambda a: n_cdac * a, p['ctrl_dac_um2']) if n_cdac else Z,
                                rng(p['ctrl_gain_amp_um2']) if 'ctrl_gain_amp_um2' in p else Z),
            input_DACs=tri(lambda a: n_in * a, p['dac_um2']),
            output_ADC=tri(lambda a: n_out * a, p['adc_um2']))
        area = tuple(a * 1e-6 for a in add(*area_parts.values()))       # µm² -> mm²
        area_parts = {k_: tuple(a * 1e-6 for a in v) for k_, v in area_parts.items()}
        am_ = c.get('amplifier_model') or {}
        B_n = math.log(2 ** (int(am_.get('bits', 10)) + 1)) / (4 * t_tia[1])     # noise bandwidth of the last TIA
        rows.append(dict(tau=tau, t_rnpu=t_r[1], tia_with_rnpu=with_rnpu, t_tia=t_tia[1], noise_bw_Hz=B_n,
                         energy=energy, latency=latency, area=area,
                         parts=dict(devices=E_dev, summing_amplifiers=E_sum, input_mapping=E_map, node_inverters=E_inv,
                                    control_hold=E_hold, control_refresh=E_ref, input_DACs=E_dac, output_ADC=E_adc),
                         area_parts=area_parts))
    err, key, cond = test_error(d, c.get('metric', 'noisy'))
    info = dict(layers=eff, edge_size=hw['edge_size'], rnpus=len(rn), controls=n_ctrl, control_dacs=n_cdac, inverters=n_source_amps(c, eff, mapping), per_layer=per_layer, mapping=mapping,
                amplifiers=sum(L['nodes'] for L in per_layer), maps=sum(L['maps'] for L in per_layer),
                I_mean_nA=(float(np.nanmean(I_mean)) * 1e9 if I_mean[0] is not None
                           else (float(I_cfg[1]) if I_cfg else float('nan'))),
                V_eff_V=float(np.mean(V_eff)), params=d.get('parameters'), error=err, key=key, cond=cond,
                run=folder)
    return info, rows


def tau_txt(t):
    return fmt(t, 's') if t else '0 (single conversion)'


def tia_settle_s(c):
    """Nominal settling time of the summing TIAs [s]: t_s, or max(t_RNPU, t_s) when they settle with the RNPUs."""
    t = rng(c['peripherals']['settle_ns'])[1]
    if c.get('tia_settle') == 'with_rnpu':
        t = max(t, rng(c.get('rnpu_settle_ns', 0))[1])
    return t * 1e-9


def timing_label(r):
    """'t_RNPU = 1 µs' (RNPU settling per layer, single conversion) and / or 'τ = 1 µs' (observation window)."""
    parts = ([f"t_RNPU = {fmt(r['t_rnpu'], 's')} per layer"] if r.get('t_rnpu') else []) + \
            ([f"τ = {tau_txt(r['tau'])}"] if r['tau'] or not r.get('t_rnpu') else [])
    return ", ".join(parts)


# aKAN: sensitivity and parameter table
PERIPHERAL_INFO = {   # key: (description, unit)
    'settle_ns': ('settling time of the summing amplifier per layer', 'ns'),
    'sum_amp_pJ': ('summing TIA, energy per evaluation (per node)', 'pJ'),
    'sum_amp_uW': ('summing TIA, power while on (per node)', 'µW'),
    'sum_amp_um2': ('summing TIA, area (per node)', 'µm²'),
    'map_amp_pJ': ('input mapping stage (hidden layers) / source-node amplifier, energy per evaluation', 'pJ'),
    'map_amp_pJ_first': ('input mapping stage of the first layer (DAC range -> electrode range), energy per evaluation', 'pJ'),
    'map_amp_uW': ('input mapping stage, power while on', 'µW'),
    'map_amp_um2': ('input mapping stage / node inverter, area', 'µm²'),
    'ctrl_hold_uW': ('control-voltage buffer, static power (per control)', 'µW'),
    'ctrl_hold_um2': ('control-voltage hold (buffer + switch + capacitor), area', 'µm²'),
    'ctrl_dac_count': ('separate DACs for the control voltages (0: the input DACs write / refresh them)', '-'),
    'ctrl_gain_amp_um2': ('shared gain stage DAC -> control range, used only during refresh, area', 'µm²'),
    'ctrl_dac_pJ': ('control DAC, energy per conversion', 'pJ'),
    'ctrl_dac_um2': ('control DAC, area', 'µm²'),
    'ctrl_refresh_s': ('refresh interval of the control voltages', 's'),
    'ctrl_inferences_per_refresh': ('inferences per refresh of the control voltages', '-'),
    'rnpu_um2': ('RNPU incl. electrodes and routing, area', 'µm²'),
    'gain_um2': ('programmable output gain per RNPU (current divider at virtual ground), area', 'µm²'),
    'dac_pJ': ('input DAC, energy per conversion', 'pJ'),
    'dac_um2': ('input DAC, area', 'µm²'),
    'dac_ns': ('input DAC, conversion time', 'ns'),
    'adc_fom_fJ_per_step': ('output ADC, Walden figure of merit', 'fJ/step'),
    'adc_bits': ('output ADC, resolution', 'bit'),
    'adc_samples_per_point': ('ADC conversions per output and inference (averaged digitally)', '-'),
    'adc_um2': ('output ADC, area', 'µm²'),
    'adc_ns': ('output ADC, conversion time', 'ns'),
}

AMP_INFO = {
    'vdd_V': ('analogue supply of the amplifiers (output swing +-2 V)', 'V'),
    'bits': ('settling accuracy (1/2 LSB) -> n_tc = ln 2^(bits+1)', 'bit'),
    'gm_over_I_eff': ('effective transconductance efficiency (published settling data)', '1/V'),
    'load_fF': ('load capacitance: electrode + wiring + feedback network', 'fF'),
    'hold': ('bias while holding the settled output (dynamic: reduced; full: unchanged)', '-'),
    'hold_nA': ('bias current while holding (> electrode current)', 'nA'),
    'gains': ('closed-loop gains (noise gain = 1 + G)', '-'),
    'tia_noise_gain': ('summing TIA noise gain 1 + C_in/C_f', '-'),
    'tia': ('summing TIA: full scale, output swing, supply, input capacitance per RNPU, wiring, differential', '-'),
    'electrode_half_range_V': ('half range of the RNPU electrode voltages', 'V'),
}


def _nominal_peripherals(per):
    return {k: (rng(v)[1] if k != 'sources' else v) for k, v in per.items()}


def akan_sensitivity(c):
    """One-at-a-time sensitivity: every input at its nominal value except one, moved to its low and high bound
    (peripherals and amplifier_model). -> {tau: [(key, E_low, E_high, A_low, A_high), ...] sorted by energy
    span}, nominal {tau: (E, A)}"""
    am = c.get('amplifier_model')
    am_nom = ({k: (rng(v)[1] if isinstance(v, (list, tuple, int, float)) and not isinstance(v, bool) else v)
               for k, v in am.items()} if am else None)
    base = dict(c, peripherals=_nominal_peripherals(c['peripherals']))
    if am:
        base['amplifier_model'] = am_nom
    _, res0 = akan_estimate(base)
    nominal = {r['tau']: (r['energy'][1], r['area'][1]) for r in res0}
    out = {r['tau']: [] for r in res0}
    cands = [('peripherals', k, v) for k, v in c['peripherals'].items() if k != 'sources']
    if am:
        cands += [('amplifier_model', k, v) for k, v in am.items()
                  if isinstance(v, (list, tuple)) and k not in ('gains',)]
    for group, k, v in cands:
        lo, _, hi = rng(v)
        if lo == hi:
            continue
        vals = []
        for x in (lo, hi):
            cc = dict(base)
            cc[group] = dict(base[group], **{k: x})
            _, res = akan_estimate(cc)
            vals.append({r['tau']: (r['energy'][1], r['area'][1]) for r in res})
        name = k if group == 'peripherals' else f'amp.{k}'
        for tau in out:
            out[tau].append((name, vals[0][tau][0], vals[1][tau][0], vals[0][tau][1], vals[1][tau][1]))
    for tau in out:
        out[tau].sort(key=lambda t: -abs(t[2] - t[1]))
    return out, nominal


def plot_tornado(sens, nominal, out_dir, c, formats=('png', 'pdf', 'svg'), top=10):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for tau, items in sens.items():
        items = [t for t in items if abs(t[2] - t[1]) > 0.005 * nominal[tau][0]][:top]
        if not items:
            continue
        E0 = nominal[tau][0]
        fig, ax = plt.subplots(figsize=(4.2, 0.35 * len(items) + 1.0))
        for i, (k, elo, ehi, _, _) in enumerate(reversed(items)):
            ax.barh(i, elo / E0 - 1, color='#4477AA', height=0.6)
            ax.barh(i, ehi / E0 - 1, color='#EE6677', height=0.6)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([k for k, *_ in reversed(items)], fontsize=7)
        ax.axvline(0, color='0.3', lw=0.8)
        ax.set_xlabel(f'Energy change vs nominal ({fmt(E0, "J")})', fontsize=8)
        ax.set_title(f'aKAN, τ = {tau_txt(tau)}: low (blue) / high (red) bound', fontsize=8)
        ax.tick_params(axis='x', labelsize=7)
        from matplotlib.ticker import PercentFormatter
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        fig.tight_layout()
        tag = fmt(tau, 's').replace(' ', '').replace('µ', 'u')
        for f in formats:
            fig.savefig(os.path.join(out_dir, f'hw_sensitivity_akan_tau{tag}.{f}'), dpi=300)
        plt.close(fig)


def _tex(s):
    return (str(s).replace('µm²', r'$\mu$m$^2$').replace('µ', r'$\mu$').replace('²', '$^2$')
            .replace('_', r'\_').replace('%', r'\%').replace('&', r'\&'))


def parameter_table(c, info):
    """Rows (parameter, description, value, unit, basis/source) of every aKAN input, for a Supplementary table."""
    src = (c['peripherals'].get('sources') or {})
    rows = [] if c.get('power_nW') is None else [
        ('RNPU power', 'average power per RNPU', f"{float(rng(c['power_nW'])[1]):.3g}", 'nW',
         src.get('power_nW', 'assumption'))]
    rows += [] if c.get('power_nW') is not None else [('mean |I| per RNPU', 'mean output current of the active RNPUs', f"{info['I_mean_nA']:.3g}", 'nA',
             'from the trained run' if c.get('current_nA') is None else src.get('current_nA', 'assumption')),
            ('driving voltage', 'largest electrode voltage per RNPU (mean)', f"{info['V_eff_V']:.3g}", 'V',
             'from the trained run' if c.get('voltage_V') is None else src.get('voltage_V', 'assumption'))]
    rows += [
            ('tau', 'observation window of the output (0: a single conversion)',
             ', '.join(tau_txt(float(t)) for t in c['tau_s']), '-',
             src.get('tau_s', 'measured operating point / projection'))]
    if rng(c.get('rnpu_settle_ns', 0))[2] > 0:
        rows += [('t_RNPU', 'settling time of the RNPU outputs in every layer (requirement on future devices)',
                  f"{rng(c['rnpu_settle_ns'])[1]:g}", 'ns', src.get('rnpu_settle_ns', 'projection (requirement)')),
                 ('TIA settling', 'summing TIAs settle ' + ('together with the RNPUs, in max(t_RNPU, t_s)'
                                                          if c.get('tia_settle') == 'with_rnpu' else 'after the RNPUs, in t_s'),
                  c.get('tia_settle', 'separate'), '-', src.get('tia_settle', 'design choice'))]
    am = c.get('amplifier_model') or {}
    am_src = am.get('sources') or {}
    for k, v in am.items():
        if k in ('sources',):
            continue
        desc, unit = AMP_INFO.get(k, (k, '-'))
        if isinstance(v, dict):
            val = ', '.join(f'{a} {b}' for a, b in v.items())
        elif isinstance(v, (list, tuple)):
            lo, nom, hi = rng(v)
            val = f"{lo:.3g}" if lo == hi else f"{lo:.3g}–{hi:.3g}"
        else:
            val = str(v)
        rows.append((f'amp.{k}', desc, val, unit, am_src.get(k, 'PLACEHOLDER: set a source')))
    for k, v in c['peripherals'].items():
        if k == 'sources':
            continue
        desc, unit = PERIPHERAL_INFO.get(k, (k, '-'))
        lo, nom, hi = rng(v)
        val = f"{lo:.3g}" if lo == hi else f"{lo:.3g}–{hi:.3g}"
        rows.append((k, desc, val, unit, src.get(k, 'PLACEHOLDER: set a source')))
    return rows


def write_parameter_table(rows, out_dir):
    md = ["| parameter | description | value | unit | basis / source |", "|---|---|---|---|---|"]
    md += [f"| {a} | {b} | {c_} | {d} | {e} |" for a, b, c_, d, e in rows]
    tex = [r"\begin{tabular}{p{3.0cm}p{5.5cm}llp{5.0cm}}", r"\hline",
           r"Parameter & Description & Value & Unit & Basis / source \\", r"\hline"]
    tex += [" & ".join(_tex(x) for x in r) + r" \\" for r in rows]
    tex += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out_dir, 'hw_akan_parameters.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, 'hw_akan_parameters.tex'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(tex) + "\n")


# itemized breakdown aKAN vs digital MLP
# (block, role, aKAN energy key, aKAN area key, MLP energy key, MLP area key, included, source)
BREAKDOWN_ROWS = [   # role: linear | nonlinear | peripheral (subtotals per role at the end of the table)
    ('RNPUs', 'nonlinear', 'devices', 'devices', None, None, 'Yes', 'run, \\cite{Reza2025}'),
    ('Output gains\n(current dividers)', 'linear', 'output_gains', 'output_gains', None, None, 'Yes',
     '\\cite{BultGeelen1992}'),
    ('Input mapping\nstages', 'linear', 'input_mapping', 'input_mapping', None, None, 'Yes',
     'model, \\cite{Gagliardi2024}'),
    ('TIAs', 'linear', 'summing_amplifiers', 'summing_amplifiers', None, None, 'Yes', 'model, \\cite{Gagliardi2024}'),
    ('MAC units', 'linear', None, None, 'mac_units', 'mac_units', 'Yes', 'synthesis, gate-level power'),
    ('Leakage (MACs)', 'linear', None, None, 'leakage', None, 'Yes', 'synthesis'),
    ('tanh LUT', 'nonlinear', None, None, 'tanh_LUT', 'tanh_LUT', 'Yes', 'synthesis'),
    ('Input DACs', 'peripheral', 'input_DACs', 'input_DACs', None, None, 'Yes', '\\cite{Rubino2019}'),
    ('Input buffers', 'peripheral', 'node_inverters', 'node_inverters', None, None, 'Yes',
     'model, \\cite{Gagliardi2024}'),
    ('Control-voltage\nhold circuits', 'peripheral', 'control_hold', 'control_hold', None, None, 'Yes',
     '\\cite{Sciortino2021,Beloso2023,LPV521}'),
    ('Control refresh', 'peripheral', 'control_refresh', 'control_refresh', None, None, 'Yes', 'input DAC'),
    ('Output ADC', 'peripheral', 'output_ADC', 'output_ADC', None, None, 'Yes', '\\cite{Shen2022}'),
    ('Weight storage', 'peripheral', None, None, 'weight_reads', 'weight_storage', 'Yes', 'registers, \\cite{Pedram2017}'),
    ('Leakage (storage)', 'peripheral', None, None, 'storage_leakage', None, 'Yes', 'synthesis (leakage density)'),
    ('Routing /\nswitch matrix', 'peripheral', None, None, None, None, 'No', '-'),
    ('Control logic /\nclocking', 'peripheral', None, None, None, None, 'No', '-'),
]
ROLES = ('linear', 'nonlinear', 'peripheral')
BREAKDOWN_CAPTION = (r"\textcolor{review}{\textbf{Itemized energy and area breakdown of the aKAN and the digital "
                     r"tanh-MLP for the representative workload considered in Section ``System-level hardware "
                     r"comparison''.}}")


def _fmt_num(x, digits=3):
    if x == 0:
        return '0'
    if abs(x) < 1e-3:
        return '<0.001'
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(',', '\\,')
    return f"{x:.{digits}g}"


def _tex_val(v, unit_mm2=False):
    """Table number: 3 significant digits, x.xx\\cdot10^3 above 1000; mm^2 with 3 decimals."""
    if unit_mm2:
        return f"${v:.3f}$"
    if v == 0:
        return '0'
    if v < 1e-3:
        return '$<0.001$'
    if v < 1e3:
        return f"{v:.3g}"
    e = 6 if v >= 1e6 else 3
    return "$" + f"{v / 10 ** e:.3g}" + r"\cdot10^" + str(e) + "$"


def _pct(v, t):
    return (f"{100 * v / t:.1f}" + r"\%") if (v and t) else r"0\%"


def breakdown_tex(eA, aA, eM, aM, tot, caption, label):
    """LaTeX table: two rows per block (value, share of the total), subtotals per role and the total in
    merged 2x2 cells. MLP area in mm^2, the rest in pJ and um^2."""
    MR = r"\multirow{2}{*}"

    def cells(ke, ka, me, ma, inc):
        r1, r2 = [], []
        for d, k, t, mm2 in ((eA, ke, tot[0], False), (aA, ka, tot[1], False),
                             (eM, me, tot[2], False), (aM, ma, tot[3], True)):
            if inc == 'No' or k is None:
                r1.append(MR + "{-}")
                r2.append('')
                continue
            v = d.get(k, 0.0)
            r1.append(_tex_val(v * 1e-6 if mm2 else v, mm2))
            r2.append(_pct(v, t))
        return r1, r2

    def num(i, v):
        return _tex_val(v * 1e-6 if i == 3 else v, i == 3)

    L = [r"\begin{table}", "\t\\centering", "\t\\caption{" + caption + "}", "\t\\label{" + label + "}", "",
         "\t" + r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}", "", "\t\t" + r"\\",
         "\t\t" + r"\hline",
         "\t\t" + MR + "{Block} & " + MR + r"{Role} & aKAN energy & aKAN area & MLP energy & MLP area \\",
         "\t\t" + r" & & pJ & $\mu$m$^2$ & pJ & mm$^2$ \\", "\t\t" + r"\hline"]
    for name, role, ke, ka, me, ma, inc, src in BREAKDOWN_ROWS:
        r1, r2 = cells(ke, ka, me, ma, inc)
        n1, n2 = name.split('\n', 1) if '\n' in name else (MR + "{" + name + "}", '')
        L.append("\t\t" + " & ".join([n1, MR + "{" + role + "}"] + r1) + r" \\")
        L.append("\t\t" + " & ".join([n2, ''] + r2) + r" \\")
    L.append("\t\t" + r"\hline")
    for role in ROLES:
        rr = [r for r in BREAKDOWN_ROWS if r[1] == role and r[6] == 'Yes']
        vals = [sum(eA.get(r[2], 0) for r in rr if r[2]), sum(aA.get(r[3], 0) for r in rr if r[3]),
                sum(eM.get(r[4], 0) for r in rr if r[4]), sum(aM.get(r[5], 0) for r in rr if r[5])]
        L.append("\t\t" + " & ".join([r"\multicolumn{2}{l}{" + MR + "{Subtotal " + role + "}}"]
                                     + [num(i, v) for i, v in enumerate(vals)]) + r" \\")
        L.append("\t\t" + " & ".join([r"\multicolumn{2}{l}{}"] + [_pct(v, t) for v, t in zip(vals, tot)]) + r" \\")
    L.append("\t\t" + r"\hline")
    L.append("\t\t" + " & ".join([r"\multicolumn{2}{l}{" + MR + "{Total}}"]
                                 + [MR + "{" + num(i, v) + "}" for i, v in enumerate(tot)]) + r" \\")
    L.append("\t\t" + " & ".join([r"\multicolumn{2}{l}{}", '', '', '', '']) + r" \\")
    L += ["\t\t" + r"\hline", "\t" + r"\end{tabular*}", r"\end{table}"]
    return L


def write_breakdown(ak_row, mlp_info, out_dir, label=''):
    """Supplementary table: energy (pJ, %) and area (µm², %) per block for the aKAN (nominal) and the digital MLP."""
    eA = {k: v[1] * 1e12 for k, v in ak_row['parts'].items()}
    aA = {k: v[1] * 1e6 for k, v in ak_row['area_parts'].items()}
    eM = {k: v * 1e12 for k, v in mlp_info['parts'].items()}
    aM = {k: v * 1e6 for k, v in mlp_info['area_parts'].items()}
    tot = [sum(eA.values()), sum(aA.values()), sum(eM.values()), sum(aM.values())]

    def cell(d, k, t, tex):
        if k is None:
            return '-'
        v = d.get(k, 0.0)
        pct = 100 * v / t if t else 0
        if not v:
            return '0'
        pc = '\\%' if tex else '%'
        txt = f"{_fmt_num(v)} ({pct:.1f}{pc})"
        return txt if tex else txt.replace('\\,', ',')
    rows_tex, rows_md, rows_csv = [], [], []
    for name, role, ke, ka, me, ma, inc, src in BREAKDOWN_ROWS:
        cA = [cell(eA, ke, tot[0], True), cell(aA, ka, tot[1], True), cell(eM, me, tot[2], True),
              cell(aM, ma, tot[3], True)]
        if inc == 'No':
            cA = ['-', '-', '-', '-']
        rows_tex.append(" & ".join([name, role] + cA + [inc, src]) + r" \\")
        cM = [cell(eA, ke, tot[0], False), cell(aA, ka, tot[1], False), cell(eM, me, tot[2], False),
              cell(aM, ma, tot[3], False)] if inc == 'Yes' else ['-'] * 4
        rows_md.append("| " + " | ".join([name.replace(chr(10), " "), role] + cM + [inc, src.replace('\\', '\\')]) + " |")
        vals = [(eA.get(ke, 0) if ke else ''), (aA.get(ka, 0) if ka else ''), (eM.get(me, 0) if me else ''),
                (aM.get(ma, 0) if ma else '')]
        rows_csv.append(",".join([name.replace(chr(10), " "), role] + [str(v) for v in vals] + [inc]))
    sub_tex, sub_md = [], []
    for role in ROLES:
        rr = [r for r in BREAKDOWN_ROWS if r[1] == role and r[6] == 'Yes']
        vals = [sum(eA.get(r[2], 0) for r in rr if r[2]), sum(aA.get(r[3], 0) for r in rr if r[3]),
                sum(eM.get(r[4], 0) for r in rr if r[4]), sum(aM.get(r[5], 0) for r in rr if r[5])]
        cells = [f"{_fmt_num(v)} ({100 * v / t:.1f}" + "{}" + ")" if (v and t) else '0' for v, t in zip(vals, tot)]
        sub_tex.append(" & ".join([f"Subtotal {role}", ''] + [x.format('\\%') for x in cells] + ['', '']) + r" \\")
        sub_md.append("| " + " | ".join([f"Subtotal {role}", ''] + [x.format('%').replace('\\,', ',') for x in cells]
                                        + ['', '']) + " |")
    tex = breakdown_tex(eA, aA, eM, aM, tot, BREAKDOWN_CAPTION, 'tab:comp_tech')
    md = [f"Itemized breakdown {label} (nominal values)\n",
          "| block | role | aKAN energy (pJ, %) | aKAN area (µm², %) | MLP energy (pJ, %) | MLP area (µm², %) | "
          "included | source |", "|---|---|---|---|---|---|---|---|"] + rows_md + sub_md + [
          "| Total | | " + " | ".join(f"{_fmt_num(t).replace(chr(92) + ',', ',')} (100%)" for t in tot) + " | | |"]
    with open(os.path.join(out_dir, 'hw_breakdown.tex'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(tex) + "\n")
    with open(os.path.join(out_dir, 'hw_breakdown.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, 'hw_breakdown.csv'), 'w', encoding='utf-8') as fh:
        fh.write("block,role,akan_energy_pJ,akan_area_um2,mlp_energy_pJ,mlp_area_um2,included\n")
        fh.write("\n".join(rows_csv) + "\n")
    return md


# digital calibration (OpenROAD reports)
def digital_calibration(c):
    """Energy per active cycle, leakage and area of one SIMD MAC unit from OpenROAD reports (or the config)."""
    cal = dict(c)
    folder = c.get('reports')
    if folder:
        from common.paths import find_file
        folder = find_file(folder)
        rpt = open(os.path.join(folder, f"{c['design']}_6_finish.rpt"), encoding='utf-8', errors='replace').read()
        # power: the VCD-annotated report if there is one (hw_calibration/vcd_power), else the flow's (vector-less)
        vcd = os.path.join(folder, f"{c['design']}_power_vcd.rpt")
        use_vcd = c.get('power_report', 'auto') != 'default' and os.path.isfile(vcd)
        prpt = open(vcd, encoding='utf-8', errors='replace').read() if use_vcd else rpt
        if use_vcd and 'differs from SDC clock period' in prpt:
            print(f"WARNING: {vcd}: the VCD clock period differs from the SDC clock (time base of the testbench "
                  f"wrong), so its activities are not usable; using the flow's vector-less power instead")
            use_vcd, prpt = False, rpt
        if '==== power ====' in prpt:
            prpt = prpt.split('==== power ====', 1)[1]
        m = re.search(r'^Total\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)', prpt, re.M)  # internal switching leakage total [W]
        cal['power_W'], cal['leakage_W'] = float(m.group(4)), float(m.group(3))
        cal['activity'] = ('VCD-annotated (' + os.path.basename(vcd) + ')') if use_vcd else c.get(
            'activity', 'OpenROAD default switching activity (vector-less)')
        m = re.search(r'period_min = ([\d.]+) fmax = ([\d.]+)', rpt)
        if m:
            cal['fmax_MHz'] = float(m.group(2))
        ar = open(os.path.join(folder, f"{c['design']}_area.txt"), encoding='utf-8').read()
        cal['area_um2'] = float(re.search(r'Cell area:\s*([\d.]+)', ar).group(1))
    if c.get('unit_area_um2'):        # e.g. standard-cell area without filler / tap cells
        cal['area_um2'] = float(c['unit_area_um2'])
    T = float(c['clock_period_ns']) * 1e-9
    cal['E_cycle_J'] = (cal['power_W'] - cal['leakage_W']) * T          # one unit, one active cycle
    cal['E_mac_J'] = cal['E_cycle_J'] / int(c['lanes'])
    cal['T_s'] = T
    return cal


def horowitz_read_pJ(words, bits, table):
    """Energy of one read of a `bits`-bit word from a memory of `words` words, 45 nm: log-log interpolation in the
    memory size of the 16-bit read energies of Pedram, Horowitz et al. (2017), Table I (16- and 64-word register
    files, 4K- and 32K-word SRAMs), scaled linearly with the word width. Below the smallest size: its value; above
    the largest: the last slope continued."""
    pts = sorted((float(k), float(v)) for k, v in table.items())
    x = np.log([p[0] for p in pts])
    y = np.log([p[1] for p in pts])
    lw = math.log(max(float(words), 1.0))
    if lw <= x[0]:
        e = math.exp(y[0])
    elif lw >= x[-1]:
        e = math.exp(y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (lw - x[-1]))
    else:
        e = math.exp(float(np.interp(lw, x, y)))
    return e * bits / 16.0


def storage(words, bits, c, cal=None, units=1):
    """Weight / coefficient storage: area [µm²], energy per word read [J], memory size per read [words] and
    leakage power [W].
    read_energy: auto (as before: registers 0, sram sram_read_pJ_per_word) | none | fixed (sram_read_pJ_per_word) |
    horowitz (45 nm values interpolated in the memory size, see horowitz_read_pJ). The memory read from is
    bank_words: null = one memory with all words | per_unit = one local memory per unit holding the words that unit
    uses (words / units) | an integer = banks of that many words. leakage: none | area_density (storage area x
    leakage per area of the synthesised MAC unit, same technology)."""
    typ = c.get('type', 'registers')
    A = words * bits * float(c['dff_um2'] if typ == 'registers' else c['sram_um2_per_bit'])
    mode = str(c.get('read_energy', 'auto')).lower()
    if mode == 'auto':
        mode = 'none' if typ == 'registers' else 'fixed'
    bw = c.get('bank_words')
    if bw is None or bw == 0:
        size = int(words)
    elif str(bw).lower() == 'per_unit':
        size = int(math.ceil(words / max(int(units), 1)))
    else:
        size = int(min(words, int(bw)))
    if mode == 'none':
        E = 0.0
    elif mode == 'fixed':
        E = float(c['sram_read_pJ_per_word']) * 1e-12
    elif mode == 'horowitz':
        E = horowitz_read_pJ(size, bits, c['horowitz_16bit_pJ']) * 1e-12
    else:
        raise ValueError("digital.storage.read_energy must be auto, none, fixed or horowitz")
    lk = str(c.get('leakage', 'none')).lower()
    P_leak = A * cal['leakage_W'] / cal['area_um2'] if (lk == 'area_density' and cal) else 0.0
    return A, E, size, P_leak


def storage_text(dc, cal=None):
    """One line on the storage model for the report."""
    c = dc['storage']
    mode = str(c.get('read_energy', 'auto')).lower()
    t = f"storage {c.get('type', 'registers')}, read energy {mode}"
    if mode == 'horowitz':
        t += (" (45 nm, Pedram, Horowitz et al. 2017, Table I, 16-bit reads: "
              + ", ".join(f"{int(k)} words {v} pJ" for k, v in sorted(c['horowitz_16bit_pJ'].items(), key=lambda q: float(q[0])))
              + "; interpolated log-log in the memory size, scaled with the word width"
              + ("; one memory with all words" if not c.get('bank_words')
                 else "; one local memory per unit" if str(c['bank_words']).lower() == 'per_unit'
                 else f"; banks of {c['bank_words']} words") + ")")
    if str(c.get('leakage', 'none')).lower() == 'area_density' and cal:
        t += (f", leakage {cal['leakage_W'] / cal['area_um2'] * 1e9:.3g} nW/µm² x storage area (leakage density of the "
              "synthesised unit)")
    else:
        t += ", leakage not included"
    if c.get('horowitz_mac16_pJ'):
        t += (f". Reference: 16-bit MAC ≈ {c['horowitz_mac16_pJ']} pJ in the same table (add + multiply), vs "
              f"{fmt(cal['E_mac_J'], 'J') if cal else '-'} per MAC from the synthesis")
    return t


def units_for(width_list, c):
    u = c.get('units', 'layer_parallel')
    return max(width_list) if u == 'layer_parallel' else int(u)


# digital MLP
def mlp_digital_estimate(c, cal, dc):
    d, folder = load_run(c['run'])
    layers = d['architecture']['layers']
    lanes, ovh = int(cal['lanes']), int(cal['overhead_cycles'])
    P = units_for(layers[1:], dc)
    cycles, unit_cycles, macs = 0, 0, 0
    for li, (a, b) in enumerate(zip(layers[:-1], layers[1:])):
        per_neuron = math.ceil(a / lanes) + ovh
        hidden = li < len(layers) - 2                     # activation (LUT) after hidden layers only
        cycles += math.ceil(b / P) * per_neuron + (int(dc['activation_cycles']) if hidden else 0)
        unit_cycles += b * per_neuron
        macs += a * b
    n_hidden = sum(layers[1:-1])
    bits = int((d['architecture'].get('word_bits') or dc['word_bits']))
    words = sum(a * b + b for a, b in zip(layers[:-1], layers[1:]))
    A_st, E_read, mem_words, P_leak_st = storage(words, bits, dc['storage'], cal, units=P)
    lut_E, lut_A = rng(dc['lut_pJ']), rng(dc['lut_um2'])
    latency = (cycles * cal['T_s'],) * 3
    E_units = unit_cycles * cal['E_cycle_J']
    E_leak = P * cal['leakage_W'] * latency[1]
    E_leak_st = P_leak_st * latency[1]
    energy = add((E_units + E_leak + words * E_read + E_leak_st,) * 3, tri(lambda e: n_hidden * e * 1e-12, lut_E))
    area = add((P * cal['area_um2'] + A_st,) * 3, tri(lambda a: P * a, lut_A))
    area = tuple(a * 1e-6 for a in area)
    err, key, cond = test_error(d, c.get('metric', 'clean'))
    info = dict(layers=layers, units=P, macs=macs, cycles=cycles, unit_cycles=unit_cycles, words=words, bits=bits,
                params=d.get('parameters'), error=err, key=key, cond=cond, run=folder,
                reads=words, E_read=E_read, mem_words=mem_words,
                parts=dict(mac_units=E_units, leakage=E_leak, weight_reads=words * E_read,
                           storage_leakage=E_leak_st, tanh_LUT=n_hidden * lut_E[1] * 1e-12),
                area_parts=dict(mac_units=P * cal['area_um2'] * 1e-6, tanh_LUT=P * lut_A[1] * 1e-6,
                                weight_storage=A_st * 1e-6))
    return info, dict(energy=energy, latency=latency, area=area)


# spline KAN on the same digital units
def spline_kan_estimate(c, cal, dc):
    """Digital spline KAN on a narrow version of the synthesised MAC unit.

    The unit has `lanes` MAC lanes (config spline_kan.lanes, default 1): one lane of the calibrated SIMD unit, i.e.
    energy per cycle, leakage and area scaled by lanes / calibrated lanes (an idle lane with constant operands
    hardly switches, so only active lanes are charged). Per edge: normalisation to the local coordinate of the
    interval (1 MAC), Horner on the piecewise cubic of that interval (k MACs, coefficients converted offline from
    the B-spline basis). Base branch w_b SiLU(x) (config spline_kan.silu): 'fold' (default) = fitted into the cubic of
    every interval offline (no extra cost; spline_kan/eval_fixed_point.py checks the accuracy), 'lut' = 1 SiLU LUT
    read + 1 MAC."""
    d, folder = load_run(c['run'])
    arch = d['architecture']
    layers, G, k = arch['layers'], int(arch.get('grid', 5)), int(arch.get('k', 3))
    lanes_cal, ovh = int(cal['lanes']), int(cal['overhead_cycles'])
    lanes = int(c.get('lanes', 1))
    f = lanes / lanes_cal                                   # fraction of the calibrated unit
    P = int(c.get('units', 1))                              # number of units (default 1: the network is tiny)
    silu_lut = str(c.get('silu', 'fold')) == 'lut'
    mac_edge = k + 1 + (1 if silu_lut else 0)              # normalisation t = x (1/h_m) + c_m (1) + Horner (k)
    extra = int(c.get('extra_cycles_per_edge', 1))          # interval search (comparisons) + addition into the node
    cycles, unit_cycles, edges = 0, 0, 0
    for a, b in zip(layers[:-1], layers[1:]):
        per_node = math.ceil(a / lanes) * (mac_edge + extra) + ovh   # lanes take one incoming edge each
        cycles += math.ceil(b / P) * per_node
        unit_cycles += b * per_node
        edges += a * b
    bits = int(dc['word_bits'])
    n_inputs = sum(layers[:-1])                            # knots are per input (shared by its outgoing edges)
    words = (edges * (G * (k + 1) + (1 if silu_lut else 0))   # per edge: G intervals x (k+1) coefficients (+ w_b)
             + n_inputs * (3 * G + 1))                      # per input: G+1 knots, G values 1/h_m, G values c_m
    reads = edges * (k + 1 + 2 + (1 if silu_lut else 0))    # coefficients + 1/h_m + c_m of the interval (+ w_b)
    A_st, E_read, mem_words, P_leak_st = storage(words, bits, dc['storage'], cal, units=P)
    lut_E, lut_A = (rng(dc['lut_pJ']), rng(dc['lut_um2'])) if silu_lut else ((0.0,) * 3, (0.0,) * 3)
    latency = (cycles * cal['T_s'],) * 3
    E_units = unit_cycles * cal['E_cycle_J'] * f
    E_leak = P * cal['leakage_W'] * f * latency[1]
    E_leak_st = P_leak_st * latency[1]
    energy = add((E_units + E_leak + reads * E_read + E_leak_st,) * 3, tri(lambda e: edges * e * 1e-12, lut_E))
    # one edge evaluation alone (the nonlinear function): its MAC cycles + its coefficient reads
    E_edge_arith = (mac_edge + extra) * cal['E_cycle_J'] * f
    E_edge_read = (reads / max(edges, 1)) * E_read
    A_unit = P * cal['area_um2'] * f
    area = add((A_unit + A_st,) * 3, tri(lambda a: P * a, lut_A))
    area = tuple(a * 1e-6 for a in area)
    err, key, cond = test_error(d, c.get('metric', 'clean'))
    info = dict(layers=layers, grid=G, k=k, units=P, lanes=lanes, silu='lut' if silu_lut else 'fold', extra=extra, edges=edges, macs=edges * mac_edge, cycles=cycles,
                unit_cycles=unit_cycles, words=words, bits=bits, params=d.get('parameters'), error=err, key=key,
                cond=cond, run=folder, reads=reads, E_read=E_read, mem_words=mem_words,
                E_edge_arith=E_edge_arith, E_edge_read=E_edge_read,
                parts=dict(mac_units=E_units, leakage=E_leak, coefficient_reads=reads * E_read,
                           storage_leakage=E_leak_st, SiLU_LUT=edges * lut_E[1] * 1e-12),
                area_parts=dict(mac_units=A_unit * 1e-6, coefficient_storage=A_st * 1e-6, SiLU_LUT=P * lut_A[1] * 1e-6))
    return info, dict(energy=energy, latency=latency, area=area)


# HERMES (published figures)
def hermes_estimate(c):
    d, folder = load_run(c['run'])
    layers = d['architecture']['layers']
    h = c['chip']
    mode = c.get('mode', '4-phase')
    R, C = int(h['rows']), int(h['cols'])
    cores = [math.ceil(a / R) * math.ceil(b / C) for a, b in zip(layers[:-1], layers[1:])]
    macs = sum(a * b for a, b in zip(layers[:-1], layers[1:]))
    E_mvm = float(h['E_mvm_all_cores_uJ'][mode]) * 1e-6 / int(h['n_cores'])      # one core, one MVM
    eff = float(h['TOPS_W'][mode]) * 1e12
    E_layer_core = float(h['E_layer_with_digital_uJ'][mode]) * 1e-6 / int(h['layer_cores'])
    L = len(cores)
    single = bool(c.get('single_core', False)) and macs <= R * C     # larger networks: one core per layer
    # MVMs per inference: one per core and layer; with single_core, all layers are stored on one core in
    # disjoint blocks and evaluated one after another (one full-core MVM per layer, energy not scaled down
    # for the partial use of the array)
    n_mvm = L if single else sum(cores)
    n_cores = 1 if single else sum(cores)
    energy = (2 * macs / eff, n_mvm * E_mvm, n_mvm * E_layer_core)
    latency = (L * float(h['t_mvm_ns'][mode]) * 1e-9, L * float(h['t_mvm_ns'][mode]) * 1e-9,
               L * float(h['t_layer_with_digital_ns'][mode]) * 1e-9)
    A_mvm, A_core = float(h['mvm_area_mm2']), float(h['core_area_mm2'])
    area = (macs / (R * C) * A_mvm, n_cores * A_mvm, n_cores * A_core)
    err, key, cond = test_error(d, c.get('metric', 'clean'))
    info = dict(layers=layers, cores=cores, single_core=single, n_cores=n_cores, n_mvm=n_mvm, macs=macs, mode=mode,
                E_mvm=E_mvm, E_layer_core=E_layer_core,
                params=d.get('parameters'), error=err, key=key, cond=cond, run=folder)
    return info, dict(energy=energy, latency=latency, area=area)


def edge_cost_section(ak, ak_row, sk, c, out_dir):
    """Energy of one edge-function evaluation (nominal): aKAN vs digital spline KAN, (i) the nonlinear function alone
    (aKAN: the RNPUs of the edge over the inference; spline: the MAC cycles and coefficient reads of the edge), (ii) with
    the storage of its parameters (aKAN: + the hold circuits of its control voltages), (iii) the whole system per
    edge. Saved as hw_edge_cost.csv."""
    n_edges_ak = sum(L['edges'] for L in ak['per_layer'])
    p = ak_row['parts']
    E_dev = p['devices'][1] / n_edges_ak
    E_store_ak = (p['control_hold'][1] + p['control_refresh'][1]) / n_edges_ak
    E_tot_ak = ak_row['energy'][1] / n_edges_ak
    E_ar, E_rd = sk['E_edge_arith'], sk['E_edge_read']
    E_tot_sk = sum(sk['parts'].values()) / max(sk['edges'], 1)
    rows = [('nonlinear function alone', E_dev, E_ar + E_rd,
             'aKAN: RNPUs of one edge over the inference; spline: MAC cycles + coefficient reads of one edge'),
            ('  of which arithmetic / reads', None, None,
             f"spline: arithmetic {fmt(E_ar, 'J')}, coefficient reads {fmt(E_rd, 'J')}"),
            ('+ parameter storage', E_dev + E_store_ak, E_ar + E_rd + sk['parts']['storage_leakage'] / max(sk['edges'], 1),
             'aKAN: + control-voltage hold and refresh; spline: + storage leakage'),
            ('whole system per edge', E_tot_ak, E_tot_sk, 'total energy / number of edges')]
    L = ["## Cost of one edge-function evaluation (nominal)\n",
         f"aKAN: {n_edges_ak} edges of {ak['edge_size']} RNPUs, {timing_label(ak_row)} (the RNPU energy is its "
         f"static power over the inference, {fmt(ak_row['latency'][1], 's')}). Spline KAN: {sk['edges']} edges, "
         f"{sk['macs'] // max(sk['edges'], 1) + sk['extra']} unit cycles and {sk['reads'] // max(sk['edges'], 1)} word reads per edge.\n",
         "| per edge | aKAN | spline KAN | note |", "|---|---|---|---|"]
    for name, a, b, note in rows:
        if a is None:
            L.append(f"| {name} | | | {note} |")
        else:
            L.append(f"| {name} | {fmt(a, 'J')} | {fmt(b, 'J')} | {note} |")
    L.append("")
    with open(os.path.join(out_dir, 'hw_edge_cost.csv'), 'w', encoding='utf-8') as fh:
        fh.write("quantity,akan_J,spline_kan_J,note\n")
        for name, a, b, note in rows:
            if a is not None:
                fh.write(f"{name.strip()},{a:.6g},{b:.6g},\"{note}\"\n")
        fh.write(f"spline arithmetic per edge,,{E_ar:.6g},\n")
        fh.write(f"spline coefficient reads per edge,,{E_rd:.6g},\n")
    return L


def run(config_path=CONFIG_PATH):
    from common.reporting import load_yaml, find_config, make_out_dir
    cfg = load_yaml(find_config(config_path, __file__))
    fam = cfg.get('families') or {}
    akan_rows = None
    global SHOW_RANGES
    SHOW_RANGES = bool(cfg.get('show_ranges', True))
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'hw_compare'))
    rows, md = [], [f"# Energy, latency and area per inference\n", f"Task: {cfg.get('task', '-')}\n",
                    "System boundary: digital input to digital output of one inference, including converters and "
                    "digital processing; excluded: training, one-time programming of weights and control voltages, "
                    "off-chip I/O, routing and system control. Each family at its own technology (column 'basis'). "
                    "Ranges: (low–high) from the bounds of the inputs; the value before them is the nominal one.\n"]

    def err_txt(i):
        return '-' if i['error'] is None else f"{i['error']:.4g} ({i['cond']})"

    ak_info = None
    if fam.get('akan', {}).get('run'):
        c = fam['akan']
        info, res = akan_estimate(c)
        ak_info = info
        md += ["## aKAN (projection, no technology node)\n",
               f"- run: `{info['run']}`; effective KAN {info['layers']}, {info['rnpus']} RNPUs, {info['controls']} "
               f"control voltages, input mapping {info['mapping']} ({info['maps']} mapping stages), "
               f"{info['amplifiers']} summing amplifiers (one per node)",
               (f"- RNPU power {float(rng(c['power_nW'])[1]):.3g} nW per device (fixed average)"
                if c.get('power_nW') is not None else
                f"- mean |I| per RNPU {info['I_mean_nA']:.3g} nA, driving voltage {info['V_eff_V']:.3g} V "
                f"(from the run; P_RNPU = |I| V)"),
               "- continuous analogue chain: all RNPUs of a layer in parallel, the hidden layers drive the next layer "
               "directly (not sampled); the RNPU outputs settle in t_RNPU in every layer; the output is observed during "
               "tau (0: a single conversion); all stages stay biased until then",
               "",
               "Continuous analogue chain: t_inf = t_DAC + t_s + L (t_s + t_RNPU + t_TIA) + tau + t_ADC (input buffer, then per "
               "layer input mapping, RNPU outputs and summing TIA, t_TIA = t_s; with the TIA settling together with the RNPUs: "
               "L (t_s + max(t_RNPU, t_s)); only the output is observed, during tau). E = sum_RNPU |I| V t_inf + "
               "sum_stages [E_settle + hold until the end of tau] + N_ctrl P_hold t_inf "
               "+ N_ctrl E_ctrlDAC t_inf / t_refresh + N_in E_DAC + N_out N_samples FoM 2^bits;  A = N_RNPU (A_RNPU + A_gain) + N_amp A_amp + N_map A_map "
               "+ N_ctrl A_hold + N_ctrlDAC A_ctrlDAC + N_in A_DAC + N_out A_ADC  (E_amp, E_map: energy per evaluation; "
               "older configs: P x on-time)",
               (lambda t: (f"- summing TIA per node: R_f = {t['swing_V'] / (t['full_scale_nA'] * 1e-9) / 1e6:.2f} MOhm "
                           f"(+-{t['full_scale_nA']} nA -> +-{t['swing_V']} V), C_f = "
                           f"{tia_settle_s(c) / math.log(2 ** (int(c['amplifier_model'].get('bits', 10)) + 1)) / (t['swing_V'] / (t['full_scale_nA'] * 1e-9)) * 1e15:.1f} fF "
                           f"(settling {fmt(tia_settle_s(c), 's')}); hidden mapping gain "
                           f"{float(c['amplifier_model'].get('electrode_half_range_V', 2.0)) / t['swing_V']:.2f}"
                           + ("; fully differential (signed output gains: + and - summing lines)" if t.get('differential') else "")
                           + "\n")
                if t else "")((c.get('amplifier_model') or {}).get('tia')),
               f"- signed input mapping: {info['inverters']} source-node amplifiers ("
               + ("buffers after the input DACs; signs by inverting / non-inverting mapping stages)"
                  if c.get('node_inverters') == 'inputs' else "inverters giving -x of every source node)"),
               f"- control voltages: {info['controls']} held (capacitor + low-leakage switch + buffer each), written "
               f"and refreshed by " + (f"{info['control_dacs']} shared DAC(s)" if info['control_dacs'] else
                                        ("the input DACs through a shared gain stage" if "ctrl_gain_amp_um2" in c["peripherals"] else "an input DAC through a first-layer mapping stage")) + "\n",
               "| peripheral parameter | value | source |", "|---|---|---|"]
        src = (c['peripherals'].get('sources') or {})
        for k_, v in c['peripherals'].items():
            if k_ != 'sources':
                md.append(f"| {k_} | {v} | {src.get(k_, 'placeholder: set from a reference')} |")
        md.append("")
        write_parameter_table(parameter_table(c, info), out)
        if cfg.get('sensitivity', True):
            sens, nom = akan_sensitivity(c)
            plot_tornado(sens, nom, out, c, formats=cfg.get('formats', ['png', 'pdf', 'svg']))
            with open(os.path.join(out, 'hw_sensitivity_akan.csv'), 'w', encoding='utf-8') as fh:
                fh.write('tau_s,parameter,energy_J_at_low,energy_J_at_high,area_mm2_at_low,area_mm2_at_high,'
                         'energy_J_nominal,area_mm2_nominal\n')
                for tau, items in sens.items():
                    for k_, elo, ehi, alo, ahi in items:
                        fh.write(f"{tau},{k_},{elo:.6g},{ehi:.6g},{alo:.6g},{ahi:.6g},{nom[tau][0]:.6g},"
                                 f"{nom[tau][1]:.6g}\n")
            md.append("Sensitivity (one parameter at its low / high bound, all others nominal; largest energy "
                      "effects first):\n")
            for tau, items in sens.items():
                md.append(f"- τ = {tau_txt(tau)}: " + "; ".join(
                    f"{k_} {(elo / nom[tau][0] - 1) * 100:+.0f}% / {(ehi / nom[tau][0] - 1) * 100:+.0f}%"
                    for k_, elo, ehi, *_ in items[:6]))
            md.append("")
        akan_rows = res
        for r in res:
            label = f"aKAN, {timing_label(r)}"
            md += [f"**{timing_label(r)}**: energy {frange(r['energy'], 'J')}, latency "
                   f"{frange(r['latency'], 's')}, area {frange(r['area'], 'mm²')}",
                   "  energy breakdown (nominal): " + ", ".join(f"{k_} {fmt(v[1], 'J')}" for k_, v in r['parts'].items()),
                   f"  summing TIAs settle in {fmt(r['t_tia'], 's')}"
                   + (" together with the RNPUs" if r['tia_with_rnpu'] else "")
                   + f"; readout noise bandwidth B_n = n_tc / (4 t_TIA) = {r['noise_bw_Hz'] / 1e6:.3g} MHz "
                     "(for the projected noise, Supplementary Text 1)",
                   ""]
            rows.append(dict(family=label, design=f"{info['layers']} E{info['edge_size']}",
                             parameters=info['params'], units=f"{info['rnpus']} RNPUs", error=err_txt(info),
                             energy=r['energy'], latency=r['latency'], area=r['area'],
                             basis=f"projection ({timing_label(r)}), peripherals from literature"))

    cal, sk_info = None, None
    if (fam.get('mlp_digital', {}).get('run') or fam.get('spline_kan', {}).get('run')):
        cal = digital_calibration(cfg['digital']['calibration'])
        dc = cfg['digital']
        md += ["## Digital calibration (one SIMD MAC unit)\n",
               f"- design `{cal['design']}` ({cal['lanes']} MAC lanes, 16-bit, accumulator 40 bit), "
               f"{cal.get('technology', 'NanGate45')}, clock {cal['clock_period_ns']} ns "
               f"(fmax {cal.get('fmax_MHz', '-')} MHz); OpenROAD: total power {cal['power_W'] * 1e3:.4g} mW, "
               f"leakage {cal['leakage_W'] * 1e3:.3g} mW, cell area {cal['area_um2']:.0f} µm²",
               f"- energy per active unit cycle (P_total - P_leak) T = {fmt(cal['E_cycle_J'], 'J')} "
               f"= {fmt(cal['E_mac_J'], 'J')} per MAC; {cal['overhead_cycles']} overhead cycles per neuron",
               f"- power analysis activity: {cal.get('activity', 'OpenROAD default (vector-less)')}",
               f"- units: {dc.get('units', 'layer_parallel')}; LUT {dc['lut_pJ']} pJ / {dc['lut_um2']} µm² "
               f"({dc.get('lut_source', 'placeholder')})",
               f"- {storage_text(dc, cal)}", ""]
    if fam.get('mlp_digital', {}).get('run'):
        info, r = mlp_digital_estimate(fam['mlp_digital'], cal, cfg['digital'])
        md += ["## Digital MLP (16-bit fixed point, tanh LUT)\n",
               f"- run: `{info['run']}`; MLP {info['layers']}, {info['macs']} MACs, {info['units']} SIMD units, "
               f"{info['cycles']} cycles, {info['words']} words x {info['bits']} bit; {info['reads']} word reads per "
               f"inference from a memory of {info['mem_words']} words, {fmt(info['E_read'], 'J')} per read",
               "E = N_unit-cycles E_cycle + P_units P_leak t + N_hidden E_LUT (+ weight reads);  "
               "t = sum_layers ceil(n_out / P) (ceil(n_in / lanes) + overhead) T;  "
               "A = P (A_unit + A_LUT) + words bits A_bit",
               f"- energy {frange(r['energy'], 'J')}, latency {frange(r['latency'], 's')}, area {frange(r['area'], 'mm²')}",
               "  breakdown: " + ", ".join(f"{k_} {fmt(v, 'J')}" for k_, v in info['parts'].items()), ""]
        rows.append(dict(family='Digital MLP', design=str(info['layers']), parameters=info['params'],
                         units=f"{info['macs']} MACs", error=err_txt(info), **r,
                         basis=f"{cal.get('technology', 'NanGate45')} synthesis-calibrated model"))
        if akan_rows:                                  # itemized aKAN vs digital MLP (Supplementary table)
            md += write_breakdown(akan_rows[0], info, out,
                                  label=f"(aKAN, {timing_label(akan_rows[0])}, vs digital MLP)") + [""]
    if fam.get('spline_kan', {}).get('run'):
        info, r = spline_kan_estimate(fam['spline_kan'], cal, cfg['digital'])
        md += ["## Spline KAN on a narrow version of the calibrated unit (not synthesised)\n",
               f"- run: `{info['run']}`; KAN {info['layers']}, grid G = {info['grid']}, order k = {info['k']}, "
               f"{info['edges']} edges, {info['macs']} MACs, {info['units']} unit(s) of {info['lanes']} lane(s) "
               f"(energy per cycle, leakage and area = {info['lanes']}/{cal['lanes']} of the calibrated unit), "
               f"{info['cycles']} cycles, {info['words']} stored words; {info['reads']} word reads per inference "
               f"from a memory of {info['mem_words']} words, {fmt(info['E_read'], 'J')} per read",
               "per edge: normalisation t = x (1/h_m) + c_m with c_m = -g_m/h_m (1 MAC) + Horner on the cubic of the "
               f"interval (k MACs) + {info['extra']} cycle(s) for the interval search (comparisons with the knots) and "
               "the addition into the node; "
               + ("w_b SiLU from a LUT (1 read + 1 MAC)" if info['silu'] == 'lut' else
                  "w_b SiLU fitted into the cubics offline (no LUT)")
               + "; stored (16-bit words): G (k+1) coefficients per edge, G+1 knots, G values 1/h_m and G values c_m per input; the incoming edges of a node share the "
               "unit's lanes",
               f"- energy {frange(r['energy'], 'J')}, latency {frange(r['latency'], 's')}, area {frange(r['area'], 'mm²')}",
               "  breakdown: " + ", ".join(f"{k_} {fmt(v, 'J')}" for k_, v in info['parts'].items()),
               "  area: " + ", ".join(f"{k_} {fmt(v, 'mm²')}" for k_, v in info['area_parts'].items()), ""]
        sk_info = info
        rows.append(dict(family='Spline KAN (digital)', design=f"{info['layers']} G{info['grid']}",
                         parameters=info['params'], units=f"{info['macs']} MACs", error=err_txt(info), **r,
                         basis=f"{info['lanes']}-lane unit scaled from the {cal.get('technology', 'NanGate45')} calibration"))
    if fam.get('hermes', {}).get('run'):
        info, r = hermes_estimate(fam['hermes'])
        h = fam['hermes']['chip']
        md += ["## HERMES (published figures, 14 nm, " + info['mode'] + ")\n",
               f"- run: `{info['run']}`; MLP {info['layers']}, {info['macs']} MACs; "
               + (f"all layers on one core ({info['macs']} of {h['rows']}x{h['cols']} cells), evaluated layer by "
                  f"layer: {info['n_mvm']} MVMs" if info['single_core'] else
                  f"cores per layer {info['cores']}: {info['n_mvm']} MVMs"),
               f"- E_MVM per core = {fmt(info['E_mvm'], 'J')}; per core and layer with digital processing "
               f"{fmt(info['E_layer_core'], 'J')} ({h.get('source', 'Le Gallo et al., Nat. Electron. 2023')})",
               "- energy: low = 2 N_MAC / efficiency, nominal = N_MVM E_MVM (full-core MVM energy, not scaled for "
               "partial use of the array), high = N_MVM E_layer (with digital); latency: L t_MVM (low, nominal) to "
               "L t_layer (high); area: weights / 256² A_MVM (low), N_cores A_MVM (nominal), N_cores A_core (high). "
               "No activation included.",
               f"- energy {frange(r['energy'], 'J')}, latency {frange(r['latency'], 's')}, area {frange(r['area'], 'mm²')}",
               ""]
        rows.append(dict(family='HERMES-like MLP', design=str(info['layers']), parameters=info['params'],
                         units=f"{info['n_cores']} core" + ('' if info['n_cores'] == 1 else 's'), error=err_txt(info), **r,
                         basis=f"published chip figures, 14 nm, {info['mode']}"))

    # cost of one edge-function evaluation: the nonlinear function alone, and the whole system per edge
    if ak_info and sk_info and akan_rows:
        md += edge_cost_section(ak_info, akan_rows[0], sk_info, cfg['families']['akan'], out)

    # table
    md += ["## Comparison\n", "| family | design | parameters | hardware | test error | energy / inference | "
           "latency | area | basis |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['family']} | {r['design']} | {r['parameters']} | {r['units']} | {r['error']} | "
                  f"{frange(r['energy'], 'J')} | {frange(r['latency'], 's')} | {frange(r['area'], 'mm²')} | "
                  f"{r['basis']} |")
    with open(os.path.join(out, 'hw_compare.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md) + '\n')
    with open(os.path.join(out, 'hw_compare.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['family', 'design', 'parameters', 'hardware', 'test_error', 'energy_J_low', 'energy_J',
                    'energy_J_high', 'latency_s_low', 'latency_s', 'latency_s_high', 'area_mm2_low', 'area_mm2',
                    'area_mm2_high', 'basis'])
        for r in rows:
            w.writerow([r['family'], r['design'], r['parameters'], r['units'], r['error'], *r['energy'],
                        *r['latency'], *r['area'], r['basis']])
    tex = ["\\begin{tabular}{llllllll}", "\\hline",
           "Family & Design & Param. & Hardware & Test error & Energy/inf. & Latency & Area \\\\", "\\hline"]
    for r in rows:
        t = lambda q, u: frange(q, u).replace('µ', '$\\mu$').replace('–', '--').replace('mm²', 'mm$^2$')
        fam_tex = r['family'].replace('τ', TAU_TEX).replace('µ', MU_TEX)
        tex.append(f"{fam_tex} & {r['design']} & {r['parameters']} & {r['units']} & {r['error']} & "
                   f"{t(r['energy'], 'J')} & {t(r['latency'], 's')} & {t(r['area'], 'mm²')} \\\\")
    tex += ["\\hline", "\\end{tabular}"]
    with open(os.path.join(out, 'hw_compare.tex'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(tex) + '\n')
    print('\n'.join(md[-(len(rows) + 3):]))
    print(f"Saved {out}/hw_compare.md / .csv / .tex")
    return out


if __name__ == '__main__':
    run(CONFIG_PATH)
