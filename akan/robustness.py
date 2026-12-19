"""
Robustness of trained aKANs to circuit nonidealities, in simulation (after training; the networks are not retrained).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Every RNPU of the trained network is evaluated with the surrogate, but with the nonidealities of a real setup added,
one at a time over a range of levels (sweeps) and in a few combined scenarios:

  noise_scale        device noise x factor (1 = the measured noise model of the surrogate; 0 = none)
  noise_floor_nA     white-noise floor [nA] added in quadrature to the (scaled) device noise of every RNPU reading:
                     sigma = sqrt((noise_scale sigma_measured)^2 + noise_floor_nA^2), as the training noise of
                     train_akan.py (noise_factor, noise_floor_nA); e.g. noise_scale 2 + noise_floor_nA 0.8 evaluates
                     at the training noise, or a floor set to the white noise of a faster readout
  shot_bandwidth_Hz  shot noise of every RNPU reading, 2 q |I| B, in quadrature (B: noise bandwidth of the readout
                     [Hz]; 0 = none); e.g. a single conversion after settling: B = n_tc / (4 t_s)
  dac_bits           quantisation of every applied voltage (inputs and controls) to dac_bits over dac_range_V
  voltage_offset_mV  static error of every applied voltage (DAC offset / wiring), one value per RNPU and electrode
  gain_error         static relative gain error of every RNPU's current (output gain / current divider, TIA gain,
                     device-to-device spread, slow gain drift: the measured drift was 3-5 %/h), g = 1 + e per RNPU
  offset_error_nA    static current offset per RNPU (amplifier / ADC offset) [nA]
  How the level of these three static errors is read is set per error by error_model (config key):
    tolerance  the level is a tolerance t: every error is drawn uniformly from [-t, +t] (bounded, as in a
               component specification, e.g. a gain tolerance of 1 % = all gains within 0.99 ... 1.01)
    sigma      the level is a standard deviation: every error is drawn from N(0, level)
  Default: tolerance for gain_error, sigma for voltage_offset_mV and offset_error_nA.
  adc_bits           ADC resolution [bits]. Where the ADC sits is set by adc_position (config key, default output):
                       output  one ADC at the end of the aKAN (the only ADC of the setup): the network output is
                               quantised once, after an ideal analogue gain stage that maps the output span onto the
                               ADC full scale. The span is adc_output_range ([lo, hi] in output units, e.g. [-1, 1]
                               for sin1d; one pair per output or one for all) or, if null, the span of the ideal
                               network's outputs on the evaluated points, widened by adc_headroom (default 0.1 = 10 %
                               of the span on each side). The intermediate layers stay analogue (no ADC). 1 LSB =
                               span / (2^bits - 1) in output units; adc_range_V then plays no role.
                       rnpu    every RNPU current reading is quantised over the ADC range (adc_range_V / TIA gain)
                               (one ADC per readout, as in the sequential measurement of the hardware inference)
  dac_range_V        full scale used for the DAC quantisation, e.g. [-2, 2] or [-10, 10] (null = setup.dac_range_V);
                     can be swept too, e.g. dac_range_V: [[-2, 2], [-5, 5], [-10, 10]] with a fixed dac_bits
  adc_range_V        the same for the ADC (null = setup.adc_range_V)

Order inside each RNPU: voltages -> DAC quantisation -> voltage offsets -> (clamped to the surrogate's range) ->
surrogate current -> gain, offset -> device noise -> (ADC, adc_position rnpu) -> output scale -> sum -> ... ->
network output -> (ADC, adc_position output).
output_mode relative_0V: I(V) and I(input at 0 V) are both read with the same gain, offset and ADC (the offset
cancels in the difference); the device noise of the difference uses the surrogate's difference noise model.
ADC: the averaged reading is quantised once (no dithering credit for the averaging over the 5-15 ms window), so the
quantisation effect shown is an upper bound. Values outside the ADC span are clipped (saturation).

Static errors are drawn anew for every draw (n_draws independent 'chips / setups'); results are mean ± std over
draws (and over models, if several trained networks are given, e.g. all trials of a trials run).

With write_results, the result of selected scenarios is also added to every model's own results.json as a new
condition (e.g. readouthw), for experiments/collect_results.py (scaling.model_conditions: {akan: readouthw}).

Saved in results/akan_robustness/<date_time>/: robustness_summary.md, robustness.csv, results.json,
robustness.png / .pdf (metric vs level, one panel per nonideality), config.yaml.
"""
import os
import sys
import glob
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import torch

from common.config import save_config
from common.metrics import task_metrics, metric_names
from common.reporting import load_yaml, find_config, make_out_dir, _clean
from akan.train_akan import load_kan, kan_parameter_count
from common.datasets import task_points

CONFIG_PATH = 'configs/akan_robustness_config.yaml'

IDEAL = dict(noise_scale=0.0, noise_floor_nA=0.0, shot_bandwidth_Hz=0.0, dac_bits=None, voltage_offset_mV=0.0, gain_error=0.0, offset_error_nA=0.0,
             adc_bits=None, dac_range_V=None, adc_range_V=None)
RANGES = ('dac_range_V', 'adc_range_V')          # not nonidealities themselves: the full scale of the quantisation
MAIN = {'regression': 'rmse', 'classification': 'accuracy'}


Q_E = 1.602176634e-19                            # elementary charge [C]


ERROR_MODEL = dict(gain_error='tolerance', voltage_offset_mV='sigma', offset_error_nA='sigma')


def error_model(hw, key):
    m = str((hw.get('error_model') or {}).get(key, ERROR_MODEL[key]))
    if m not in ('tolerance', 'sigma'):
        raise SystemExit(f"error_model.{key} must be tolerance or sigma, not '{m}'")
    return m


def quantize(x, bits, lo, hi):
    """Uniform quantisation to `bits` over [lo, hi] (numbers or tensors broadcastable to x), clipped outside."""
    if bits is None:
        return x
    lo, hi = torch.as_tensor(lo, dtype=x.dtype), torch.as_tensor(hi, dtype=x.dtype)
    lsb = (hi - lo) / (2 ** int(bits) - 1)
    return torch.round((torch.minimum(torch.maximum(x, lo), hi) - lo) / lsb) * lsb + lo


class Nonideal:
    """One draw of the static errors for a model, and the perturbed forward pass."""

    def __init__(self, model, s, hw, gen, adc_position='output', out_range=None):
        self.m, self.s, self.hw = model, s, hw
        self.adc_position, self.out_range = adc_position, out_range      # out_range: (lo, hi) tensors, per output
        self.gen = gen
        self.dV, self.g, self.o = [], [], []
        for L in model.layers:
            shp = (L.out_dim, L.in_dim, L.edge_size)
            self.dV.append(self._draw((*shp, model.n_el), 'voltage_offset_mV') * 1e-3)
            self.g.append(1 + self._draw(shp, 'gain_error'))
            self.o.append(self._draw(shp, 'offset_error_nA'))
        self.dac = list(s.get('dac_range_V') or hw['dac_range_V'])
        adc_v = list(s.get('adc_range_V') or hw['adc_range_V'])
        self.adc = (adc_v[0] / hw['tia_gain_ohm'] * 1e9, adc_v[1] / hw['tia_gain_ohm'] * 1e9)

    def _draw(self, shape, key):
        """Static errors of one kind: uniform in [-t, t] (tolerance) or N(0, sigma), with the level s[key]."""
        level = float(self.s[key])
        if error_model(self.hw, key) == 'tolerance':
            return (2 * torch.rand(*shape, generator=self.gen) - 1) * level
        return torch.randn(*shape, generator=self.gen) * level

    def _noisy(self):
        return bool(self.s['noise_scale'] or self.s['noise_floor_nA'] or self.s['shot_bandwidth_Hz'])

    def _sigma(self, key, I, L):
        """Noise sigma [nA]: sqrt((noise_scale x measured model)^2 + noise_floor_nA^2 + 2 q |I| B)."""
        s = self.s['noise_scale'] * self.m.device_sigma(key, I, L.device_id)
        f = float(self.s['noise_floor_nA'])
        B = float(self.s['shot_bandwidth_Hz'] or 0.0)
        if not f and not B:
            return s
        return torch.sqrt(s ** 2 + f ** 2 + 2 * Q_E * 1e9 * I.abs() * B)     # 2 q |I| B in nA^2 (I in nA)

    def _apply_v(self, V, k, L):
        s = self.s
        V = quantize(V, s['dac_bits'], *self.dac)
        V = V + self.dV[k]
        lo, hi = L._lohi()                                            # the ranges of every RNPU's device
        return torch.minimum(torch.maximum(V, lo), hi)               # the surrogate is only valid inside

    def _read(self, I, k, key, L):
        I = self.g[k] * I + self.o[k]
        if key is not None and self._noisy():
            I = I + self._sigma(key, I, L) * \
                torch.randn(I.shape, generator=self.gen)
        return quantize(I, self.s['adc_bits'], *self.adc) if self.adc_position == 'rnpu' else I

    @torch.no_grad()
    def forward(self, X):
        m = self.m
        u = 2 * (X - m.x_min) / (m.x_max - m.x_min).clamp_min(1e-12) - 1
        for k, L in enumerate(m.layers):
            uc = u.clamp(-1, 1)
            I = m.device_currents(self._apply_v(L.voltages(uc), k, L), L.device_id)
            if m.output_mode == 'relative_0V':
                I0 = m.device_currents(self._apply_v(L.voltages(uc, input_value=0.0), k, L), L.device_id)
                D = self._read(I, k, None, L) - self._read(I0, k, None, L)
                if self._noisy():
                    D = D + self._sigma('noise_model_value', torch.maximum(I.abs(), I0.abs()), L) * \
                        torch.randn(D.shape, generator=self.gen)
            else:
                D = self._read(I, k, 'noise_model', L)
            u = (L.scale * D).sum(dim=(2, 3))
        y = m.out_scale * u + m.out_bias
        if self.adc_position == 'output' and self.s['adc_bits'] is not None:
            y = quantize(y, self.s['adc_bits'], *self.out_range)
        return y.numpy()


def find_models(spec):
    """kan.pt paths from a path, a folder (all kan.pt below it, e.g. a trials run) or a list of those."""
    out = []
    for p in (spec if isinstance(spec, (list, tuple)) else [spec]):
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, '**', 'kan.pt'), recursive=True))
        else:
            out.append(p)
    if not out:
        raise SystemExit(f"no kan.pt found in {spec}")
    return out


def predict(net, X):
    Xt = torch.tensor(X, dtype=torch.float32)
    return np.concatenate([net.forward(Xt[i:i + 4096]) for i in range(0, len(Xt), 4096)])


def output_ranges(models, hw, cfg):
    """ADC span per model for adc_position output: (lo, hi) tensors over the outputs, in output units."""
    fixed, head = cfg.get('adc_output_range'), float(cfg.get('adc_headroom', 0.1))
    out = []
    for m, X, _ in models:
        if fixed is not None:
            r = np.array(fixed, float)
            r = r.reshape(-1, 2) if r.ndim > 1 or r.size > 2 else r.reshape(1, 2)
            lo, hi = r[:, 0], r[:, 1]
        else:
            p = predict(Nonideal(m, dict(IDEAL), hw, torch.Generator().manual_seed(0), 'output'), X)
            lo, hi = p.min(0), p.max(0)
            span = np.maximum(hi - lo, 1e-12)
            lo, hi = lo - head * span, hi + head * span
        out.append((torch.tensor(lo, dtype=torch.float32), torch.tensor(hi, dtype=torch.float32)))
    return out


def evaluate(models, settings, hw, n_draws, seed, task, adc_position='output', out_ranges=None):
    rows = []
    for mi, (m, X, y) in enumerate(models):
        for d in range(n_draws):
            gen = torch.Generator().manual_seed(int(seed) * 100003 + mi * 1009 + d)
            net = Nonideal(m, settings, hw, gen, adc_position, out_ranges[mi] if out_ranges else None)
            pred = predict(net, X)
            rows.append(dict(model=mi, draw=d, **task_metrics(pred, y, task)))
    return rows


def stats(rows, key):
    v = np.array([r[key] for r in rows], float)
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def main(config_path=CONFIG_PATH):
    cfg = load_yaml(find_config(config_path, __file__))
    paths = find_models(cfg['kan'])
    rng = np.random.default_rng(int(cfg.get('seed', 0)))
    models, task = [], None
    for p in paths:
        ck = torch.load(p, map_location='cpu')
        m = load_kan(p, device='cpu')
        X, y, t = task_points(ck['task'], cfg.get('points', 'test'), 100, cfg.get('max_points'), rng)
        if y is None:
            raise SystemExit("points must be test, train or all (targets are needed)")
        task = task or t
        models.append((m, X, y))
    hw = dict(dac_range_V=list(cfg['setup']['dac_range_V']), adc_range_V=list(cfg['setup']['adc_range_V']),
              tia_gain_ohm=float(cfg['setup']['tia_gain_ohm']),
              error_model=dict(ERROR_MODEL, **(cfg.get('error_model') or {})))
    for k in hw['error_model']:
        if k not in ERROR_MODEL:
            raise SystemExit(f"error_model: unknown key '{k}' (available: {', '.join(ERROR_MODEL)})")
        error_model(hw, k)
    nominal = dict(IDEAL, **(cfg.get('nominal') or {}))
    v_lo = min(float(m.dev_lo.min()) for m, _, _ in models)
    v_hi = max(float(m.dev_hi.max()) for m, _, _ in models)
    for r in [hw['dac_range_V'], nominal.get('dac_range_V')] + list((cfg.get('sweeps') or {}).get('dac_range_V') or []):
        if r and (r[0] > v_lo or r[1] < v_hi):
            print(f"Warning: DAC range {r} V does not cover the electrode voltages [{v_lo:.2f}, {v_hi:.2f}] V: "
                  f"voltages outside it are clipped")
    n_draws, seed = int(cfg.get('n_draws', 10)), int(cfg.get('seed', 0))
    adc_pos = str(cfg.get('adc_position', 'output'))
    if adc_pos not in ('output', 'rnpu'):
        raise SystemExit("adc_position must be 'output' (one ADC at the end of the aKAN) or 'rnpu'")
    out_ranges = output_ranges(models, hw, cfg) if adc_pos == 'output' else None
    if out_ranges:
        for i, (lo, hi) in enumerate(out_ranges):
            print(f"ADC at the network output, model {i}: span {[f'{a:.4g}..{b:.4g}' for a, b in zip(lo.tolist(), hi.tolist())]}"
                  f" (output units)")
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'akan_robustness'))
    save_config(cfg, out)
    names = metric_names(task)
    main_m = MAIN[task]
    print(f"{len(models)} trained aKAN(s), {len(models[0][1])} {cfg.get('points', 'test')} points each, {n_draws} draws "
          f"per setting. Output: {out}")

    records, table = [], {}

    def run(label, param, level, settings):
        rows = evaluate(models, settings, hw, n_draws if any(settings[k] for k in ('noise_scale', 'noise_floor_nA', 'shot_bandwidth_Hz', 'voltage_offset_mV',
                                                                                    'gain_error', 'offset_error_nA'))
                        else 1, seed, task, adc_pos, out_ranges)
        for r in rows:
            records.append(dict(scenario=label, parameter=param, level=level, **r))
        st = {k: stats(rows, k) for k in names}
        print(f"  {label:28s} {main_m} {st[main_m][0]:.4f} ± {st[main_m][1]:.4f}")
        return st

    ideal = run('ideal (no nonidealities)', 'ideal', None, dict(IDEAL))
    nom = run('nominal', 'nominal', None, nominal)
    for param, levels in (cfg.get('sweeps') or {}).items():
        if param not in IDEAL:
            raise SystemExit(f"unknown nonideality '{param}' (available: {', '.join(IDEAL)})")
        table[param] = []
        for lv in levels:
            s = dict(nominal, **{param: lv})
            table[param].append((lv, run(f"{param} = {lv}", param, lv, s)))
    scen = {}
    for sname, sv in (cfg.get('scenarios') or {}).items():
        sset = dict(IDEAL, **{k: nominal[k] for k in RANGES}, **sv)     # scenarios use the nominal ranges
        scen[sname] = (sset, run(f"scenario {sname}", 'scenario', sname, sset))

    keys = ['scenario', 'parameter', 'level', 'model', 'draw'] + names
    with open(os.path.join(out, 'robustness.csv'), 'w', encoding='utf-8') as fh:
        fh.write(','.join(keys) + '\n')
        for r in records:
            fh.write(','.join('' if r.get(k) is None else (f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]))
                              for k in keys) + '\n')
    m0 = models[0][0]
    res = dict(model='akan_robustness', task=task, models=[os.path.abspath(p) for p in paths],
               error_model=hw['error_model'],
               architecture=dict(layers=m0.layers_dims, edge_size=m0.edge_size, n_rnpus=m0.n_rnpus(),
                                 output_mode=m0.output_mode), parameters=kan_parameter_count(m0),
               points=cfg.get('points', 'test'), n_points=len(models[0][1]), n_draws=n_draws, setup=hw,
               adc_position=adc_pos,
               adc_output_range=[[lo.tolist(), hi.tolist()] for lo, hi in out_ranges] if out_ranges else None,
               nominal=nominal, ideal={k: dict(mean=v[0], std=v[1]) for k, v in ideal.items()},
               nominal_result={k: dict(mean=v[0], std=v[1]) for k, v in nom.items()},
               sweeps={p: [dict(level=lv, **{k: dict(mean=v[0], std=v[1]) for k, v in st.items()}) for lv, st in rows]
                       for p, rows in table.items()},
               scenarios={n: dict(settings=s, **{k: dict(mean=v[0], std=v[1]) for k, v in st.items()})
                          for n, (s, st) in scen.items()})
    with open(os.path.join(out, 'results.json'), 'w', encoding='utf-8') as fh:
        json.dump(_clean(res), fh, indent=1)
    write_run_conditions(cfg, paths, records, names, scen, n_draws, out)
    write_summary(out, cfg, paths, models, task, hw, nominal, ideal, nom, table, scen, n_draws, names, adc_pos,
                  out_ranges)
    make_plot(out, table, ideal, nom, main_m)
    print(f"Saved {out}/robustness_summary.md")
    return out


def write_run_conditions(cfg, paths, records, names, scen, n_draws, out):
    """write_results: add the result of selected scenarios to every model's own results.json, as a new condition
    results.<split>.<name> (mean over the draws, and its std), so that experiments/collect_results.py can plot it
    (e.g. scaling.model_conditions: {akan: readouthw}). The name is the scenario name without underscores
    (collect_results splits its keys at underscores)."""
    wr = cfg.get('write_results') or {}
    wanted = wr.get('scenarios') or []
    if not wanted:
        return
    split = cfg.get('points', 'test')
    if split not in ('test', 'train'):
        print("write_results: points must be test or train (the split stored in results.json); nothing written")
        return
    if cfg.get('max_points'):
        print(f"write_results: note: evaluated on a subset of {cfg['max_points']} points, not the whole {split} split")
    for sname in wanted:
        if sname not in scen:
            raise SystemExit(f"write_results: scenario '{sname}' is not in scenarios")
        cond = sname.replace('_', '')
        label = f"scenario {sname}"
        for mi, path in enumerate(paths):
            rj_path = os.path.join(os.path.dirname(os.path.abspath(path)), 'results.json')
            if not os.path.isfile(rj_path):
                print(f"write_results: no results.json next to {path}; skipped")
                continue
            rows = [r for r in records if r['scenario'] == label and r['model'] == mi]
            vals = {}
            for k in names:
                v = np.array([r[k] for r in rows if r.get(k) is not None], float)
                if len(v):
                    vals[k] = float(np.mean(v))
                    vals[k + '_std'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            with open(rj_path, encoding='utf-8') as fh:
                rj = json.load(fh)
            rj.setdefault('results', {}).setdefault(split, {})[cond] = vals
            rj.setdefault('robustness_eval', {})[cond] = dict(
                scenario=sname, settings={k: v for k, v in scen[sname][0].items() if v not in (None, 0, 0.0)},
                n_draws=n_draws, points=split, max_points=cfg.get('max_points'), robustness_run=os.path.abspath(out),
                script='akan/robustness.py')
            with open(rj_path, 'w', encoding='utf-8') as fh:
                json.dump(_clean(rj), fh, indent=2)
        print(f"write_results: scenario '{sname}' written as condition '{cond}' ({split}) to {len(paths)} results.json")


def _fmt(st, k):
    return f"{st[k][0]:.4f} ± {st[k][1]:.4f}"


def _span_text(r):
    return ", ".join(f"[{a:.4g}, {b:.4g}]" for a, b in zip(r[0].tolist(), r[1].tolist()))


def _lsb_text(r, bits):
    return ", ".join(f"{(b - a) / (2 ** bits - 1):.3g}" for a, b in zip(r[0].tolist(), r[1].tolist()))


def write_summary(out, cfg, paths, models, task, hw, nominal, ideal, nom, table, scen, n_draws, names,
                  adc_pos='rnpu', out_ranges=None):
    m0 = models[0][0]
    dac_r = list(nominal.get('dac_range_V') or hw['dac_range_V'])
    adc_r = list(nominal.get('adc_range_V') or hw['adc_range_V'])
    adc_lsb = (adc_r[1] - adc_r[0]) / hw['tia_gain_ohm'] * 1e9
    dac_fs = dac_r[1] - dac_r[0]
    show = names if task == 'regression' else ['accuracy', 'balanced_accuracy', 'f1', 'mcc', 'roc_auc']
    L = ["# aKAN robustness to circuit nonidealities (simulation)\n",
         f"{datetime.now():%Y-%m-%d %H:%M}. {len(paths)} trained aKAN(s) ({m0.layers_dims}, {m0.n_rnpus()} RNPUs, "
         f"output mode {m0.output_mode}), {len(models[0][1])} {cfg.get('points', 'test')} points each, {n_draws} "
         f"independent draws of the static errors and the noise per setting; mean ± std over draws"
         + (" and models" if len(paths) > 1 else "") + ". The networks are not retrained.\n",
         f"Quantisation ranges: DAC full scale {dac_r} V (1 LSB = {dac_fs / 65535 * 1e3:.3f} mV at 16 bit, "
         f"{dac_fs / 4095 * 1e3:.2f} mV at 12 bit). " + (
             f"ADC: one ADC at the network output (the intermediate layers stay analogue); an ideal analogue gain "
             f"maps the output span {_span_text(out_ranges[0])} (output units"
             + (", " + ("given in the config" if cfg.get('adc_output_range') is not None else
                        f"ideal network outputs + {float(cfg.get('adc_headroom', 0.1)) * 100:g} % headroom per side"))
             + (f"; model 1 of {len(out_ranges)}" if len(out_ranges) > 1 else "")
             + f") onto the ADC full scale, so 1 LSB = span / (2^bits - 1) = {_lsb_text(out_ranges[0], 16)} at "
             f"16 bit, {_lsb_text(out_ranges[0], 12)} at 12 bit; outside the span the ADC saturates.\n"
             if adc_pos == 'output' else
             f"ADC: every RNPU reading, {adc_r} V with a {hw['tia_gain_ohm'] / 1e6:g} MΩ TIA = ±{adc_lsb / 2:.0f} nA "
             f"(1 LSB = {adc_lsb / 65535:.3f} nA at 16 bit; the averaged reading is quantised once: an upper "
             f"bound).\n"),
         "Static errors: " + ", ".join(f"{k} {'tolerance (uniform in ±level)' if v == 'tolerance' else 'σ (Gaussian)'}"
                                       for k, v in hw['error_model'].items()) + ".\n",
         "Nominal settings (used for every parameter that is not being swept): "
         + ", ".join(f"{k} = {v}" for k, v in nominal.items()) + ".\n",
         "| | " + " | ".join(k.replace('_', ' ') for k in show) + " |", "|---|" + "---|" * len(show),
         "| ideal | " + " | ".join(_fmt(ideal, k) for k in show) + " |",
         "| nominal | " + " | ".join(_fmt(nom, k) for k in show) + " |", ""]
    kind = {k: ('tolerance ±' if error_model(hw, k) == 'tolerance' else 'σ') for k in ERROR_MODEL}
    desc = dict(noise_scale='device noise × factor (1 = measured)',
                noise_floor_nA='white-noise floor added in quadrature [nA]',
                shot_bandwidth_Hz='shot noise 2q|I|B, noise bandwidth B [Hz]', dac_bits='DAC resolution [bits] (None = ideal)',
                voltage_offset_mV=f"static voltage error, {kind['voltage_offset_mV']} [mV]",
                gain_error=f"static gain error, {kind['gain_error']} (relative)",
                offset_error_nA=f"static current offset, {kind['offset_error_nA']} [nA]",
                adc_bits='ADC resolution [bits] (None = ideal)',
                dac_range_V='DAC full scale [V] (quantisation range)', adc_range_V='ADC full scale [V]')
    for p, rows in table.items():
        L += [f"## {desc.get(p, p)}\n", "| level | " + " | ".join(k.replace('_', ' ') for k in show) + " |",
              "|---|" + "---|" * len(show)]
        L += [f"| {lv} | " + " | ".join(_fmt(st, k) for k in show) + " |" for lv, st in rows]
        L.append("")
    if scen:
        L += ["## Combined scenarios\n", "| scenario | settings | " + " | ".join(k.replace('_', ' ') for k in show)
              + " |", "|---|---|" + "---|" * len(show)]
        for n, (s, st) in scen.items():
            L.append(f"| {n} | " + ", ".join(f"{k} {v}" for k, v in s.items() if v not in (None, 0, 0.0)) + " | "
                     + " | ".join(_fmt(st, k) for k in show) + " |")
        L.append("")
    L.append("Temperature and long-term drift were not measured as separate variables; their main effect on the "
             "readout is a slow change of gain and offset, which the gain_error and offset_error sweeps cover.")
    with open(os.path.join(out, 'robustness_summary.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")


def make_plot(out, table, ideal, nom, key):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not table:
        return
    n = len(table)
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.0), squeeze=False)
    for a, (p, rows) in zip(axs[0], table.items()):
        x = np.arange(len(rows))
        mu = [st[key][0] for _, st in rows]
        sd = [st[key][1] for _, st in rows]
        a.errorbar(x, mu, yerr=sd, fmt='o-', capsize=3, ms=4)
        a.axhline(ideal[key][0], color='0.5', ls='--', lw=0.8, label='ideal')
        a.set_xticks(x)
        a.set_xticklabels(['ideal' if lv is None else str(lv) for lv, _ in rows], fontsize=7, rotation=45)
        a.set_title(p, fontsize=9)
        a.set_ylabel(key)
        if key == 'rmse':
            a.set_yscale('log')
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'robustness.png'), dpi=130)
    fig.savefig(os.path.join(out, 'robustness.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    main(CONFIG_PATH)
