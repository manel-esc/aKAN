"""
Digital baseline: a 16-bit fixed-point MLP with a tanh look-up table (LUT), trained with quantisation-aware training
(QAT) on exactly the same tasks as the aKAN and the float MLP, and evaluated bit-exactly as the RTL computes it.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Arithmetic (per layer, all integers; Q formats [int bits, frac bits] plus a sign bit, see mlp_fixed/fixedpoint.py):
  x   (input format, Q1.14)  x  W (parameter format, Q3.12)  ->  products Q.26, summed in the accumulator (Q13.26)
  + bias << (acc_frac - param_frac)
  -> rounded (half away from zero) to the pre-activation format (Q3.12), or to the output format (Q1.14) in the
     last layer, and saturated to 16 bits
  hidden layers: y = sign(a) * LUT[i], i = first breakpoint >= |a| (the last entry if none), y in the LUT format
     (Q1.14, which is also the next layer's input format)
Software around it (as for every network in this folder): input min-max scaling to [-1, 1] (clamped) before the
first layer, and a fixed output affine after the last: regression y = out_scale * z + out_bias with the training
targets' range mapped to z in [-output_margin, +output_margin] (inside the Q1.14 output range of +-2);
classification: logits = logit_scale * z (decision = sign / argmax of z, as in hardware).

Training (model.train()): QAT, forward with the fixed-point values (fake quantisation, clipped straight-through
estimator), the LUT exact in the forward pass and the derivative of tanh in the backward pass.
Evaluation (model.eval(), so every metric in the report and results.json): the bit-exact integer emulator.

tanh LUT (lut_mode, lut_entries):
  Dy      breakpoints at equal steps of tanh (atanh(k/E)); every entry is the middle of its output interval:
          max |LUT - tanh| = 1/(2E) (E = 16: 0.031). Recommended.
  Dx      breakpoints at equal steps of the input up to lut_x_max; entries = middle of tanh over each interval
  legacy  the original LUT: breakpoints linspace(0, x_max, E), entry = tanh(right end of its interval)
          (max error 0.26 for E = 16, a step right at 0)

Saved: mlp_fixed.pt, results.json (with a 'fixed_point' section), split.npz, training_log.csv, mlp_fixed_report.md,
mlp_fixed_training.png; with export_hex: sim/ with W<l>.memh, B<l>.memh, tanh_LUT.memh, tanh_bp.memh, inputs.hex,
expected.hex (test points, bit-exact) and rtl_params.json for mlp_fixed/hw/flow.py.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import torch
import torch.nn as nn

from common.baseline import run_baseline
from mlp_fixed.scaled_mlp import ScaledMLP
from mlp_fixed.fixedpoint import (to_int, to_float, round_shift, overflow, saturate, fake_quant, q_limits)

CONFIG_PATH = 'configs/mlp_fixed_training_config.yaml'

DEFAULT_Q = dict(input=[1, 14], parameters=[3, 12], accumulator=[13, 26], preactivation=[3, 12], lut=[1, 14],
                 output=[1, 14])
ACTIVATIONS = ('tanh_lut', 'tanh', 'relu')       # only tanh_lut exists in the RTL; tanh / relu: references


# tanh LUT
def build_lut(mode, entries, x_max, q_pre, q_lut):
    """Breakpoints (pre-activation format) and entries (LUT format) as int64 tensors."""
    E = int(entries)
    pre_max = q_limits(q_pre)[1] / (1 << q_pre[1])
    if mode == 'legacy':
        bp = np.linspace(0, x_max, E)
        val = np.tanh(bp)
    else:
        if mode == 'Dy':
            xe = np.r_[0.0, np.arctanh(np.arange(1, E) / E), pre_max]
        elif mode == 'Dx':
            xe = np.r_[np.linspace(0, x_max, E + 1)[:-1], pre_max]
        else:
            raise SystemExit("mlp_fixed.lut_mode must be Dy, Dx or legacy")
        bp = np.r_[xe[1:-1], pre_max]                       # bp[i]: upper end of interval i (the last: everything)
        val = 0.5 * (np.tanh(xe[:-1]) + np.tanh(xe[1:]))    # middle of tanh over the interval
    bp_i = to_int(torch.tensor(bp), q_pre)
    lut_i = to_int(torch.tensor(val), q_lut)
    assert bool((bp_i[1:] >= bp_i[:-1]).all()), "LUT breakpoints must increase"
    return bp_i, lut_i


def lut_lookup(a_int, bp_int, lut_int, q_pre):
    """RTL LUT: |a| (VMIN -> VMAX), first breakpoint >= |a| (else the last entry), sign of a (a = 0: +)."""
    vmin, vmax = q_limits(q_pre)
    mag = torch.where(a_int == vmin, torch.full_like(a_int, vmax), a_int.abs())
    idx = torch.searchsorted(bp_int, mag.contiguous(), right=False).clamp_max(len(lut_int) - 1)
    v = lut_int[idx]
    return torch.where(a_int < 0, -v, v)


class FixedMLP(ScaledMLP):
    def __init__(self, layers, q=None, activation='tanh_lut', lut_mode='Dy', lut_entries=16, lut_x_max=4.0,
                 rounding='half_away', overflow_mode='saturate', output_margin=1.0, logit_scale=4.0):
        super().__init__()
        self.q = {k: list(map(int, v)) for k, v in {**DEFAULT_Q, **(q or {})}.items()}
        q = self.q
        assert q['accumulator'][1] == q['input'][1] + q['parameters'][1], \
            "accumulator frac bits must be input frac + parameter frac (the products' format)"
        assert q['lut'][1] == q['input'][1], "LUT frac bits must equal the input frac bits (hidden outputs feed the next layer)"
        assert activation in ACTIVATIONS, f"mlp_fixed.activation must be one of {ACTIVATIONS}"
        self.activation, self.rounding, self.overflow_mode = activation, rounding, overflow_mode
        self.output_margin, self.logit_scale = float(output_margin), float(logit_scale)
        self.lut_mode, self.lut_entries, self.lut_x_max = lut_mode, int(lut_entries), float(lut_x_max)
        self.linears = nn.ModuleList([nn.Linear(a, b) for a, b in zip(layers[:-1], layers[1:])])
        bp, lt = build_lut(lut_mode, lut_entries, lut_x_max, q['preactivation'], q['lut'])
        self.register_buffer('bp_int', bp)
        self.register_buffer('lut_int', lt)
        self.register_buffer('x_min', -torch.ones(layers[0]))
        self.register_buffer('x_max', torch.ones(layers[0]))
        self.register_buffer('out_scale', torch.ones(layers[-1]))     # fixed (software), not trained
        self.register_buffer('out_bias', torch.zeros(layers[-1]))
        self.layers_dims = list(layers)
        self.overflows = 0

    # QAT forward (training)
    def _act_float(self, a):
        q = self.q
        if self.activation == 'tanh_lut':
            a_int = to_int(a.detach(), q['preactivation'])
            y = to_float(lut_lookup(a_int, self.bp_int, self.lut_int, q['preactivation']), q['lut'], a.dtype)
            t = torch.tanh(a)
            return y + (t - t.detach())
        if self.activation == 'tanh':
            return fake_quant(torch.tanh(a), q['lut'])
        return fake_quant(torch.relu(a), q['input'])

    def forward_qat(self, u):
        q, x = self.q, fake_quant(u, self.q['input'])
        n = len(self.linears)
        for l, lin in enumerate(self.linears):
            a = x @ fake_quant(lin.weight, q['parameters']).t() + fake_quant(lin.bias, q['parameters'])
            a = fake_quant(a, q['output'] if l == n - 1 else q['preactivation'])
            x = a if l == n - 1 else self._act_float(a)
        return x

    # bit-exact integer emulation (evaluation, export)
    @torch.no_grad()
    def forward_int(self, u):
        """Integer output z (output format) for scaled inputs u. Matmuls in float64: exact for |sum| < 2^53."""
        q = self.q
        x = to_int(u, q['input'])
        n, self.overflows = len(self.linears), 0
        for l, lin in enumerate(self.linears):
            W = to_int(lin.weight, q['parameters'])
            b = to_int(lin.bias, q['parameters'])
            acc = torch.round(x.to(torch.float64) @ W.to(torch.float64).t()).to(torch.int64)
            acc = acc + (b << (q['accumulator'][1] - q['parameters'][1]))
            sat = saturate(acc, q['accumulator'])
            self.overflows += int((sat != acc).sum())
            fmt = q['output'] if l == n - 1 else q['preactivation']
            a = round_shift(sat, q['accumulator'][1], fmt[1], self.rounding)
            a2 = overflow(a, fmt, self.overflow_mode)
            self.overflows += int((a2 != a).sum())
            if l == n - 1:
                return a2
            if self.activation == 'tanh_lut':
                x = lut_lookup(a2, self.bp_int, self.lut_int, q['preactivation'])
            elif self.activation == 'tanh':
                x = to_int(torch.tanh(to_float(a2, fmt, torch.float64)), q['lut'])
            else:
                x = to_int(torch.relu(to_float(a2, fmt, torch.float64)), q['input'])

    def forward(self, x, noise=False):           # noise: accepted for compatibility with evaluate(); no effect
        u = self.scaled_input(x)
        if self.training:
            z = self.forward_qat(u)
        else:
            z = to_float(self.forward_int(u), self.q['output'], x.dtype)
        return self.out_scale * z + self.out_bias


def n_params(layers):
    return sum(a * b + b for a, b in zip(layers[:-1], layers[1:]))


def build_hermes(c, layers):
    from mlp_fixed.hermes import HermesMLP
    kw = dict(activation=c.get('activation', 'relu'), weight_bits=c.get('weight_bits'),
              weight_noise=float(c.get('weight_noise', 0.03)), weight_scaling=c.get('weight_scaling', 'layer'),
              adc_bits=int(c.get('adc_bits', 12)), adc_noise=float(c.get('adc_noise', 0.0)),
              adc_margin=float(c.get('adc_margin', 1.0)), act_bits=int(c.get('act_bits', 8)),
              tanh_bins=int(c.get('tanh_bins', 18)), tanh_range=float(c.get('tanh_range', 4.0)),
              output_bits=c.get('output_bits', 8), output_margin=float(c.get('output_margin', 1.0)),
              logit_scale=float(c.get('logit_scale', 4.0)), train_noise_factor=float(c.get('train_noise_factor', 1.0)))
    m = HermesMLP(layers, **kw)
    arch = dict(layers=layers, hidden=layers[1:-1], implementation='hermes', activation=kw['activation'],
                weight_bits=kw['weight_bits'], weight_noise=kw['weight_noise'], adc_bits=kw['adc_bits'],
                act_bits=kw['act_bits'], cores=m.cores_used())
    return m, arch, m.describe(), None, dict(build_kwargs=kw, implementation='hermes')


def build(c, d_in, n_out, task):
    hidden = list(c.get('hidden', [16]))
    layers = [d_in] + hidden + [n_out]
    impl = str(c.get('implementation', 'digital')).lower()
    if impl == 'hermes':
        return build_hermes(c, layers)
    assert impl == 'digital', "mlp_fixed.implementation must be digital or hermes"
    act = c.get('activation', 'tanh_lut')
    kw = dict(q=c.get('qformats'), activation=act, lut_mode=c.get('lut_mode', 'Dy'),
              lut_entries=int(c.get('lut_entries', 16)), lut_x_max=float(c.get('lut_x_max', 4.0)),
              rounding=c.get('rounding', 'half_away'), overflow_mode=c.get('overflow', 'saturate'),
              output_margin=float(c.get('output_margin', 1.0)), logit_scale=float(c.get('logit_scale', 4.0)))
    m = FixedMLP(layers, **kw)
    arch = dict(layers=layers, hidden=hidden, activation=act, lut_mode=m.lut_mode, lut_entries=m.lut_entries,
                qformats=m.q, word_bits=1 + m.q['parameters'][0] + m.q['parameters'][1])
    desc = (f"fixed-point MLP {layers}, activation {act}"
            + (f" (LUT {m.lut_mode}, {m.lut_entries} entries)" if act == 'tanh_lut' else '')
            + f", Q formats {m.q}")
    return m, arch, desc, None, dict(build_kwargs=kw, implementation='digital')


# after training: checks, report lines, export
def lut_error(model):
    q = model.q
    xs = torch.linspace(0, q_limits(q['preactivation'])[1] / (1 << q['preactivation'][1]), 20001, dtype=torch.float64,
                        device=model.bp_int.device)                    # on the model's device (GPU runs)
    a = to_int(xs, q['preactivation'])
    y = to_float(lut_lookup(a, model.bp_int, model.lut_int, q['preactivation']), q['lut'], torch.float64)
    e = (y - torch.tanh(to_float(a, q['preactivation'], torch.float64))).abs()
    return float(e.max()), float(xs[int(e.argmax())])


def post_hermes(out_dir, model, X, y, tr, te, task, res, cfg):
    from mlp_fixed.hermes import N_CORES
    nc = cfg.get('mlp_fixed') or {}
    dev = next(model.parameters()).device
    Xt = torch.tensor(X, device=dev)
    cores = model.cores_used()
    info = dict(implementation='hermes', settings=dict(activation=model.activation, weight_bits=model.weight_bits,
                weight_noise=model.weight_noise, weight_scaling=model.weight_scaling, adc_bits=model.adc_bits,
                adc_noise=model.adc_noise, act_bits=model.act_bits, output_bits=model.output_bits), cores=cores,
                fits_on_chip=cores <= N_CORES, adc_full_scale=model.adc_fs.tolist(),
                relu_int8_range=model.act_max.tolist() if model.activation == 'relu' else None)
    L = ["## HERMES-like implementation\n",
         f"- {model.describe()}",
         f"- crossbar tiles of 256 x 256: {cores} of {N_CORES} cores" + ("" if cores <= N_CORES else " (**does not fit on one chip**)"),
         "- 'clean': no programming / read noise; 'with noise': one programming of the chip per repeat "
         f"({cfg['training'].get('noise_eval_repeats', 20)} repeats, mean ± std)"]
    if task == 'regression':
        yt = np.asarray(y, float)
        model.eval()
        with torch.no_grad():
            p_clean = model(Xt).double().cpu().numpy()[:, 0]
            p_float = model.forward_float(Xt).double().cpu().numpy()[:, 0]
            reps = int(cfg['training'].get('noise_eval_repeats', 20))
            p_noisy = [model(Xt, noise=True).double().cpu().numpy()[:, 0] for _ in range(reps if model.has_noise else 0)]
        def mse(p, ids):
            return float(np.mean((p[ids] - yt[ids]) ** 2))
        sp = [(s, ids) for s, ids in (('train', tr), ('test', te)) if len(ids)]
        info['mse'] = {s: mse(p_clean, ids) for s, ids in sp}
        info['mse_float_reference'] = {s: mse(p_float, ids) for s, ids in sp}
        if p_noisy:
            info['mse_noisy'] = {s: float(np.mean([mse(p, ids) for p in p_noisy])) for s, ids in sp}
            info['mse_noisy_std'] = {s: float(np.std([mse(p, ids) for p in p_noisy], ddof=1)) for s, ids in sp}
        L += ["", "| MSE | train | test |", "|---|---|---|",
              f"| HERMES-like, no noise | {info['mse'].get('train', np.nan):.3g} | {info['mse'].get('test', np.nan):.3g} |"]
        if p_noisy:
            L.append(f"| HERMES-like, with noise | {info['mse_noisy'].get('train', np.nan):.3g} ± "
                     f"{info['mse_noisy_std'].get('train', 0):.2g} | {info['mse_noisy'].get('test', np.nan):.3g} ± "
                     f"{info['mse_noisy_std'].get('test', 0):.2g} |")
        L.append(f"| same weights in float | {info['mse_float_reference'].get('train', np.nan):.3g} | "
                 f"{info['mse_float_reference'].get('test', np.nan):.3g} |")
        target = nc.get('target_mse')
        if target is not None:
            v = (info.get('mse_noisy') or info['mse']).get('test', np.inf)
            info['target_mse'], info['target_reached'] = target, bool(v <= float(target))
            L.append(f"\nTarget test MSE {float(target):g} ({'with noise' if p_noisy else 'no noise'}): "
                     f"**{'reached' if v <= float(target) else 'not reached'}**.")
    return dict(lines=L, json=info)


def post(out_dir, model, X, y, tr, te, task, res, cfg):
    from mlp_fixed.hermes import HermesMLP
    if isinstance(model, HermesMLP):
        return post_hermes(out_dir, model, X, y, tr, te, task, res, cfg)
    nc = cfg.get('mlp_fixed') or {}
    dev = next(model.parameters()).device
    model.eval()
    Xt = torch.tensor(X, device=dev)
    with torch.no_grad():
        u = model.scaled_input(Xt)
        z_int = model.forward_int(u)
        n_ovf = model.overflows
        z_hw = to_float(z_int, model.q['output'], torch.float64)
        z_qat = model.forward_qat(u).double()
        y_float = model.forward_float(Xt).cpu().numpy()
    lsb = 1.0 / (1 << model.q['output'][1])
    diff = (z_hw - z_qat).abs().cpu().numpy()
    info = dict(qformats=model.q, activation=model.activation, rounding=model.rounding, overflow=model.overflow_mode,
                lut=dict(mode=model.lut_mode, entries=model.lut_entries,
                         max_abs_error=lut_error(model)[0]) if model.activation == 'tanh_lut' else None,
                overflow_events_all_points=n_ovf,
                emulator_vs_qat=dict(max_abs_lsb=float(diff.max() / lsb), fraction_outputs_differ=float((diff > 0).mean())),
                output_affine=dict(scale=model.out_scale.tolist(), bias=model.out_bias.tolist()),
                parameter_memory_bits=int(sum(p.numel() for p in model.parameters()) * (1 + sum(model.q['parameters']))))
    L = ["## Fixed-point implementation\n",
         f"- Q formats [int, frac] (+ sign bit): {model.q}; rounding {model.rounding}, overflow {model.overflow_mode}"
         + ("" if model.activation == 'tanh_lut' else f"; **activation {model.activation}: not in the RTL (reference only)**"),
         f"- parameter memory: {info['parameter_memory_bits']} bits"]
    if info['lut']:
        L.append(f"- tanh LUT {model.lut_mode}, {model.lut_entries} entries: max |LUT − tanh| = {info['lut']['max_abs_error']:.4f}")
    L += [f"- every metric above is the bit-exact integer emulation (what the RTL computes)",
          f"- QAT forward vs integer emulation: outputs differ on {100 * info['emulator_vs_qat']['fraction_outputs_differ']:.2f} % "
          f"of the points, by at most {info['emulator_vs_qat']['max_abs_lsb']:.0f} LSB (float32 accumulation in training)",
          f"- overflow / saturation events (all points): {n_ovf}"]
    if task == 'regression':
        yt = np.asarray(y, float)
        p_hw = (model.out_scale.double() * z_hw + model.out_bias.double()).cpu().numpy()[:, 0]
        mse = {s: float(np.mean((p_hw[ids] - yt[ids]) ** 2)) for s, ids in (('train', tr), ('test', te)) if len(ids)}
        mse_float = {s: float(np.mean((y_float[ids, 0] - yt[ids]) ** 2)) for s, ids in (('train', tr), ('test', te)) if len(ids)}
        sc = float(model.out_scale[0])
        target = nc.get('target_mse')
        info.update(mse=mse, mse_float_reference=mse_float, mse_scaled_output={k: v / sc ** 2 for k, v in mse.items()},
                    target_mse=target)
        L += ["", "| MSE | train | test |", "|---|---|---|",
              f"| fixed point (bit-exact) | {mse.get('train', np.nan):.3g} | {mse.get('test', np.nan):.3g} |",
              f"| same weights in float, exact tanh | {mse_float.get('train', np.nan):.3g} | {mse_float.get('test', np.nan):.3g} |",
              f"| fixed point, in units of the hardware output z | {mse.get('train', np.nan) / sc ** 2:.3g} | "
              f"{mse.get('test', np.nan) / sc ** 2:.3g} |"]
        if target is not None:
            ok = mse.get('test', np.inf) <= float(target)
            info['target_reached'] = bool(ok)
            L.append(f"\nTarget test MSE {float(target):g} (target units): **{'reached' if ok else 'not reached'}**.")
    if nc.get('export_hex', False):
        info['export'] = export_hex(os.path.join(out_dir, 'sim'), model, Xt[te], nc)
        L.append(f"\nExported for the RTL flow: `sim/` ({len(te)} test vectors, rtl_params.json).")
    return dict(lines=L, json=info)


def write_hex(path, v, bits=16):
    m = (1 << bits) - 1
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write("".join(f"{int(x) & m:0{(bits + 3) // 4}X}\n" for x in v.reshape(-1).tolist()))


def export_hex(sim_dir, model, X_points, nc):
    """W<l>.memh (row-major: out x in), B<l>.memh, tanh_LUT.memh, tanh_bp.memh, inputs.hex (the scaled, quantised
    inputs, row-major), expected.hex (bit-exact outputs) and rtl_params.json for mlp_fixed/hw/flow.py."""
    os.makedirs(sim_dir, exist_ok=True)
    q = model.q
    for l, lin in enumerate(model.linears):
        write_hex(os.path.join(sim_dir, f"W{l}.memh"), to_int(lin.weight.detach().cpu(), q['parameters']))
        write_hex(os.path.join(sim_dir, f"B{l}.memh"), to_int(lin.bias.detach().cpu(), q['parameters']))
    write_hex(os.path.join(sim_dir, "tanh_LUT.memh"), model.lut_int.cpu())
    write_hex(os.path.join(sim_dir, "tanh_bp.memh"), model.bp_int.cpu())
    with torch.no_grad():
        u = model.scaled_input(X_points)
        write_hex(os.path.join(sim_dir, "inputs.hex"), to_int(u, q['input']).cpu())
        write_hex(os.path.join(sim_dir, "expected.hex"), model.forward_int(u).cpu())
    n = len(model.linears)
    par = nc.get('parallelization') or [1] * n
    p = dict(widths=model.layers_dims, acts=['tanh'] * (n - 1) + ['linear'], parallelization=list(par)[:n],
             data_w=16, in_frac_w=q['input'][1], param_frac_w=q['parameters'][1], acc_frac_w=q['accumulator'][1],
             pre_frac_w=q['preactivation'][1], tanh_frac_w=q['lut'][1], out_frac_w=q['output'][1],
             lut_size=model.lut_entries, rounding=model.rounding, overflow=model.overflow_mode,
             n_vectors=int(len(X_points)), sim_dir=os.path.abspath(sim_dir),
             output_affine=dict(scale=model.out_scale.tolist(), bias=model.out_bias.tolist()))
    with open(os.path.join(sim_dir, 'rtl_params.json'), 'w', encoding='utf-8') as fh:
        json.dump(p, fh, indent=1)
    return p


SPEC = dict(section='mlp_fixed', label='Fixed-point MLP', file='mlp_fixed', build=build, post=post)


def run(config_path=CONFIG_PATH):
    return run_baseline(config_path, SPEC, __file__)


def load_mlp_fixed(path, device='cpu'):
    ck = torch.load(path, map_location=device)
    if ck.get('implementation') == 'hermes':
        from mlp_fixed.hermes import HermesMLP
        m = HermesMLP(ck['layers'], **ck['build_kwargs'])
    else:
        m = FixedMLP(ck['layers'], **ck['build_kwargs'])
    m.load_state_dict(ck['state_dict'])
    m.eval()
    return m


if __name__ == '__main__':
    run(CONFIG_PATH)
