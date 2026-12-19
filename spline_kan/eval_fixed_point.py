"""
Test error of a trained spline KAN when it is evaluated as the digital hardware of the hardware comparison would
compute it: 16-bit fixed point, piecewise cubics evaluated by Horner's scheme, no retraining.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Every spline_kan.pt below the folders in `paths` is evaluated. The test / train RMSE of the chosen SiLU mode (silu,
default fold) is added to the run's results.json as a new condition, results.test.fixed16 = {rmse, r2}, next to
clean, so experiments/collect_results.py (scaling.model_conditions: {spline_kan: fixed16}), hw_compare.py and
hw_sweep.py (metric: fixed16) use the fixed-point accuracy. Running it again overwrites that entry.

Hardware evaluation of one edge phi(x) = w_b SiLU(x) + w_s spline(x) (as costed in experiments/hw_compare.py):
  1. interval search: compare x with the (non-uniform, data-adapted) knots of the edge's input -> interval m
  2. normalisation (1 MAC): t = x * (1 / h_m) + c_m with c_m = -g_m / h_m (both stored), t in [0, 1)
  3. Horner (k MACs): w_s spline(x) on interval m is exactly a cubic in t; its coefficients are converted offline
  4. base branch, two options:
       lut   1 SiLU LUT read + 1 MAC (w_b * SiLU): LUT with `lut_entries` entries at equal input steps over the
             knot range of the layer input, every entry the middle of SiLU over its interval
       fold  w_b SiLU(x) is fitted together with the spline into the cubic of every interval (least squares):
             no LUT and one MAC less per edge
  5. node: the edge outputs are summed in a wide accumulator and rounded to the next layer's input format
All words have `bits` bits (sign included); the binary point of every quantity (layer inputs, knots, 1/h, t,
c_m, coefficients, LUT entries, node sums) is placed from its range on the training data. Rounding half away from zero,
saturation. The output affine (out_scale z + out_bias) stays in software, as for the digital MLP.

Reported (test set, and train set): RMSE of
  float          the trained model (pykan), as in results.json
  float_poly     the piecewise cubics in floating point (conversion only; fold: includes the SiLU fit)
  fixed          the fixed-point evaluation
plus the number of saturations and of inputs outside the knot range. Details: <run>/fixed_point_eval.json / .md.
"""
import os
import sys
import json
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import torch

CONFIG_PATH = 'configs/spline_kan_fixed_point_config.yaml'


# fixed-point helpers (numpy, int64)
def fmt_for(maxabs, bits):
    """Q format [i, f] with 1 + i + f = bits and the fewest integer bits that hold maxabs."""
    i = 0 if maxabs <= 0 else max(0, int(math.floor(math.log2(maxabs))) + 1)
    i = min(i, bits - 1)
    return [i, bits - 1 - i]


def lim(fmt):
    n = fmt[0] + fmt[1]
    return -(1 << n), (1 << n) - 1


class Sat:
    """Counts saturations."""
    def __init__(self):
        self.n = 0

    def __call__(self, v, fmt):
        lo, hi = lim(fmt)
        self.n += int(np.sum((v < lo) | (v > hi)))
        return np.clip(v, lo, hi)


def rha(x):
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def to_int(x, fmt, sat):
    return sat(rha(np.asarray(x, dtype=np.float64) * (1 << fmt[1])).astype(np.int64), fmt)


def rshift(v, s):
    """Round half away from zero, arithmetic right shift by s >= 0 (int64)."""
    if s <= 0:
        return v << (-s)
    return (v + np.where(v >= 0, 1 << (s - 1), (1 << (s - 1)) - 1)) >> s


# float edge functions
def silu(x):
    return x / (1.0 + np.exp(-x))


def edge_values(lay, x_cols, part):
    """phi of every edge of a pykan KANLayer at x_cols (n, in): array (n, in, out).
    part: 'all' (base + spline), 'spline' (w_s spline only)."""
    from kan.spline import coef2curve
    with torch.no_grad():
        x = torch.as_tensor(x_cols, dtype=torch.float32)
        sp = coef2curve(x_eval=x, grid=lay.grid, coef=lay.coef, k=lay.k).double().numpy()     # (n, in, out)
        ws = lay.scale_sp.detach().double().numpy()                                              # (in, out)
        wb = lay.scale_base.detach().double().numpy()
        m = lay.mask.detach().double().numpy()
    y = ws[None] * sp
    if part == 'all':
        y = y + wb[None] * silu(np.asarray(x_cols, dtype=np.float64))[:, :, None]
    return m[None] * y


def convert_layer(lay, fold, n_fit=16):
    """Per input i: knots g (n_int + 1), and per (interval, edge) the cubic coefficients a[m, i, j, 0..k] in t."""
    g = lay.grid.detach().double().numpy()            # (in, G + 2k + 1): pykan's extended grid
    k = int(lay.k)
    n_in, n_int = g.shape[0], g.shape[1] - 1
    n_out = lay.coef.shape[1]
    tt = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n_fit) + 0.5) / n_fit)    # Chebyshev nodes in [0, 1]
    V = np.vander(tt, k + 1, increasing=True)                            # (n_fit, k+1)
    a = np.zeros((n_int, n_in, n_out, k + 1))
    for m in range(n_int):
        xc = g[:, m][None, :] + tt[:, None] * (g[:, m + 1] - g[:, m])[None, :]        # (n_fit, in)
        y = edge_values(lay, xc, 'all' if fold else 'spline')                         # (n_fit, in, out)
        for i in range(n_in):
            sol, *_ = np.linalg.lstsq(V, y[:, i, :], rcond=None)                       # (k+1, out)
            a[m, i] = sol.T
    return g, a


def poly_eval_float(g, a, x):
    """x (n, in) -> (n, in, out) with the piecewise cubics (end intervals extrapolated)."""
    n_in, n_int = g.shape[0], g.shape[1] - 1
    out = np.zeros((x.shape[0], n_in, a.shape[2]))
    for i in range(n_in):
        m = np.clip(np.searchsorted(g[i], x[:, i], side='right') - 1, 0, n_int - 1)
        t = (x[:, i] - g[i, m]) / (g[i, m + 1] - g[i, m])
        c = a[m, i]                                       # (n, out, k+1)
        y = c[:, :, -1]
        for p in range(c.shape[2] - 2, -1, -1):
            y = y * t[:, None] + c[:, :, p]
        out[:, i] = y
    return out


class Net:
    def __init__(self, model, mode, lut_entries, bits):
        self.m, self.mode, self.E, self.bits = model, mode, int(lut_entries), int(bits)
        self.layers = [convert_layer(lay, fold=(mode == 'fold')) for lay in model.kl]
        self.wb = [(lay.scale_base * lay.mask).detach().double().numpy() for lay in model.kl]

    def scaled(self, X):
        with torch.no_grad():
            return self.m.scale(torch.as_tensor(X, dtype=torch.float32)).double().numpy()

    def out(self, z):
        return z * self.m.out_scale.detach().double().numpy() + self.m.out_bias.detach().double().numpy()

    # float references
    def float_model(self, X):
        with torch.no_grad():
            return self.m(torch.as_tensor(X, dtype=torch.float32)).double().numpy()

    def float_poly(self, X):
        u = self.scaled(X)
        for l, (g, a) in enumerate(self.layers):
            y = poly_eval_float(g, a, u)
            if self.mode == 'lut':
                y = y + self.wb[l][None] * silu(u)[:, :, None]
            u = y.sum(1)
        return self.out(u)

    # formats from the training data
    def calibrate(self, X):
        B = self.bits
        u = self.scaled(X)
        self.f = []
        for l, (g, a) in enumerate(self.layers):
            inv_h = 1.0 / np.diff(g, axis=1)
            f = dict(x=fmt_for(max(np.abs(u).max(), np.abs(g).max()), B), inv_h=fmt_for(np.abs(inv_h).max(), B),
                     cm=fmt_for(np.abs(g[:, :-1] * inv_h).max(), B), t=fmt_for(1.0, B))
            # Horner partial sums: bounded by the sum of |coefficients| (t in [0, 1])
            f['c'] = fmt_for(np.abs(a).sum(-1).max(), B)
            if self.mode == 'lut':
                lo, hi = float(g[:, k_lo(self.m.kl[l])].min()), float(g[:, -1 - k_lo(self.m.kl[l])].max())
                xe = np.linspace(lo, hi, self.E + 1)
                val = 0.5 * (silu(xe[:-1]) + silu(xe[1:]))
                f['lut'] = fmt_for(np.abs(val).max(), B)
                f['wb'] = fmt_for(np.abs(self.wb[l]).max(), B)
                self_lut = dict(bp=xe[1:-1], val=val)
                f['lut_tab'] = self_lut
            y = poly_eval_float(g, a, u)
            if self.mode == 'lut':
                y = y + self.wb[l][None] * silu(u)[:, :, None]
            f['phi'] = fmt_for(np.abs(y).max(), B)
            u = y.sum(1)
            f['node'] = fmt_for(np.abs(u).max(), B)
            self.f.append(f)

    def fixed(self, X):
        sat = Sat()
        outside = 0
        u = self.scaled(X)
        xq = None
        for l, (g, a) in enumerate(self.layers):
            f = self.f[l]
            if xq is None:
                xq = to_int(u, f['x'], sat)                      # input words
            else:
                xq = sat(rshift(xq, xq_frac - f['x'][1]), f['x'])  # node sums -> this layer's input format
            n, n_in = xq.shape
            n_int = g.shape[1] - 1
            gq = to_int(g, f['x'], sat)
            ihq = to_int(1.0 / np.diff(g, axis=1), f['inv_h'], sat)
            cmq = to_int(-g[:, :-1] / np.diff(g, axis=1), f['cm'], sat)      # c_m = -g_m / h_m, stored
            aq = to_int(a, f['c'], sat)
            n_out = a.shape[2]
            acc = np.zeros((n, n_out), dtype=np.int64)          # node accumulator, frac = phi frac
            if self.mode == 'lut':
                tab = f['lut_tab']
                bpq = to_int(tab['bp'], f['x'], sat)
                lutq = to_int(tab['val'], f['lut'], sat)
                wbq = to_int(self.wb[l], f['wb'], sat)
            for i in range(n_in):
                xi = xq[:, i]
                outside += int(np.sum((xi < gq[i, 0]) | (xi > gq[i, -1])))
                m = np.clip(np.searchsorted(gq[i], xi, side='right') - 1, 0, n_int - 1)
                # t = x * inv_h_m + c_m  (1 MAC, wide accumulator), -> t format; end intervals: clamp t to [0, 1]
                fp = f['x'][1] + f['inv_h'][1]                  # fraction bits of the product
                acc_t = xi * ihq[i, m] + rshift(cmq[i, m], f['cm'][1] - fp)
                t = rshift(acc_t, fp - f['t'][1])
                t = np.clip(t, 0, 1 << f['t'][1])
                t = sat(t, f['t'])
                for j in range(n_out):
                    c = aq[m, i, j]                              # (n, k+1)
                    y = c[:, -1].copy()
                    for p in range(c.shape[1] - 2, -1, -1):      # Horner: y = y t + c_p
                        y = sat(rshift(y * t, f['t'][1]) + c[:, p], f['c'])
                    phi = sat(rshift(y, f['c'][1] - f['phi'][1]), f['phi'])
                    if self.mode == 'lut':
                        idx = np.searchsorted(bpq, xi, side='left')     # first breakpoint >= x
                        s = lutq[idx]
                        phi = sat(phi + rshift(wbq[i, j] * s, f['wb'][1] + f['lut'][1] - f['phi'][1]), f['phi'])
                    acc[:, j] += phi
            xq, xq_frac = acc, f['phi'][1]
        lo_hi = self.f[-1]['node']
        z = sat(rshift(xq, xq_frac - lo_hi[1]), lo_hi).astype(np.float64) / (1 << lo_hi[1])
        return self.out(z), sat.n, outside


def k_lo(lay):
    return int(lay.k)


def rmse(p, y):
    p, y = np.asarray(p).reshape(len(y), -1), np.asarray(y).reshape(len(y), -1)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def evaluate_run(run, bits=16, lut_entries=16, write_mode='fold', condition=None, write=True, verbose=True):
    """Evaluate one run folder; with write, add the fixed-point metrics of `write_mode` to its results.json as the
    condition `condition` (default fixed<bits>), next to clean (/ noisy)."""
    from spline_kan.train_spline_kan import load_spline_kan
    from common.datasets import make_dataset
    ck = torch.load(os.path.join(run, 'spline_kan.pt'), map_location='cpu', weights_only=False)
    dc = ck['task']
    if dc.get('type', 'regression') != 'regression':
        print(f"skipped {run}: only regression runs")
        return None
    X, y = make_dataset(dc, np.random.default_rng(int(dc.get('seed', 0))))
    sp = np.load(os.path.join(run, 'split.npz'))
    tr, te = sp['train_idx'], sp['test_idx']
    model = load_spline_kan(os.path.join(run, 'spline_kan.pt'))
    condition = condition or f'fixed{bits}'

    res, lines = {}, [f"# Fixed-point evaluation of `{run}`\n",
                      f"KAN {ck['layers']}, G = {ck['grid']}, k = {ck['k']}; {bits}-bit words, "
                      f"SiLU LUT {lut_entries} entries (mode lut)\n",
                      "Test / train RMSE (same units as results.json) of the trained model in three evaluations:\n",
                      "| SiLU mode | set | RMSE float (pykan, as trained) | RMSE float piecewise cubics | "
                      "RMSE 16-bit fixed point | saturations | inputs outside knots |", "|---|---|---|---|---|---|---|"]
    for mode in ('lut', 'fold'):
        net = Net(model, mode, lut_entries, bits)
        net.calibrate(X[tr])
        res[mode] = {}
        for name, ids in (('train', tr), ('test', te)):
            pf = net.float_model(X[ids])
            pp = net.float_poly(X[ids])
            px, n_sat, n_out = net.fixed(X[ids])
            yy = np.asarray(y[ids], dtype=np.float64).reshape(len(ids), -1)
            r = dict(float=rmse(pf, yy), float_poly=rmse(pp, yy), fixed=rmse(px, yy),
                     r2_fixed=float(1 - np.mean((px.reshape(yy.shape) - yy) ** 2) / np.var(yy)),
                     saturations=n_sat, outside_knots=n_out)
            res[mode][name] = r
            lines.append(f"| {mode} | {name} | {r['float']:.5f} | {r['float_poly']:.5f} | {r['fixed']:.5f} | "
                         f"{n_sat} | {n_out} |")
        res[mode]['formats'] = [{k_: v for k_, v in f.items() if k_ != 'lut_tab'} for f in net.f]
    lines += ["", "lut: w_b SiLU from a LUT (1 read + 1 MAC per edge); fold: SiLU fitted into the cubics (no LUT).",
              f"Written to results.json as condition '{condition}': mode {write_mode}." if write else "",
              "Formats [integer bits, fraction bits] per layer (lut): " + json.dumps(res['lut']['formats'])]
    with open(os.path.join(run, 'fixed_point_eval.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(bits=bits, lut_entries=lut_entries, condition=condition, written_mode=write_mode,
                       results=res), fh, indent=2)
    with open(os.path.join(run, 'fixed_point_eval.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(lines) + "\n")
    if write:
        rp = os.path.join(run, 'results.json')
        with open(rp, encoding='utf-8') as fh:
            rj = json.load(fh)
        for name in ('train', 'test'):
            if name in (rj.get('results') or {}):
                r = res[write_mode][name]
                rj['results'][name][condition] = dict(rmse=r['fixed'], r2=r['r2_fixed'])
        rj['fixed_point_eval'] = dict(condition=condition, bits=bits, silu=write_mode,
                                      lut_entries=lut_entries if write_mode == 'lut' else None,
                                      script='spline_kan/eval_fixed_point.py')
        with open(rp, 'w', encoding='utf-8') as fh:
            json.dump(rj, fh, indent=2)
    if verbose:
        print("\n".join(lines))
    return res


def main(config_path=CONFIG_PATH):
    from common.reporting import load_yaml, find_config
    cfg = load_yaml(find_config(config_path, __file__))
    bits, entries = int(cfg.get('bits', 16)), int(cfg.get('lut_entries', 16))
    silu_mode, cond = cfg.get('silu', 'fold'), cfg.get('condition')
    write = bool(cfg.get('write_results', True))
    if silu_mode not in ('fold', 'lut'):
        raise SystemExit("silu must be fold or lut")
    paths = cfg.get('paths') or []
    runs = []
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        if os.path.isfile(os.path.join(p, 'spline_kan.pt')):
            runs.append(p)
        else:
            for root, _, files in os.walk(p):
                if 'spline_kan.pt' in files:
                    runs.append(root)
    if not runs:
        raise SystemExit('no spline_kan.pt found below the paths in ' + str(config_path))
    summary = []
    for run in sorted(runs):
        try:
            res = evaluate_run(run, bits, entries, silu_mode, cond, write, verbose=len(runs) == 1)
        except Exception as e:                                  # e.g. an incomplete run
            print(f"skipped {run}: {type(e).__name__}: {e}")
            continue
        if res:
            t = res[silu_mode]['test']
            summary.append((run, t['float'], t['fixed'], t['saturations']))
    if len(runs) > 1:
        print(f"test RMSE, SiLU mode {silu_mode}")
        print(f"{'run':70s} float     fixed     saturations")
        for run, a, b, n in summary:
            print(f"{os.path.relpath(run)[-70:]:70s} {a:.5f}  {b:.5f}  {n}")


if __name__ == '__main__':
    main(CONFIG_PATH)
