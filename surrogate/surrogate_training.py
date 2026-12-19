"""
RNPU surrogate model (MLP) trained on the data from surrogate_data_collection.py.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Model:   inputs  = control voltages (in electrode order) + input voltage x            [V]
         output  = I_x, the measured current at that input voltage                      [nA]
         MLP: Linear -> activation, repeated `hidden_layers` times with `width` units, then Linear. No normalization
         layers. Optional input/output scaling is off by default.
         Differences such as I(x) - I(0 V) are left to the user (e.g. inside the KAN): evaluate the model at x and at 0.
Data:    every input point (x, I_x) of the collection, plus the 0 V readings (x = 0) of each configuration
         (by default one averaged point per configuration, see data.zero_levels).
Training: Adam (or SGD/AdamW), MSE loss (optionally weighted by the measured noise), mini-batches, a fixed number of
         epochs; the data are split by control configuration, so validation/test configurations are never seen in
         training.
Noise:   spread of a single absolute reading I_x, from the input values measured several times in the collection,
         fitted as sigma(I) = sqrt(a^2 + (b*|I|)^2) (a = amplifier/white floor, b = part growing with the current).
         Stored with the model (see RNPUSurrogate.noisy_current). The noise of the differential value measured in the
         collection is stored too (meta['noise_model_value']), for reference: subtracting two independently noised
         currents overestimates the noise of a difference, because slow wander cancels in the difference.

Saved in the output directory:
   surrogate.pt          state_dict + metadata (architecture, input order, ranges, noise models, scaling)
   surrogate_meta.json   the same metadata, readable
   training_log.csv      losses per epoch
   training_report.md    metrics: error vs measured noise, per current level, per split
   training.png          loss curves, parity plot, error vs current
   surrogate_smoothness.png  measured points of a few test configurations vs the surrogate on a fine input grid

Using the model elsewhere (e.g. in a KAN):
   from surrogate.surrogate_training import load_surrogate     # with the akan folder on sys.path
   model = load_surrogate('.../surrogate.pt')        # torch.nn.Module, differentiable w.r.t. its inputs
   i_x = model(torch.tensor([[c0, x]]))[:, 0]        # columns: model.meta['inputs'] (controls..., input)
   i_noisy = model.noisy_current(inputs)             # I_x + Gaussian noise of the measured size
"""
import os
import sys
import json
import time
import shutil
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

CONFIG_PATH = 'configs/surrogate_training_config.yaml'

ACTIVATIONS = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'elu': nn.ELU, 'gelu': nn.GELU, 'silu': nn.SiLU,
               'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid, 'softplus': nn.Softplus}
OUTPUTS = ['I_x']


class RNPUSurrogate(nn.Module):
    def __init__(self, n_in, n_out=1, hidden_layers=5, width=90, activation='relu', meta=None):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)}")
        layers, d = [], n_in
        for _ in range(hidden_layers):
            layers += [nn.Linear(d, width), ACTIVATIONS[activation]()]
            d = width
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        self.meta = meta or {}
        # optional scaling (identity unless enabled in the config); kept as buffers so they are saved with the model
        self.register_buffer('in_offset', torch.zeros(n_in))
        self.register_buffer('in_scale', torch.ones(n_in))
        self.register_buffer('out_offset', torch.zeros(n_out))
        self.register_buffer('out_scale', torch.ones(n_out))

    def forward(self, inputs):
        return self.net((inputs - self.in_offset) / self.in_scale) * self.out_scale + self.out_offset

    # helpers for simulations
    def noise_sigma(self, current):
        """Measured spread [nA] of a single absolute reading at the given current [nA]."""
        nm = self.meta.get('noise_model') or {}
        if not nm:
            return torch.zeros_like(current)
        i = current.abs()
        if nm['type'] == 'fit':
            return torch.sqrt(torch.tensor(nm['a'] ** 2, dtype=i.dtype, device=i.device) + (nm['b'] * i) ** 2)
        return torch.from_numpy(np.interp(i.detach().cpu().numpy(), nm['I'], nm['sigma'])).to(i)

    def noisy_current(self, inputs, generator=None):
        """Predicted I_x plus Gaussian noise of the measured size, shape (n,)."""
        i_x = self(inputs)[:, 0]
        return i_x + self.noise_sigma(i_x) * torch.randn(i_x.shape, generator=generator, device=i_x.device,
                                                         dtype=i_x.dtype)


def load_surrogate(path, device='cpu', hints=()):
    """Trained surrogate. A stored absolute path from another computer (other user folder) is found again below
    the akan folder (common/paths.py)."""
    from common.paths import find_file
    path = find_file(path, hints)
    ck = torch.load(path, map_location=device)
    m = ck['meta']
    model = RNPUSurrogate(len(m['inputs']), len(m['outputs']), m['hidden_layers'], m['width'], m['activation'], meta=m)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model


def load_yaml(path):
    import yaml
    with open(path, encoding='utf-8') as fh:
        return yaml.safe_load(fh)


def _drift_gain(f, d, is_ref, val, t, drift_correction, log):
    """Gain of the reference runs over time (first = 1), as a function of time; ones without correction."""
    if drift_correction:
        ref_t = np.unique(t[is_ref])
        if len(ref_t) >= 2:
            g = np.array([np.mean(np.abs(val[is_ref & (t == tt)])) for tt in ref_t])
            g = g / g[0]
            log.append(f"- `{os.path.basename(f)}`: drift correction from {len(ref_t)} reference runs, gain "
                       f"{g.min():.4f}–{g.max():.4f} (first reference = 1)")
            return lambda tt: np.interp(tt, ref_t, g)
        log.append(f"- `{os.path.basename(f)}`: fewer than 2 reference runs, no drift correction")
    return lambda tt: np.ones_like(np.asarray(tt, float))


def load_data(files, include_reference, drift_correction, zero_levels, log):
    """Rows: electrode voltages -> I_x. Measured points plus, optionally, the 0 V readings of every configuration.

    Returns X, Y, configuration key per row, noise arrays, column electrodes, the input electrode (old format;
    None for the electrode-agnostic format) and the swept column per row (-1 = none, joint sampling)."""
    if all('points_V' in np.load(f, allow_pickle=False).files for f in files):
        return load_data_v2(files, include_reference, drift_correction, zero_levels, log)
    X, Y, cfg_key, noise_abs, noise_val, ctrl_el, input_el = [], [], [], [], [], None, None
    for fi, f in enumerate(files):
        d = np.load(f, allow_pickle=False)
        if 'points_V' in d.files:
            sys.exit(f"{f} is in the new (electrode-agnostic) format, the other files are not: train them separately")
        el = [int(e) for e in d['control_electrodes']]
        if ctrl_el is None:
            ctrl_el, input_el = el, int(d['input_electrode'])
        elif el != ctrl_el:
            sys.exit(f"{f}: control electrodes {el} differ from the first file {ctrl_el}")
        is_ref = d['points_is_ref'].astype(bool)
        cid = d['points_config_id']
        val = d['points_value'].astype(float)
        i_x = d['points_I_x'].astype(float)
        t = d['points_t_s'].astype(float)

        # drift: gain of the reference runs over time, interpolated
        ref_t, g = np.array([]), np.array([])
        if drift_correction:
            ref_t = np.unique(t[is_ref])
            if len(ref_t) >= 2:
                g = np.array([np.mean(np.abs(val[is_ref & (t == tt)])) for tt in ref_t])
                g = g / g[0]
                log.append(f"- `{os.path.basename(f)}`: drift correction from {len(ref_t)} reference runs, gain "
                           f"{g.min():.4f}–{g.max():.4f} (first reference = 1)")
            else:
                ref_t = np.array([])
                log.append(f"- `{os.path.basename(f)}`: fewer than 2 reference runs, no drift correction")
        gain_at = (lambda tt: np.interp(tt, ref_t, g)) if len(ref_t) else (lambda tt: np.ones_like(np.asarray(tt, float)))

        keep = np.ones(len(i_x), bool) if include_reference else ~is_ref
        X.append(np.c_[d['points_controls'][keep], d['points_x'][keep]])
        Y.append((i_x / gain_at(t))[keep][:, None])
        cfg_key += [f"{fi}:{c}" for c in cid[keep]]
        n_pts = int(keep.sum())

        # 0 V readings (x = 0): one averaged point per configuration, all of them, or none
        n_zero = 0
        if zero_levels in ('mean', 'all') and 'levels_kind' in d.files:
            ctrl_of = {int(c): row for c, row in zip(d['config_ids'], d['config_controls'])}
            t_of = {int(c): float(tt) for c, tt, r in zip(cid, t, is_ref) if not r}   # one run per non-ref config
            lk, lc, lm = d['levels_kind'], d['levels_config_id'], d['levels_mean'].astype(float)
            for c in np.unique(lc):
                c = int(c)
                if c not in t_of:          # reference runs (several runs share one id) are not used here
                    continue
                z = lm[(lc == c) & (lk == 0)]
                if not len(z):
                    continue
                zz = [z.mean()] if zero_levels == 'mean' else list(z)
                X.append(np.array([list(ctrl_of[c]) + [0.0]] * len(zz)))
                Y.append((np.array(zz) / gain_at(t_of[c]))[:, None])
                cfg_key += [f"{fi}:{c}"] * len(zz)
                n_zero += len(zz)

        if 'noise_kind' in d.files:
            k = d['noise_kind'] == 'repeat'
            noise_abs.append(np.c_[d['noise_I'][k], d['noise_sigma_level'][k], d['noise_n'][k]])
            noise_val.append(np.c_[d['noise_I_eff'][k], d['noise_sigma'][k], d['noise_n'][k]])
        log.append(f"- `{f}`: {n_pts} input points + {n_zero} points at 0 V from "
                   f"{len(set(cid[keep]))} configurations")
    X, Y = np.vstack(X).astype(np.float32), np.vstack(Y).astype(np.float32)
    noise_abs = np.vstack(noise_abs) if noise_abs else np.zeros((0, 3))
    noise_val = np.vstack(noise_val) if noise_val else np.zeros((0, 3))
    return X, Y, np.array(cfg_key), noise_abs, noise_val, ctrl_el + [input_el], input_el, \
        np.full(len(X), X.shape[1] - 1)


def load_data_v2(files, include_reference, drift_correction, zero_levels, log):
    """Electrode-agnostic format (surrogate_data_collection.py format_version 2): every point has its full voltage
    vector; columns = electrodes in order. Modes fixed_input, rotate and joint."""
    X, Y, cfg_key, sweep, noise_abs, noise_val, electrodes = [], [], [], [], [], [], None
    for fi, f in enumerate(files):
        d = np.load(f, allow_pickle=False)
        el = [int(e) for e in d['electrodes']]
        if electrodes is None:
            electrodes = el
        elif el != electrodes:
            sys.exit(f"{f}: electrodes {el} differ from the first file {electrodes}")
        mode = str(d['sampling_mode'])
        is_ref = d['points_is_ref'].astype(bool)
        cid, t = d['points_config_id'], d['points_t_s'].astype(float)
        gain_at = _drift_gain(f, d, is_ref, d['points_value'].astype(float), t, drift_correction, log)
        keep = np.ones(len(cid), bool) if include_reference else ~is_ref
        X.append(d['points_V'][keep])
        Y.append((d['points_I_x'].astype(float) / gain_at(t))[keep][:, None])
        cfg_key += [f"{fi}:{c}" for c in cid[keep]]
        sweep += list(d['points_swept'][keep])
        n_pts = int(keep.sum())

        # 0 V levels (the swept electrode back at 0 V, or all electrodes at 0 V in joint mode)
        n_zero = 0
        if zero_levels in ('mean', 'all'):
            lk, lr, lc = d['levels_kind'], d['levels_is_ref'].astype(bool), d['levels_config_id']
            lt, lV, lm, ls = d['levels_t_s'].astype(float), d['levels_V'], d['levels_mean'].astype(float), d['levels_swept']
            for c in np.unique(lc[(lk == 0) & ~lr]):
                k = (lc == c) & (lk == 0) & ~lr
                z = lm[k] / gain_at(lt[k])
                zz = [z.mean()] if zero_levels == 'mean' else list(z)
                X.append(np.repeat(lV[k][:1], len(zz), 0))
                Y.append(np.array(zz)[:, None])
                cfg_key += [f"{fi}:{c}"] * len(zz)
                sweep += [int(ls[k][0])] * len(zz)
                n_zero += len(zz)
        if 'noise_kind' in d.files:
            k = d['noise_kind'] == 'repeat'
            noise_abs.append(np.c_[d['noise_I'][k], d['noise_sigma_level'][k], d['noise_n'][k]])
            noise_val.append(np.c_[d['noise_I_eff'][k], d['noise_sigma'][k], d['noise_n'][k]])
        log.append(f"- `{f}` ({mode}): {n_pts} points + {n_zero} points at 0 V from {len(set(cid[keep]))} "
                   + ("calls" if mode == 'joint' else "configurations"))
    X, Y = np.vstack(X).astype(np.float32), np.vstack(Y).astype(np.float32)
    noise_abs = np.vstack(noise_abs) if noise_abs else np.zeros((0, 3))
    noise_val = np.vstack(noise_val) if noise_val else np.zeros((0, 3))
    sweep = np.array([electrodes.index(e) if e >= 0 else -1 for e in sweep])
    return X, Y, np.array(cfg_key), noise_abs, noise_val, electrodes, None, sweep


def fit_noise_model(noise, kind):
    """Pool the repeat-group variances in current bins (unbiased, unlike averaging many small-sample std's), then
    fit sigma(I) = sqrt(a^2 + (b I)^2) to the pooled values in log space, weighted by degrees of freedom."""
    if len(noise) < 3:
        return None
    I, s, n = noise[:, 0], noise[:, 1], noise[:, 2]
    edges = np.array([0, 0.3, 1, 3, 10, 30, 100, 300, 1000, np.inf])
    tab_I, tab_s, tab_dof = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (I >= lo) & (I < hi)
        if k.sum():
            dof = n[k] - 1
            tab_I.append(float(np.average(I[k], weights=dof)))
            tab_s.append(float(np.sqrt(np.average(s[k] ** 2, weights=dof))))
            tab_dof.append(float(dof.sum()))
    tab_I, tab_s, tab_dof = np.array(tab_I), np.array(tab_s), np.array(tab_dof)
    table = dict(I=tab_I.tolist(), sigma=tab_s.tolist(), dof=tab_dof.tolist())
    if kind == 'table' or len(tab_I) < 2:
        return dict(type='table', **table)
    a_grid = np.geomspace(max(tab_s.min() / 30, 1e-6), tab_s.max(), 200)
    b_grid = np.r_[0.0, np.geomspace(1e-6, max(tab_s / np.maximum(tab_I, 1e-9)) * 3, 200)]
    A, B = np.meshgrid(a_grid, b_grid, indexing='ij')
    model = np.sqrt(A[..., None] ** 2 + (B[..., None] * tab_I) ** 2)
    cost = (tab_dof * (np.log(model) - np.log(tab_s)) ** 2).sum(-1)
    ia, ib = np.unravel_index(np.argmin(cost), cost.shape)
    pred = np.sqrt(a_grid[ia] ** 2 + (b_grid[ib] * tab_I) ** 2)
    return dict(type='fit', a=float(a_grid[ia]), b=float(b_grid[ib]),
                max_rel_dev=float(np.max(np.abs(pred / tab_s - 1))), **table)


def noise_sigma_np(nm, current):
    i = np.abs(current)
    if not nm:
        return np.full_like(i, np.nan)
    if nm['type'] == 'fit':
        return np.sqrt(nm['a'] ** 2 + (nm['b'] * i) ** 2)
    return np.interp(i, nm['I'], nm['sigma'])


def run_training(config_path=CONFIG_PATH):
    if not os.path.exists(config_path):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.path.basename(config_path))
        if not os.path.exists(alt):
            sys.exit(f"Config file not found: {config_path} (set CONFIG_PATH at the top of surrogate_training.py)")
        config_path = alt
    cfg = load_yaml(config_path)
    dc, mc, tc = cfg['data'], cfg['model'], cfg['training']
    zero_levels = dc.get('zero_levels', 'mean')
    assert zero_levels in ('mean', 'all', 'none'), "data.zero_levels must be mean, all or none"
    seed = int(tc.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = tc.get('device', 'auto')
    dev = torch.device('cuda' if (dev == 'auto' and torch.cuda.is_available()) else ('cpu' if dev == 'auto' else dev))

    log = []
    X, Y, key, noise_abs, noise_val, electrodes, input_el, sweep_col = load_data(
        dc['files'], dc.get('include_reference', False), dc.get('drift_correction', True), zero_levels, log)
    nm_kind = cfg.get('noise_model', {}).get('type', 'fit')
    nm = fit_noise_model(noise_abs, nm_kind)
    nm_val = fit_noise_model(noise_val, nm_kind)

    # split by configuration
    cfgs = np.unique(key)
    rng = np.random.default_rng(int(dc.get('split_seed', 0)))
    cfgs = cfgs[rng.permutation(len(cfgs))]
    f_tr, f_va, _ = dc.get('split', [0.8, 0.1, 0.1])
    n_tr = int(round(f_tr * len(cfgs)))
    n_va = int(round(f_va * len(cfgs)))
    if len(cfgs) >= 3:
        n_tr = min(max(n_tr, 1), len(cfgs) - 2)
        n_va = max(n_va, 1)
    split = {'train': set(cfgs[:n_tr]), 'val': set(cfgs[n_tr:n_tr + n_va]), 'test': set(cfgs[n_tr + n_va:])}
    idx = {s: np.flatnonzero([k in v for k in key]).astype(np.int64) for s, v in split.items()}

    if input_el is None:                    # electrode-agnostic data: any electrode can be input or control
        names, ctrl_el = [f'el{e}' for e in electrodes], None
    else:
        ctrl_el = electrodes[:-1]
        names = [f'ctrl_el{e}' for e in ctrl_el] + [f'input_el{input_el}']
    meta = dict(inputs=names, electrodes=electrodes, control_electrodes=ctrl_el,
                input_electrode=input_el, outputs=OUTPUTS, units={'inputs': 'V', 'outputs': 'nA'},
                hidden_layers=int(mc.get('hidden_layers', 5)), width=int(mc.get('width', 90)),
                activation=mc.get('activation', 'relu'),
                input_ranges=np.c_[X.min(0), X.max(0)].tolist(), noise_model=nm, noise_model_value=nm_val,
                protocol='return-to-zero; I_x read 5-15 ms after each edge (see the collection config)',
                zero_levels=zero_levels, data_files=[os.path.abspath(f) for f in dc['files']],
                drift_correction=bool(dc.get('drift_correction', True)),
                trained=datetime.now().strftime('%Y-%m-%d %H:%M'), training=tc, seed=seed)
    model = RNPUSurrogate(X.shape[1], 1, meta['hidden_layers'], meta['width'], meta['activation'], meta).to(dev)
    tr = idx['train']
    if mc.get('normalize_inputs', False):
        model.in_offset.copy_(torch.tensor(X[tr].mean(0)))
        model.in_scale.copy_(torch.tensor(X[tr].std(0) + 1e-9))
    if mc.get('normalize_outputs', False):
        model.out_offset.copy_(torch.tensor(Y[tr].mean(0)))
        model.out_scale.copy_(torch.tensor(Y[tr].std(0) + 1e-9))

    # per-sample weights (optional): 1 / sigma^2 of the measured noise at that current, mean 1 on the training set
    w_all = np.ones(len(X), np.float32)
    if tc.get('loss', 'mse') == 'weighted_mse':
        if not nm:
            sys.exit("weighted_mse needs noise information (repeat groups) in the data")
        w_all = (1.0 / noise_sigma_np(nm, Y[:, 0]) ** 2).astype(np.float32)
        w_all /= w_all[tr].mean()

    Xt, Yt, Wt = (torch.tensor(a, device=dev) for a in (X, Y, w_all))
    opt_name = tc.get('optimizer', 'adam').lower()
    lr, wd = float(tc.get('learning_rate', 1e-4)), float(tc.get('weight_decay', 0.0))
    opt = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW, 'sgd': torch.optim.SGD}[opt_name](
        model.parameters(), lr=lr, weight_decay=wd)
    bs, epochs = int(tc.get('batch_size', 128)), int(tc.get('epochs', 100))

    def loss_on(ids):
        if len(ids) == 0:
            return float('nan')
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for s in range(0, len(ids), 8192):
                b = torch.as_tensor(ids[s:s + 8192], dtype=torch.long, device=dev)
                tot += (Wt[b, None] * (model(Xt[b]) - Yt[b]) ** 2).mean(1).sum().item()
        return tot / len(ids)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = cfg.get('output', {}).get('dir')
    # a set folder gets the date and time appended, so every run has its own folder: <dir>_<date_time>
    out_dir = (base.rstrip('/\\') + '_' + ts) if base else os.path.join(
        os.path.dirname(os.path.abspath(dc['files'][0])), 'surrogate_models', ts)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(config_path, os.path.join(out_dir, 'surrogate_training_config.yaml'))   # settings of this run
    print(f"Config: {config_path}\nData: {len(X)} points, {len(cfgs)} configurations "
          f"(train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])}), "
          f"inputs {meta['inputs']}, output I_x, device {dev}\nOutput: {out_dir}")

    hist, best, best_state = [], np.inf, None
    t0 = time.time()
    g = torch.Generator(device='cpu').manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for s in range(0, len(perm), bs):
            b = torch.as_tensor(perm[s:s + bs], dtype=torch.long, device=dev)
            loss = (Wt[b, None] * (model(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        l_tr, l_va = loss_on(tr), loss_on(idx['val'])
        hist.append((ep, l_tr, l_va))
        if tc.get('keep_best', True) and l_va < best:
            best, best_state = l_va, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % max(1, epochs // 20) == 0 or ep == epochs:
            print(f"epoch {ep:4d}  train {l_tr:.5g}  val {l_va:.5g}  ({time.time() - t0:.0f} s)")
    if best_state is not None:
        model.load_state_dict(best_state)
        meta['best_epoch'] = int(min(hist, key=lambda h: h[2] if not np.isnan(h[2]) else np.inf)[0])

    model.eval()
    with torch.no_grad():
        P = np.vstack([model(Xt[s:s + 8192]).cpu().numpy() for s in range(0, len(X), 8192)])
    metrics = {}
    for s, ids in idx.items():
        if len(ids) == 0:
            continue
        err = P[ids, 0] - Y[ids, 0]
        metrics[s] = {'I_x': dict(rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))))}
    # measured current range (all data used for training, after drift correction), and normalised errors
    cr = current_range(Y[:, 0])
    meta['current_range'] = cr
    for s, m in metrics.items():
        m['I_x'].update(nrmse_range=m['I_x']['rmse'] / cr['range'], nrmse_p1_p99=m['I_x']['rmse'] / cr['span_p1_p99'],
                        nrmse_std=m['I_x']['rmse'] / cr['std'])
    meta['metrics'] = metrics

    with open(os.path.join(out_dir, 'training_log.csv'), 'w', encoding='utf-8') as fh:
        fh.write('epoch,train_loss,val_loss\n' + '\n'.join(f'{e},{a:.8g},{b:.8g}' for e, a, b in hist) + '\n')
    torch.save({'state_dict': model.state_dict(), 'meta': meta}, os.path.join(out_dir, 'surrogate.pt'))
    with open(os.path.join(out_dir, 'surrogate_meta.json'), 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, indent=1, default=float)

    write_report(out_dir, meta, metrics, X, Y, P, idx, nm, log, hist, config_path)
    make_plots(out_dir, hist, Y, P, idx, nm)
    make_smoothness_plot(out_dir, model, X, Y, key, idx, nm, dev, sweep_col, electrodes)
    print(f"Saved model and report to {out_dir}")
    return out_dir


def current_range(I):
    """Range of the measured currents [nA]: min, max, max - min, 1st-99th percentile span (robust to single
    outliers), std."""
    I = np.asarray(I, float)
    p1, p99 = np.percentile(I, [1, 99])
    return dict(min=float(I.min()), max=float(I.max()), range=float(I.max() - I.min()), p1=float(p1), p99=float(p99),
                span_p1_p99=float(p99 - p1), std=float(I.std()), n=int(len(I)))


def write_report(out_dir, meta, metrics, X, Y, P, idx, nm, log, hist, config_path):
    L = ["# RNPU surrogate training report\n",
         f"Trained {meta['trained']} from `{os.path.basename(config_path)}`. Inputs {meta['inputs']} [V] → output "
         f"I_x [nA]. MLP {meta['hidden_layers']} × {meta['width']} {meta['activation']}, "
         f"{meta['training'].get('optimizer', 'adam')} lr {meta['training'].get('learning_rate')}, "
         f"{meta['training'].get('epochs')} epochs, batch {meta['training'].get('batch_size')}, "
         f"loss {meta['training'].get('loss', 'mse')}, 0 V readings: {meta['zero_levels']}"
         + (f", best validation epoch {meta['best_epoch']}" if 'best_epoch' in meta else '') + ".\n",
         "## Data\n"] + log + [""]
    cr = meta.get('current_range')
    if cr:
        L += ["## Measured current range\n",
              f"I_x of all points used for training (after drift correction): min {cr['min']:.4g} nA, max "
              f"{cr['max']:.4g} nA, range (max − min) **{cr['range']:.4g} nA**; 1st–99th percentile "
              f"{cr['p1']:.4g} to {cr['p99']:.4g} nA (span {cr['span_p1_p99']:.4g} nA); std {cr['std']:.4g} nA.\n"]
    L += ["## Error per split [nA]\n",
          "| split | points | I_x RMSE | I_x MAE | RMSE / range | RMSE / (p99 − p1) | RMSE / std |",
          "|---|---|---|---|---|---|---|"]
    for s, m in metrics.items():
        q = m['I_x']
        L.append(f"| {s} | {len(idx[s])} | {q['rmse']:.4f} | {q['mae']:.4f} | "
                 + (f"{100 * q['nrmse_range']:.3f} % | {100 * q['nrmse_p1_p99']:.3f} % | {q['nrmse_std']:.4f} |"
                    if 'nrmse_range' in q else "— | — | — |"))
    if nm and len(idx['test']):
        L += ["\n## Test error vs measured noise\n",
              "The surrogate cannot be more accurate than the device is repeatable. A ratio near 1 means the model "
              "error is at the noise level; clearly above 1 means the model can still improve (more data, larger "
              "model, longer training).\n",
              "Noise model (single absolute reading): " +
              (f"σ = sqrt({nm['a']:.4g}² + ({nm['b']:.4g}·|I|)²) nA; largest deviation from the pooled measurements "
               f"{100 * nm['max_rel_dev']:.0f} %" if nm['type'] == 'fit' else "binned table") + "\n",
              "Pooled measured noise: " + ", ".join(f"{i:.3g} nA → {sg:.3g} nA" for i, sg in zip(nm['I'], nm['sigma'])) + "\n",
              "| |I_x| [nA] | test points | RMSE [nA] | measured noise σ [nA] | ratio |",
              "|---|---|---|---|---|"]
        ids = idx['test']
        err = P[ids, 0] - Y[ids, 0]
        sig = noise_sigma_np(nm, Y[ids, 0])
        cur = np.abs(Y[ids, 0])
        for lo, hi in zip([0, 1, 3, 10, 30, 100, 300, 1000], [1, 3, 10, 30, 100, 300, 1000, np.inf]):
            k = (cur >= lo) & (cur < hi)
            if k.sum() < 5:
                continue
            r, sg = np.sqrt(np.mean(err[k] ** 2)), np.sqrt(np.mean(sig[k] ** 2))
            L.append(f"| {lo:g}–{'' if np.isinf(hi) else f'{hi:g}'} | {k.sum()} | {r:.4f} | {sg:.4f} | {r / sg:.2f} |")
        r, sg = np.sqrt(np.mean(err ** 2)), np.sqrt(np.mean(sig ** 2))
        L.append(f"| all | {len(ids)} | {r:.4f} | {sg:.4f} | {r / sg:.2f} |")
    nv = meta.get('noise_model_value')
    if nv and nv.get('type') == 'fit':
        L.append(f"\nFor reference, noise of the differential value I(x) − I(0 V) measured in the collection: "
                 f"σ = sqrt({nv['a']:.4g}² + ({nv['b']:.4g}·I)²) nA, I = max(|I_x|, |I_0V|) (stored as "
                 f"meta['noise_model_value']).")
    L += ["\n## Training curve\n", f"Final train loss {hist[-1][1]:.5g}, final validation loss {hist[-1][2]:.5g}."]
    h = np.array(hist)
    n10 = max(2, len(h) // 10)
    if len(h) >= 20:
        early, late = np.nanmin(h[-2 * n10:-n10, 2]), np.nanmin(h[-n10:, 2])
        best_ep = int(h[np.nanargmin(h[:, 2]), 0])
        if late < 0.95 * early:
            L.append(f"\n**Still improving:** the validation loss fell {100 * (1 - late / early):.0f} % over the last "
                     f"{n10} epochs → train longer (more epochs or a higher learning rate).")
        elif best_ep < 0.7 * len(h) and np.nanmin(h[-n10:, 2]) > 1.1 * np.nanmin(h[:, 2]):
            L.append(f"\n**Overfitting:** best validation loss at epoch {best_ep}, worse afterwards → smaller model, "
                     f"fewer epochs or more configurations.")
        else:
            L.append("\nThe validation loss has levelled off.")
    L += ["\n## Smoothness\n",
          "`surrogate_smoothness.png`: for a few test configurations (never seen in training), the measured I_x "
          "points (with ±σ of the noise model) and the surrogate's I_x on a fine input grid with the same control "
          "voltages. Kinks or wiggles between the measured points are not in the data: they come from the model "
          "(e.g. ReLU) and a KAN trained on this surrogate can exploit them, which the hardware will not reproduce."]
    L.append("")
    with open(os.path.join(out_dir, 'training_report.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")


def make_plots(out_dir, hist, Y, P, idx, nm):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    h = np.array(hist)
    ax[0].semilogy(h[:, 0], h[:, 1], label='train')
    ax[0].semilogy(h[:, 0], h[:, 2], label='validation')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].legend(); ax[0].set_title('Loss')
    for s, c in (('train', '0.7'), ('test', 'C3')):
        if len(idx[s]):
            ax[1].plot(Y[idx[s], 0], P[idx[s], 0], '.', ms=2, color=c, label=s)
    lim = [Y[:, 0].min(), Y[:, 0].max()]
    ax[1].plot(lim, lim, 'k-', lw=0.8)
    ax[1].set_xlabel('measured I_x [nA]'); ax[1].set_ylabel('predicted I_x [nA]')
    ax[1].legend(); ax[1].set_title('Parity')
    ids = idx['test'] if len(idx['test']) else idx['val']
    if len(ids):
        cur = np.abs(Y[ids, 0])
        ax[2].loglog(cur + 1e-3, np.abs(P[ids, 0] - Y[ids, 0]) + 1e-6, '.', ms=2, color='C0', label='|test error|')
        if nm:
            ii = np.logspace(np.log10(max(cur.min(), 1e-3)), np.log10(cur.max() + 1e-3), 100)
            ax[2].loglog(ii, noise_sigma_np(nm, ii), 'k-', label='measured noise σ')
        ax[2].set_xlabel('|I_x| [nA]'); ax[2].set_ylabel('[nA]'); ax[2].legend()
        ax[2].set_title('Error vs current')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'training.png'), dpi=120)
    plt.close(fig)


def make_smoothness_plot(out_dir, model, X, Y, key, idx, nm, dev, sweep_col, electrodes, n_configs=6, n_grid=400):
    """Measured points of a few test configurations vs the surrogate on a fine grid of the swept electrode."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ids = next((idx[s] for s in ('test', 'val', 'train') if len(idx[s])), None)
    if ids is None:
        return
    ids = ids[sweep_col[ids] >= 0]          # joint sampling has no sweeps to compare with
    if not len(ids):
        return
    keys, counts = np.unique(np.asarray(key)[ids], return_counts=True)
    chosen = keys[np.argsort(-counts, kind='stable')][:n_configs]
    nc = 3 if len(chosen) > 4 else len(chosen)
    nr = int(np.ceil(len(chosen) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.6 * nr), squeeze=False)
    model.eval()
    for a, k in zip(axs.flat, chosen):
        sel = ids[np.asarray(key)[ids] == k]
        col = int(sweep_col[sel[0]])
        xs = np.linspace(X[:, col].min(), X[:, col].max(), n_grid)
        others = [c for c in range(X.shape[1]) if c != col]
        ctrl = X[sel[0], others]
        G = np.tile(X[sel[0]], (n_grid, 1)).astype(np.float32)
        G[:, col] = xs
        with torch.no_grad():
            g = model(torch.tensor(G, device=dev)).cpu().numpy()[:, 0]
        o = np.argsort(X[sel, col])
        xm, ym = X[sel, col][o], Y[sel, 0][o]
        if nm:
            a.errorbar(xm, ym, yerr=noise_sigma_np(nm, ym), fmt='o', ms=3, color='0.4', elinewidth=0.8,
                       label='measured (±σ)')
        else:
            a.plot(xm, ym, 'o', ms=3, color='0.4', label='measured')
        a.plot(xs, g, 'C3-', lw=1.2, label='surrogate')
        a.set_title('config %s, swept el%d\nothers ' % (k, electrodes[col]) + ', '.join(
            'el%d %.2f' % (electrodes[c], v) for c, v in zip(others, ctrl)) + ' V', fontsize=8)
        a.set_xlabel('el%d [V]' % electrodes[col]); a.set_ylabel('I_x [nA]')
    for a in list(axs.flat)[len(chosen):]:
        a.axis('off')
    axs.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'surrogate_smoothness.png'), dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    run_training(CONFIG_PATH)
