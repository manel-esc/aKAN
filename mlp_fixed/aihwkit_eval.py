"""
HERMES-like MLPs on phase-change memory (PCM) with IBM AIHWKIT: the trained networks of mlp_fixed (implementation:
hermes) converted to analog layers, fine-tuned with hardware-aware training, and evaluated under AIHWKIT's PCM model
(programming noise, read noise, conductance drift, global drift compensation, 8-bit input DACs and ADCs).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH. It needs a separate
environment with aihwkit (Linux / WSL, Python >= 3.12; see README.md), next to the usual packages of this folder.

For every run (a folder with mlp_fixed.pt, config.yaml and split.npz, e.g. below a size sweep):
  1. the same data and train / test split as in its training (rebuilt from config.yaml, indices from split.npz)
  2. float copy of the trained network: input scaling, linear layers + activation, output affine (as trained)
  3. convert_to_analog: every linear layer becomes an AnalogLinear on tiles of tile.size x tile.size (HERMES core:
     256 x 256), biases, the activation clipping and the output affine stay digital (HERMES local digital units);
     with tile.calibrate_ranges, the input (DAC) range and the ADC bound of every layer are calibrated on the
     training data, as the HERMES-like model calibrates its converters (otherwise one fixed ADC bound wastes most of
     its 8 bits on small layers)
  4. condition `convert_condition` (e.g. pcmconv): the converted network evaluated without fine-tuning
  5. hardware-aware fine-tuning (hwa.epochs > 0): training with the analog forward pass (weight noise of the
     `modifier`, output noise, DAC / ADC quantisation, learned input ranges), AnalogAdam / AnalogSGD
  6. evaluation at every time of `evaluation.times`: n_draws times program_analog_weights() (a fresh programming
     error) + drift_analog_weights(t) (drift to t after programming, then global drift compensation); mean ± std
The results are written into the run's own results.json as new conditions (results.<split>.<condition>; names
without underscores), so experiments/collect_results.py and experiments/hw_compare.py (family hermes,
metric: <condition>) use them. The settings of every condition are stored under 'aihwkit_eval' in results.json.

Saved in results/aihwkit_eval/<date_time>/: aihwkit_eval.md (one row per run), aihwkit_eval.csv, config.yaml; with
save_model, the fine-tuned analog network as mlp_aihwkit.pt in every run folder.
"""
import os
import sys
import glob
import json
import copy
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import torch
import torch.nn as nn

from common.config import save_config
from common.reporting import load_yaml, find_config, make_out_dir, _clean
from common.datasets import make_dataset, split_indices
from common.metrics import task_metrics, metric_names

CONFIG_PATH = 'configs/aihwkit_eval_config.yaml'


class FloatMLP(nn.Module):
    """Float copy of a trained HermesMLP: input scaling to [-1, 1], linear layers + activation, output affine. The
    saturations of the HERMES-like model are kept as digital operations (local digital units), because the trained
    network relies on them: ReLU clipped at the INT8 activation range act_max of each hidden layer, and the network
    output (before the affine) clipped at the output quantiser's range. Without them the float copy can be much
    worse than the trained network."""

    def __init__(self, hm, clips=True):
        super().__init__()
        mods = []
        for l, lin in enumerate(hm.linears):
            new = nn.Linear(lin.in_features, lin.out_features)
            new.load_state_dict(lin.state_dict())
            mods.append(new)
            if l < len(hm.linears) - 1:
                if hm.activation == 'relu':
                    mods.append(nn.Hardtanh(0.0, float(hm.act_max[l])) if clips else nn.ReLU())
                else:                                                   # tanh_pwl / tanh -> exact tanh
                    mods.append(nn.Tanh())
        self.layers = nn.Sequential(*mods)
        self.out_clip = float(1.1 * hm.output_margin) if (clips and hm.output_bits) else None
        for k in ('x_min', 'x_max', 'out_scale', 'out_bias'):
            self.register_buffer(k, getattr(hm, k).detach().clone())

    def forward(self, x, noise=False):           # noise: accepted for compatibility (the analog tiles add it)
        u = (2 * (x - self.x_min) / (self.x_max - self.x_min).clamp_min(1e-12) - 1).clamp(-1, 1)
        z = self.layers(u)
        if self.out_clip:
            z = z.clamp(-self.out_clip, self.out_clip)
        return self.out_scale * z + self.out_bias


def rpu_config(cfg):
    """AIHWKIT inference configuration: StandardHWATrainingPreset (PCM noise model, global drift compensation,
    noise management) with the tile size, DAC / ADC resolution and the training modifier of the config."""
    from aihwkit.simulator.presets import StandardHWATrainingPreset
    from aihwkit.simulator.parameters.enums import WeightModifierType
    rc = StandardHWATrainingPreset()
    t = cfg.get('tile') or {}
    rc.mapping.max_input_size = int(t.get('size', 256))
    rc.mapping.max_output_size = int(t.get('size', 256))
    rc.mapping.digital_bias = bool(t.get('digital_bias', True))
    rc.forward.inp_res = float(2 ** int(t.get('inp_bits', 8)) - 2)           # levels over the input range
    rc.forward.out_res = float(2 ** int(t.get('adc_bits', 8)) - 2)           # levels over the ADC range
    if not t.get('learn_input_range', False):           # keep the calibrated input ranges in fine-tuning (learning
        rc.pre_post.input_range.learn_input_range = False   # them moves the inputs away from the calibrated ADC bounds)
        rc.pre_post.input_range.init_from_data = 0
    for k, v in (t.get('forward') or {}).items():                              # any other IOParameters field
        setattr(rc.forward, k, v)
    m = (cfg.get('hwa') or {}).get('modifier') or {}
    if m.get('type', 'none') != 'none':
        rc.modifier.type = WeightModifierType[str(m['type']).upper()]
        rc.modifier.std_dev = float(m.get('std_dev', 0.05))
        rc.modifier.per_batch_sample = bool(m.get('per_batch_sample', False))
    return rc


@torch.no_grad()
def layer_ranges(fm, X, margin=1.0, quantile=1.0):
    """Per analog layer: (input range r, ADC bound) from the training data, as the HERMES-like model calibrates its
    converters (hermes.py: ADC full scale from the largest pre-activation in training). r = largest |input| of the
    layer (1 for the scaled network input, the clipped activation range for hidden layers). AIHWKIT's analog output
    is computed with inputs divided by r and weights divided by the largest |weight| of each output (column-wise
    weight scaling), so the ADC bound is the largest |normalised output| on the training data, times margin."""
    h = (2 * (X - fm.x_min) / (fm.x_max - fm.x_min).clamp_min(1e-12) - 1).clamp(-1, 1)
    out = []
    for mod in fm.layers:
        if isinstance(mod, nn.Linear):
            r = float(torch.quantile(h.abs().flatten(), quantile)) if quantile < 1 else float(h.abs().max())
            r = max(r, 1e-6)
            s = mod.weight.abs().amax(1).clamp_min(1e-12)
            yn = (h / r).clamp(-1, 1) @ (mod.weight / s[:, None]).t()
            b = float(torch.quantile(yn.abs().flatten(), quantile)) if quantile < 1 else float(yn.abs().max())
            out.append((r, max(margin * b, 1e-3)))
            h = mod(h)
        else:
            h = mod(h)
    return out


def to_analog(fm, cfg, X_train):
    """convert_to_analog with one configuration per linear layer: input range and ADC bound calibrated on the
    training data when tile.calibrate_ranges is true (otherwise the preset's fixed values: input range 3, ADC
    bound 10 in normalised units, the same for every layer)."""
    from aihwkit.nn.conversion import convert_to_analog
    t = cfg.get('tile') or {}
    if not t.get('calibrate_ranges', True):
        return convert_to_analog(copy.deepcopy(fm), rpu_config(cfg))
    ranges = layer_ranges(fm, torch.as_tensor(X_train, dtype=torch.float32), float(t.get('adc_margin', 1.05)),
                          float(t.get('range_quantile', 1.0)))
    names = [n for n, m in fm.named_modules() if isinstance(m, nn.Linear)]
    per = dict(zip(names, ranges))

    def specific(name, module, rc):
        rc = rpu_config(cfg)
        key = next((n for n in per if name.endswith(n)), None)
        if key is not None:
            r, bound = per[key]
            rc.pre_post.input_range.init_value = r
            rc.forward.out_bound = bound
        return rc
    return convert_to_analog(copy.deepcopy(fm), rpu_config(cfg), specific_rpu_config_fun=specific)


def find_runs(spec):
    out = []
    for p in (spec if isinstance(spec, (list, tuple)) else [spec]):
        out += sorted(glob.glob(os.path.join(p, '**', 'mlp_fixed.pt'), recursive=True)) if os.path.isdir(p) else [p]
    if not out:
        raise SystemExit(f"no mlp_fixed.pt found in {spec}")
    return out


def run_data(model_path):
    """X, y, train / test indices and task settings of a run (as in its training: common/baseline.py)."""
    d = os.path.dirname(os.path.abspath(model_path))
    rc = load_yaml(os.path.join(d, 'config.yaml'))
    dc = rc['task']
    rng = np.random.default_rng(int(dc.get('seed', 0)))
    X, y = make_dataset(dc, rng)
    tr, te = split_indices(y, dc.get('type', 'regression'), dc, rng)
    sp = os.path.join(d, 'split.npz')
    if os.path.isfile(sp):
        z = np.load(sp)
        tr, te = z['train_idx'], z['test_idx']
    return X, y, tr, te, dc


def loss_fn(task, n_out):
    if task == 'regression':
        return lambda out, y: ((out[:, 0] - y) ** 2).mean()
    if n_out == 1:
        bce = nn.BCEWithLogitsLoss()
        return lambda out, y: bce(out[:, 0], y.float())
    ce = nn.CrossEntropyLoss()
    return lambda out, y: ce(out, y)


def hwa_finetune(model, X, y, task, hc, dev):
    """Hardware-aware fine-tuning: the analog forward pass (noise, quantisation) in training, analog optimiser."""
    from aihwkit.optim import AnalogAdam, AnalogSGD
    epochs = int(hc.get('epochs', 0))
    if epochs <= 0:
        return []
    lr = float(hc.get('learning_rate', 1e-3))
    opt = (AnalogAdam if hc.get('optimizer', 'adam') == 'adam' else AnalogSGD)(model.parameters(), lr=lr)
    opt.regroup_param_groups(model)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 100) \
        if hc.get('lr_schedule', 'cosine') == 'cosine' else None
    # the loss is normalised by the output scale (regression), so the learning rate does not depend on the task range
    scale = float(model.out_scale.abs().mean()) if task == 'regression' else 1.0
    lf = loss_fn(task, model.out_scale.numel())
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.float32 if task == 'regression' else torch.long, device=dev)
    bs = int(hc.get('batch_size', 64))
    g = torch.Generator().manual_seed(int(hc.get('seed', 0)))
    log = []
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), generator=g).to(dev)
        tot = 0.0
        for s in range(0, len(Xt), bs):
            b = perm[s:s + bs]
            out = model(Xt[b])
            loss = lf(out / scale if task == 'regression' else out, yt[b] / scale if task == 'regression' else yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if sched:
            sched.step()
        log.append(tot / len(Xt))
    model.eval()
    return log


@torch.no_grad()
def evaluate_pcm(model, X, y, task, t_s, n_draws, dev, seed=0):
    """Mean and std of every metric over n_draws programmings, each drifted to t_s after programming."""
    torch.manual_seed(seed)
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    per = []
    for _ in range(n_draws):
        model.program_analog_weights()
        model.drift_analog_weights(float(t_s))
        per.append(task_metrics(model(Xt).cpu().numpy(), y, task))
    names = [k for k in metric_names(task) if k in per[0]]
    res = {k: float(np.nanmean([p[k] for p in per])) for k in names}
    res.update({k + '_std': float(np.nanstd([p[k] for p in per], ddof=1)) if n_draws > 1 else 0.0 for k in names})
    return res


def write_conditions(model_path, split, conds, info):
    rj_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), 'results.json')
    with open(rj_path, encoding='utf-8') as fh:
        rj = json.load(fh)
    for name, vals in conds.items():
        rj.setdefault('results', {}).setdefault(split, {})[name] = vals
        rj.setdefault('aihwkit_eval', {})[name] = info[name]
    with open(rj_path, 'w', encoding='utf-8') as fh:
        json.dump(_clean(rj), fh, indent=2)


def main(config_path=CONFIG_PATH):
    import aihwkit
    from mlp_fixed.train_mlp_fixed import load_mlp_fixed
    cfg = load_yaml(find_config(config_path, __file__))
    dev = torch.device('cuda' if cfg.get('device') == 'cuda' and torch.cuda.is_available() else 'cpu')
    hc, ec = cfg.get('hwa') or {}, cfg.get('evaluation') or {}
    split = ec.get('points', 'test')
    times = ec.get('times') or [dict(condition='pcm1h', t_s=3600)]
    conv_name = ec.get('convert_condition')
    for name in [t['condition'] for t in times] + ([conv_name] if conv_name else []):
        assert '_' not in name, f"condition '{name}': no underscores (collect_results splits its keys at them)"
    n_draws = int(ec.get('n_draws', 10))
    paths = find_runs(cfg['runs'])
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'aihwkit_eval'))
    save_config(cfg, out)
    print(f"aihwkit {aihwkit.__version__}, torch {torch.__version__}, {len(paths)} run(s), device {dev}")

    rows = []
    for path in paths:
        t0 = time.time()
        X, y, tr, te, dc = run_data(path)
        task = dc.get('type', 'regression')
        ids = {'test': te, 'train': tr}[split]
        hm = load_mlp_fixed(path, 'cpu')
        if hm.__class__.__name__ != 'HermesMLP':
            print(f"{path}: not a HERMES-like run (implementation: hermes); skipped")
            continue
        torch.manual_seed(int(hc.get('seed', 0)))
        fm = FloatMLP(hm, clips=bool(cfg.get('hermes_clips', True))).to(dev)
        float_m = task_metrics(fm(torch.tensor(X[ids], dtype=torch.float32, device=dev)).detach().cpu().numpy(),
                               y[ids], task)
        conds, info = {}, {}
        base = dict(tile=cfg.get('tile'), aihwkit=aihwkit.__version__, n_draws=n_draws, points=split,
                    script='mlp_fixed/aihwkit_eval.py', run=os.path.abspath(out))
        if conv_name:                          # converted, no fine-tuning
            am = to_analog(fm, cfg, X[tr]).to(dev)
            t_conv = float(ec.get('convert_t_s', times[0]['t_s']))
            conds[conv_name] = evaluate_pcm(am, X[ids], y[ids], task, t_conv, n_draws, dev, int(ec.get('seed', 0)))
            info[conv_name] = dict(base, finetune_epochs=0, t_s=t_conv)
        am = to_analog(fm, cfg, X[tr]).to(dev)
        log = hwa_finetune(am, X[tr], y[tr], task, hc, dev)
        for t in times:
            conds[t['condition']] = evaluate_pcm(am, X[ids], y[ids], task, t['t_s'], n_draws, dev,
                                                 int(ec.get('seed', 0)))
            info[t['condition']] = dict(base, finetune_epochs=int(hc.get('epochs', 0)), t_s=float(t['t_s']),
                                        hwa={k: v for k, v in hc.items()}, final_train_loss=log[-1] if log else None)
        if cfg.get('write_results', True):
            write_conditions(path, split, conds, info)
        if cfg.get('save_model', False):
            torch.save(dict(state_dict=am.state_dict(), config=cfg),
                       os.path.join(os.path.dirname(os.path.abspath(path)), 'mlp_aihwkit.pt'))
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), 'results.json'), encoding='utf-8') as fh:
            clean = json.load(fh).get('results', {}).get(split, {}).get('clean', {})
        key = 'rmse' if task == 'regression' else 'accuracy'
        rows.append(dict(path=path, layers=list(hm.layers_dims), task=dc.get('name'), key=key,
                         clean=clean.get(key), float=float_m.get(key), conds=conds))
        print(f"{os.path.relpath(os.path.dirname(path))}: {key} clean {clean.get(key, float('nan')):.4f}, float "
              f"{float_m[key]:.4f}, " + ", ".join(f"{c} {v[key]:.4f} ± {v[key + '_std']:.4f}" for c, v in conds.items())
              + f"  ({time.time() - t0:.0f} s)")

    if not rows:
        raise SystemExit("no HERMES-like runs evaluated")
    names = list(rows[0]['conds'])
    L = [f"# HERMES-like MLPs under the AIHWKIT PCM model ({split} split; rmse for regression, accuracy for "
         "classification)\n",
         f"{len(rows)} run(s); tiles {(cfg.get('tile') or {}).get('size', 256)} x {(cfg.get('tile') or {}).get('size', 256)}, "
         f"hardware-aware fine-tuning {int(hc.get('epochs', 0))} epochs; every PCM value: mean ± std over {n_draws} "
         "programmings (with drift to the given time and global drift compensation).\n",
         "Conditions: clean = the run's own evaluation (HERMES-like model, no noise); float = the same weights in "
         "float; " + ", ".join(f"{t['condition']}: fine-tuned, {t['t_s']:g} s after programming" for t in times)
         + (f"; {conv_name}: converted without fine-tuning" if conv_name else '') + ".\n",
         "| run | task | layers | clean | float | " + " | ".join(names) + " |",
         "|---|---|---|---|---|" + "---|" * len(names)]
    for r in rows:
        key = r['key']
        L.append(f"| {os.path.relpath(os.path.dirname(r['path']))} | {r['task']} | {r['layers']} | "
                 f"{r['clean'] if r['clean'] is None else round(r['clean'], 4)} | {r['float']:.4f} | "
                 + " | ".join(f"{r['conds'][c][key]:.4f} ± {r['conds'][c][key + '_std']:.4f}" for c in names) + " |")
    with open(os.path.join(out, 'aihwkit_eval.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(out, 'aihwkit_eval.csv'), 'w', encoding='utf-8') as fh:
        fh.write('path,task,metric,layers,clean,float,' + ','.join(f'{c},{c}_std' for c in names) + '\n')
        for r in rows:
            key = r['key']
            fh.write(f"{r['path']},{r['task']},{key},\"{r['layers']}\",{r['clean']},{r['float']}," +
                     ','.join(f"{r['conds'][c][key]:.6g},{r['conds'][c][key + '_std']:.6g}" for c in names) + '\n')
    print(f"Saved {out}/aihwkit_eval.md")
    return out


if __name__ == '__main__':
    main(CONFIG_PATH)
