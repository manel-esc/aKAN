"""
Train an RNPU-KAN (see akan/model.py) on a regression or classification task (tasks: common/datasets.py).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Saved in the output directory:
   kan.pt                    trainable parameters + settings (the surrogate is referenced by path, not copied)
   hardware_parameters.json  per RNPU: input electrode, input voltage mapping, control voltages, output scale;
                             plus the input normalisation and the final scale/bias
   training_log.csv          loss / metric per epoch
   kan_trained.pt / kan_sparse.pt   with sparsity: the network before the sparsity phase / before pruning
   rnpu_outputs_trained.npz / rnpu_outputs_sparse.npz   with sparsity: the same before the sparsity phase and before
                             pruning (akan/plot_kan_diagram.py draws any of them)
   node_gains.csv / .png     with sparsity: G_h of every node per epoch (measure swing: sqrt of the sum of the squared
                             std of its outgoing edge functions over the training points, no noise; gain: ||s||_2 of
                             its outgoing RNPUs); dotted lines: sparsity / fine-tuning start
   kan_report.md             results without and with the measured device noise
   kan_training.png          loss curve and task plot;  kan_edges.png  learned edge functions
   rnpu_outputs.npz          every single RNPU: transfer curve over u in [-1, 1] (input voltage, current,
                             contribution = scale * current) and its values at the dataset points
   results.json              all metrics, architecture, parameter count, dataset and protocol (common/reporting.py)
   split.npz                 the train/test indices

Sparsity (section sparsity of the config, off by default): start from a trained kan.pt (init_from) or train normally
first (training.epochs; 0 = from the random start), then a sparsity phase with a penalty on the output gains (lambda
ramped up over ramp_epochs), then pruning, then fine-tuning without the penalty.
  level node (default): the penalty groups the gains of every hidden node's OUTGOING edges (G_h); form ratio = per
    layer sum G / sqrt(sum G^2) - 1 (rescaling-proof concentration on few nodes), group_l1 = plain sum (comparison).
    Pruning as Liu et al. (KAN): a hidden node goes if its largest incoming or largest outgoing edge swing (std over
    the training data) is below prune_threshold x the largest in its layer, with all its edges (prune_inputs: also
    input features).
  level edge: groups per edge; ratio per node over its incoming edges; prunes single edges.
The pruned edges are kept as zeros (edge_mask in kan.pt); hardware_parameters.json lists only the remaining RNPUs, so
the hardware inference measures only those. Report section 'Sparsity' and results.json['sparsity'].
"""
import os
import sys
import json
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np
import torch
import torch.nn.functional as F

from common.datasets import make_dataset, split_indices, dataset_info, n_outputs
from common.metrics import evaluate
from common.config import load_config, save_config
from common.reporting import make_out_dir, write_results_json, dataset_section, results_section
from common.training import select_device, make_loss, make_optimizer, make_scheduler, schedule_text
from surrogate.surrogate_training import load_surrogate
from akan.model import RNPUKAN

CONFIG_PATH = 'configs/akan_training_config.yaml'
PHASES = ['train', 'sparsity', 'finetune']


def kan_parameter_count(model):
    """Trainable parameters that are actually used (an RNPU's control entry on its own input electrode is not; the
    parameters of pruned edges are not either)."""
    n = sum(p.numel() for p in model.trainable_parameters()) - model.n_rnpus()
    for L in model.layers:
        n_pruned = int((L.edge_mask == 0).sum())
        if n_pruned:
            per_edge = sum(p.numel() for p in L.parameters() if p.requires_grad and p.dim() >= 2
                           and tuple(p.shape[:2]) == (L.out_dim, L.in_dim)) / (L.out_dim * L.in_dim) - L.edge_size
            n -= int(round(n_pruned * per_edge))
    return int(n)


def run(config_path=CONFIG_PATH):
    cfg, config_path = load_config(config_path, __file__)      # task / training files merged in (common/config.py)
    kc, dc, tc = cfg.get('akan') or {}, cfg['task'], cfg['training']
    task = dc.get('type', 'regression')
    assert task in ('regression', 'classification')
    seed = int(tc.get('seed', 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(int(dc.get('seed', 0)))
    dev = select_device(tc.get('device', 'auto'))
    init_seed = int(kc['init_seed']) if kc.get('init_seed') is not None else seed

    # data (common/datasets.py: the same for every network)
    X, y = make_dataset(dc, rng)
    tr, te = split_indices(y, task, dc, rng)
    dataset = dataset_info(dc, task, X, y, tr, te, init_seed, seed)
    n_out = n_outputs(y, task, dc)      # two classes with binary_output single: one node, class 1 if output > 0
    layers = [X.shape[1]] + list(kc.get('hidden', [5])) + [n_out]

    sp = cfg.get('sparsity') or {}
    sp_on = bool(sp.get('enabled', False))
    init_from = sp.get('init_from') if sp_on else None
    if init_from:
        # continue from a trained kan.pt: its architecture and settings; its split if saved next to it
        from common.paths import find_file
        init_from = find_file(init_from)
        model = load_kan(init_from, 'cpu')
        ck = torch.load(init_from, map_location='cpu')
        if ck['layers'][0] != X.shape[1] or ck['layers'][-1] != n_out:
            raise SystemExit(f"init_from {init_from}: KAN {ck['layers']} does not fit this task "
                             f"({X.shape[1]} inputs, {n_out} outputs)")
        if (ck.get('task') or {}).get('name') != dc.get('name'):
            print(f"WARNING: init_from was trained on task '{(ck.get('task') or {}).get('name')}', "
                  f"this run is '{dc.get('name')}'")
        sp_split = os.path.join(os.path.dirname(init_from), 'split.npz')
        if os.path.isfile(sp_split):
            z = np.load(sp_split)
            if int(max(z['train_idx'].max(), z['test_idx'].max() if len(z['test_idx']) else 0)) < len(X):
                tr, te = z['train_idx'], z['test_idx']
                dataset = dataset_info(dc, task, X, y, tr, te, init_seed, seed)
                print(f"Split of init_from used ({len(tr)} train / {len(te)} test)")
        layers = list(ck['layers'])
        kc = dict(ck.get('akan') or {}, **{k: v for k, v in kc.items() if k in (
            'range_penalty', 'noise_factor', 'noise_floor_nA', 'scale_l2')})
        cfg['akan'] = kc
    else:
        surrogate = load_surrogate(cfg['surrogate'], device='cpu')
        model = RNPUKAN(surrogate, layers, edge_size=kc.get('edge_size', 1),
                        input_electrode=kc.get('input_electrode', 'random'),
                        input_electrode_choices=kc.get('input_electrode_choices', 'all'),
                        output_mode=kc.get('output_mode', 'absolute'),
                        voltage_ranges=kc.get('voltage_ranges'), seed=init_seed,
                        input_mapping=kc.get('input_mapping', 'endpoints'), input_groups=kc.get('input_groups'))
        model.set_input_normalization(X[tr].min(0), X[tr].max(0))
        if task == 'regression':
            model.set_output_affine([float(np.std(y[tr]))], [float(np.mean(y[tr]))])
    model.to(dev)

    Xt = torch.tensor(X, device=dev)
    yt = torch.tensor(y, device=dev, dtype=torch.float32 if task == 'regression' else torch.long)
    loss_fn, dataset['class_weights'] = make_loss(task, n_out, y[tr], tc.get('class_weight', 'none'), dev)
    bs, epochs = int(tc.get('batch_size', 64)), int(tc.get('epochs', 200))
    if init_from:
        epochs = 0                                         # already trained
    lam = float(kc.get('range_penalty', 0.1))
    # robustness to noise and surrogate error: training noise (measured model x noise_factor, plus noise_floor_nA) and
    # an L2 penalty on the current-to-output gains (scale_l2). A floor > 0 or a factor != 1 turns training noise on.
    model.noise_factor = float(kc.get('noise_factor', 1.0))
    model.noise_floor_nA = float(kc.get('noise_floor_nA', 0.0))
    train_noise = bool(tc.get('train_with_noise', False)) or model.noise_floor_nA > 0 or model.noise_factor != 1.0
    if train_noise:
        train_noise = 'train'
    scale_l2 = float(kc.get('scale_l2', 0.0))

    # a set folder gets the date and time appended, so every run has its own folder: <dir>_<date_time>
    out_dir = make_out_dir(cfg.get('output', {}).get('dir'), os.path.join('results', 'akan'))
    save_config(cfg, out_dir)      # config.yaml: the complete settings of this run (no pointers to other files)
    n_other = sum(int((L.input_col != model.n_el - 1).sum()) for L in model.layers)
    print(f"Config: {config_path}\nTask: {task} '{dc.get('name')}', {len(tr)} train / {len(te)} test samples\n"
          f"KAN {layers}, edge size {model.edge_size}, {model.n_rnpus()} RNPUs, {kan_parameter_count(model)} "
          f"parameters, output mode {model.output_mode}, input mapping {model.input_mapping}{groups_text(model)}, "
          f"device {dev}\nTraining noise: {train_noise_text(model, train_noise)}, gain penalty scale_l2 {scale_l2}\n"
          f"Output: {out_dir}")

    hist = []
    g = torch.Generator(device='cpu').manual_seed(seed)
    t0 = time.time()
    key = 'rmse' if task == 'regression' else 'accuracy'

    def train_phase(n_epochs, phase, sparsity_lam=None, keep_best=False):
        """One training phase (own optimizer and schedule). sparsity_lam(ep) -> weight of the edge-sparsity penalty."""
        if n_epochs <= 0:
            return
        tc_p = dict(tc, epochs=n_epochs)
        own = {'sparsity': sp.get('learning_rate'), 'finetune': sp.get('finetune_learning_rate')}.get(phase)
        if own is not None:
            tc_p['learning_rate'] = float(own)
        elif phase != 'train' and (opt_box or init_from):
            # continue at the learning rate the previous phase ended with (a restart at the full learning rate
            # throws the trained network off: the gains jump), constant
            lr_end = opt_box[0].param_groups[0]['lr'] if opt_box else (
                float(tc['lr_final']) if tc.get('lr_final') is not None else 0.1 * float(tc.get('learning_rate', 1e-3)))
            tc_p['learning_rate'] = lr_end
            tc_p['lr_schedule'] = 'none'
        # one optimizer for all phases (its moment estimates carry over: no jump at a phase start); every phase
        # sets its own learning rate and schedule
        if not opt_box:
            opt_box.append(make_optimizer(model.trainable_parameters(), tc_p))
        opt = opt_box[0]
        for grp in opt.param_groups:
            grp['lr'] = grp['initial_lr'] = float(tc_p.get('learning_rate', 1e-3))
        sched = make_scheduler(opt, tc_p, n_epochs)
        best, best_state = np.inf, None
        if keep_best and hist:                              # the starting state of this phase is a candidate too
            m0 = evaluate(model, Xt[tr], yt[tr], task)
            best = m0[key] if task == 'regression' else -m0[key]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ep0 = hist[-1][0] if hist else 0
        for e in range(1, n_epochs + 1):
            model.train()
            p = tr[torch.randperm(len(tr), generator=g).numpy()]
            tot, sp_val = 0.0, 0.0
            w_sp = sparsity_lam(e) if sparsity_lam else 0.0
            for s_ in range(0, len(p), bs):
                b = torch.as_tensor(p[s_:s_ + bs], dtype=torch.long, device=dev)
                out = model(Xt[b], noise=train_noise)
                loss = loss_fn(out, yt[b])
                loss_total = loss + lam * model.penalty
                if scale_l2 > 0:
                    loss_total = loss_total + scale_l2 * model.gain_penalty()
                if w_sp > 0:
                    pen_sp = model.sparsity_penalty(sp_form, sp_level, sp_inputs, sp_measure)
                    loss_total = loss_total + w_sp * pen_sp
                    sp_val = float(pen_sp.detach())
                opt.zero_grad()
                loss_total.backward()
                opt.step()
                model.apply_masks()                         # pruned edges stay exactly zero
                tot += loss.item() * len(b)
            if not sparsity_lam:
                with torch.no_grad():
                    sp_val = float(model.sparsity_penalty(sp_form, sp_level, sp_inputs, sp_measure)) if sp_on else 0.0
            m_tr = evaluate(model, Xt[tr], yt[tr], task)
            m_te = evaluate(model, Xt[te], yt[te], task) if len(te) else {}
            if sp_on:                                       # G_h of every node, every epoch: on the training
                with torch.no_grad():                       #   points without noise (as the pruning decides)
                    if sp_measure == 'swing':
                        model.eval()
                        model(Xt[tr])
                    node_log.append([ep0 + e, PHASES.index(phase)] + [
                        float(v) for G in model.node_gain_norms(sp_inputs, sp_measure) for v in G])
            hist.append((ep0 + e, tot / len(tr), m_tr[key], m_te.get(key, np.nan), float(model.penalty),
                         opt.param_groups[0]['lr'], PHASES.index(phase), sp_val, w_sp))
            if sched is not None:
                sched.step()
            score = m_tr[key] if task == 'regression' else -m_tr[key]
            if keep_best and score < best:
                best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
            if e == 1 or e % max(1, n_epochs // 20) == 0 or e == n_epochs:
                print(f"[{phase}] epoch {e:4d}  loss {tot / len(tr):.5g}  train {key} {m_tr[key]:.4f}  "
                      f"test {key} {m_te.get(key, np.nan):.4f}  range penalty {float(model.penalty):.3g}"
                      + (f"  sparsity {sp_val:.3g} (x {w_sp:.3g})" if sp_on else "") + f"  ({time.time() - t0:.0f} s)")
        if best_state is not None:
            model.load_state_dict(best_state)

    def save_stage_kan(name):
        """The network of this stage as a kan.pt (load_kan / the hardware inference can use it)."""
        torch.save(dict(state_dict=kan_state(model), layers=layers, akan=kc,
                        surrogate=model.device_surrogates[0] if init_from else os.path.abspath(cfg['surrogate']),
                        task=dc, results=None, dataset=dataset, sparsity=dict(stage=name, stages=list(stages))),
                   os.path.join(out_dir, name))

    def stage(name):
        rep_ = int(tc.get('noise_eval_repeats', 20))
        m_tr = evaluate(model, Xt[tr], yt[tr], task)
        m_te = evaluate(model, Xt[te], yt[te], task) if len(te) else {}
        # with device noise, as the final results (mean and std over noise_eval_repeats draws)
        n_tr = evaluate(model, Xt[tr], yt[tr], task, noise=True, repeats=rep_)
        n_te = evaluate(model, Xt[te], yt[te], task, noise=True, repeats=rep_) if len(te) else {}
        stages.append(dict(stage=name, train=float(m_tr[key]), test=float(m_te.get(key, np.nan)),
                           train_noisy=float(n_tr[key]), test_noisy=float(n_te.get(key, np.nan)),
                           test_noisy_std=float(n_te.get(key + '_std', np.nan)),
                           n_rnpus=model.n_rnpus_active(), effective_layers=model.pruning_summary()['effective_layers']))

    sp_form = str(sp.get('form', 'ratio'))
    sp_level = str(sp.get('level', 'node'))
    sp_inputs = bool(sp.get('prune_inputs', False))
    sp_measure = str(sp.get('measure', 'swing'))
    if sp_measure not in ('gain', 'swing'):
        raise SystemExit("sparsity.measure must be 'swing' or 'gain'")
    if sp_on and sp_measure == 'swing':
        model.track_edges(True)
    if sp_level not in ('node', 'edge'):
        raise SystemExit("sparsity.level must be 'node' or 'edge'")
    opt_box, node_log = [], []
    stages, prune_info = [], None
    train_phase(epochs, 'train', keep_best=bool(tc.get('keep_best', False)))
    if sp_on:
        stage('trained' if epochs > 0 or init_from else 'initial')
        save_rnpu_outputs(out_dir, model, X, y, te, dev, name='rnpu_outputs_trained.npz')   # for the KAN diagrams
        save_stage_kan('kan_trained.pt')                   # e.g. to measure the dense network on hardware
        lam0, ramp = float(sp.get('lambda', 1e-4)), max(1, int(sp.get('ramp_epochs', 200)))
        train_phase(int(sp.get('epochs', 1000)), 'sparsity', sparsity_lam=lambda e: lam0 * min(1.0, e / ramp))
        stage('sparse')
        save_rnpu_outputs(out_dir, model, X, y, te, dev, name='rnpu_outputs_sparse.npz')    # before pruning
        save_stage_kan('kan_sparse.pt')
        thr = float(sp.get('prune_threshold', 0.02))
        prune_info = model.prune_nodes(Xt[tr], thr, sp_inputs) if sp_level == 'node' else \
            model.prune_edges(Xt[tr], thr)
        stage('pruned')
        if sp_level == 'node':
            print("Pruned nodes: " + "; ".join(f"layer {n['layer']}: {n['removed'] or 'none'}"
                                               for n in prune_info['nodes']))
        print(f"Pruned: {sum(L['edges_total'] - L['edges_kept'] for L in prune_info['layers'])} of "
              f"{sum(L['edges_total'] for L in prune_info['layers'])} edges removed, effective KAN "
              f"{prune_info['effective_layers']}, {prune_info['n_rnpus_active']} of {prune_info['n_rnpus_total']} RNPUs")
        train_phase(int(sp.get('finetune_epochs', 1000)), 'finetune', keep_best=bool(tc.get('keep_best', False)))
        stage('finetuned')
        model.track_edges(False)
        prune_info = dict(prune_info, stages=stages, form=sp_form, prune_inputs=sp_inputs, measure=sp_measure, **{
            k: sp.get(k) for k in ('lambda', 'ramp_epochs', 'epochs', 'finetune_epochs', 'init_from')})
        prune_info['init_from'] = init_from
        for st_ in stages:
            print(f"  {st_['stage']:>9}: train {key} {st_['train']:.4g}, test {key} {st_['test']:.4g} "
                  f"(with noise {st_['test_noisy']:.4g} ± {st_['test_noisy_std']:.2g}), "
                  f"{st_['n_rnpus']} RNPUs, effective {st_['effective_layers']}")

    # results without and with device noise
    rep = int(tc.get('noise_eval_repeats', 20))
    full = task == 'classification'
    res = {s: dict(clean=evaluate(model, Xt[ids], yt[ids], task, full=full),
                   noisy=evaluate(model, Xt[ids], yt[ids], task, noise=True, repeats=rep, full=full))
           for s, ids in (('train', tr), ('test', te)) if len(ids)}

    # save
    state = kan_state(model)
    surr_path = model.device_surrogates[0] if init_from else os.path.abspath(cfg['surrogate'])
    torch.save(dict(state_dict=state, layers=layers, akan=kc, surrogate=surr_path,
                    task=dc, results=res, dataset=dataset, sparsity=prune_info), os.path.join(out_dir, 'kan.pt'))
    np.savez_compressed(os.path.join(out_dir, 'split.npz'), train_idx=tr, test_idx=te,
                        split_seed=dataset['split_seed'], stratified=dataset['stratified'])
    architecture = dict(layers=layers, hidden=layers[1:-1], edge_size=model.edge_size, n_rnpus=model.n_rnpus_active(),
                        n_rnpus_total=model.n_rnpus(),
                        effective_layers=prune_info['effective_layers'] if prune_info else None,
                        input_mapping=model.input_mapping, input_groups=(model.layers[0].n_groups if model.input_mapping.startswith('edge') else None),
                        output_mode=model.output_mode,
                        input_electrode=kc.get('input_electrode', 'random'), electrodes=model.electrodes)
    write_results_json(out_dir, 'akan', task, architecture, kan_parameter_count(model), dataset, res, config=cfg,
                       surrogate=surr_path, sparsity=prune_info)
    hw = model.hardware_parameters()
    hw['surrogate'] = surr_path
    if prune_info:
        hw['pruning'] = dict(effective_layers=prune_info['effective_layers'],
                             n_rnpus_active=prune_info['n_rnpus_active'], n_rnpus_total=prune_info['n_rnpus_total'],
                             note='RNPUs of pruned edges are not listed (output scale 0)')
    hw['task'] = dict(type=task, name=dc.get('name'))
    if task == 'classification':
        hw['decision'] = ('class = 1 if out_scale * z + out_bias > 0 else 0' if n_out == 1
                          else 'class = argmax(out_scale * z + out_bias)')
    with open(os.path.join(out_dir, 'hardware_parameters.json'), 'w', encoding='utf-8') as fh:
        json.dump(hw, fh, indent=1)
    with open(os.path.join(out_dir, 'training_log.csv'), 'w', encoding='utf-8') as fh:
        fh.write(f'epoch,loss,train_{key},test_{key},range_penalty,lr,phase,sparsity_penalty,sparsity_lambda\n' +
                 '\n'.join(','.join(f'{v:.6g}' for v in h) for h in hist) + '\n')
    if node_log:
        write_node_gains(out_dir, node_log, layers, sp_inputs, prune_info, sp_measure)
    save_rnpu_outputs(out_dir, model, X, y, te, dev)
    write_report(out_dir, cfg, config_path, model, layers, task, res, n_other, len(tr), len(te), dataset, prune_info)
    make_plots(out_dir, model, X, y, tr, te, task, hist, dev)
    print(f"Saved to {out_dir}")
    return out_dir


def groups_text(model):
    L = model.layers[0]
    if model.input_mapping.startswith('edge') and L.n_groups > 1:
        return f' ({L.n_groups} groups of {L.group_size} RNPUs per edge, each with its own mapping)'
    return ''


def train_noise_text(model, train_noise):
    if not train_noise:
        return 'none'
    t = 'measured noise model' + (f' x {model.noise_factor:g}' if model.noise_factor != 1.0 else '')
    return t + (f' + floor {model.noise_floor_nA:g} nA' if model.noise_floor_nA > 0 else '')


def gain_table(model):
    """Per RNPU: current swing over u in [-1, 1] and the gain to the output |s·a| (last layer) or |s| (hidden)."""
    rows = []
    u = torch.linspace(-1, 1, 101, device=model.v_lo.device)
    with torch.no_grad():
        for l, L in enumerate(model.layers):
            U = u[:, None].expand(-1, L.in_dim)
            I = L.rnpu_currents(U)                                    # (101, out, in, E)
            s = L.scale * (model.out_scale[:, None, None] if l == len(model.layers) - 1 else 1.0)
            for j in range(L.out_dim):
                for i in range(L.in_dim):
                    for e in range(L.edge_size):
                        c = I[:, j, i, e]
                        g = abs(float(s[j, i, e]))
                        rows.append((l, i, j, e, float(c.min()), float(c.max()), g, g * float(c.max() - c.min())))
    return rows


def kan_state(model):
    """state_dict without the (frozen, separately stored) surrogate weights."""
    return {k: v for k, v in model.state_dict().items()
            if not k.startswith('surrogate.') and not k.startswith('extra_surrogates.')}


def load_kan(path, device='cpu'):
    """Rebuild a trained RNPU-KAN from kan.pt (loads its surrogates from the stored paths; RNPUs moved to other
    devices by akan/replace_rnpu.py keep their device)."""
    ck = torch.load(path, map_location=device)
    kc = ck.get('akan') or ck.get('kan') or {}
    here = os.path.dirname(os.path.abspath(path))       # stored paths may come from another computer
    model = RNPUKAN(load_surrogate(ck['surrogate'], device, hints=[here]), ck['layers'], edge_size=kc.get('edge_size', 1),
                    input_electrode=kc.get('input_electrode', 'random'),
                    input_electrode_choices=kc.get('input_electrode_choices', 'all'),
                    output_mode=kc.get('output_mode', 'absolute'), voltage_ranges=kc.get('voltage_ranges'),
                    input_mapping=kc.get('input_mapping', 'endpoints'), input_groups=kc.get('input_groups'))
    model.device_labels[0] = ck.get('base_device', 'device1')
    model.device_surrogates[0] = ck['surrogate']
    for dv in ck.get('devices', []):                      # further devices (RNPU replacements)
        model.add_device(load_surrogate(dv['surrogate'], device, hints=[here]), dv['label'], dv['surrogate'])
    model.load_state_dict(ck['state_dict'], strict=False)
    model.eval()
    return model


def write_report(out_dir, cfg, config_path, model, layers, task, res, n_other, n_tr, n_te, dataset=None,
                 prune_info=None):
    tc, kc = cfg['training'], cfg.get('akan') or {}
    L = ["# RNPU-KAN training report\n",
         f"{datetime.now():%Y-%m-%d %H:%M}, from `{os.path.basename(config_path)}`. Task: {task} "
         f"'{cfg['task'].get('name')}', {n_tr} train / {n_te} test samples. Surrogate: `{cfg['surrogate']}`.\n",
         f"KAN {layers}, edge size {model.edge_size} → **{model.n_rnpus()} RNPUs** (each needs its own control "
         f"voltages), {kan_parameter_count(model)} trainable parameters. Output mode {model.output_mode}, input "
         f"mapping {model.input_mapping}{groups_text(model)}. Training: {tc.get('optimizer', 'adam')} lr "
         f"{tc.get('learning_rate', 1e-3)} ({schedule_text(tc)}), {tc.get('epochs', 200)} epochs, batch {tc.get('batch_size', 64)}, "
         f"range penalty {kc.get('range_penalty', 0.1)}, trained with noise: {tc.get('train_with_noise', False)}"
         f" (training noise: {train_noise_text(model, tc.get('train_with_noise') or model.noise_floor_nA > 0 or model.noise_factor != 1.0)}), "
         f"gain penalty scale_l2 {kc.get('scale_l2', 0.0)}.\n"]
    if prune_info:
        key = 'RMSE' if task == 'regression' else 'accuracy'
        node = prune_info.get('level') == 'node'
        L += ["## Sparsity\n",
              (f"Started from `{prune_info['init_from']}`. " if prune_info.get('init_from') else
               f"Trained normally for {tc.get('epochs', 200)} epochs first. ")
              + f"Sparsity phase: {prune_info['epochs']} epochs, penalty {prune_info['form']} on "
              + (("the swing of the outgoing edge functions of every hidden node (sqrt of the sum of their squared "
                  "std over the batch)" if node else "the swing (std over the batch) of every edge function")
                 if prune_info.get('measure') == 'swing' else
                 ("the output gains grouped per hidden node (||s||_2 over all RNPUs of its outgoing edges)" if node
                  else "the output gains grouped per edge (||s_ji||_2 over its RNPUs)"))
              + f", lambda {prune_info['lambda']} reached after {prune_info['ramp_epochs']} epochs. Then "
              + (f"every hidden node whose largest incoming or largest outgoing edge swing (std of the edge function "
                 f"over the training data) was below {prune_info['threshold']} x the largest in its layer was removed "
                 f"with all its edges" + (" (input features too, by their outgoing edges)"
                                          if prune_info.get('prune_inputs') else "") if node else
                 f"every edge whose swing over the training data (std of its edge function) was below "
                 f"{prune_info['threshold']} x the largest edge into the same node was pruned")
              + f", and hidden nodes left without incoming or outgoing edges; then {prune_info['finetune_epochs']} "
              f"epochs of fine-tuning without the penalty.\n",
              f"| stage | train {key} | test {key} | test {key} with noise | RNPUs | effective KAN |",
              "|---|---|---|---|---|---|"]
        L += [f"| {s['stage']} | {s['train']:.4g} | {s['test']:.4g} | "
              + (f"{s['test_noisy']:.4g} ± {s['test_noisy_std']:.2g}" if 'test_noisy' in s else '-')
              + f" | {s['n_rnpus']} | {s['effective_layers']} |" for s in prune_info['stages']]
        if node:
            L += ["", "Nodes removed (index per layer; relative incoming / outgoing scores): " + "; ".join(
                f"layer {n['layer']}: {n['removed'] or 'none'} (in {n.get('in_score', '-')}, out {n['out_score']})"
                for n in prune_info['nodes'])]
        L += ["", "Edges kept (input → output) per layer: " + "; ".join(
            f"layer {l['layer']}: {l['edges_kept']}/{l['edges_total']} " + str([f"{i}→{j}" for i, j in l['kept']])
            for l in prune_info['layers']), ""]
    g = gain_table(model)
    L += ["## Current swing and gain per RNPU\n",
          "Swing: the RNPU's current over the whole input range u ∈ [-1, 1]. Gain: |s·a| for the last layer (output "
          "units per nA, as in hardware_noise_check.py), |s| for hidden layers. Gain × swing = how much of the output "
          "the RNPU makes; a large gain on a small swing amplifies noise and surrogate error.\n",
          "| layer | in→out # | I range [nA] | swing [nA] | gain | gain × swing |", "|---|---|---|---|---|---|"]
    L += [f"| {l} | {i}→{j} #{e} | {a:.3g} … {b:.3g} | {b - a:.3g} | {gg:.3g} | {gs:.3g} |"
          for l, i, j, e, a, b, gg, gs in g[:60]]
    if len(g) > 60:
        L.append(f"\n({len(g) - 60} more RNPUs not listed)")
    L.append("")
    if n_other and model.surrogate_input_electrode is not None:
        L.append(f"**Note:** {n_other} of {model.n_rnpus()} RNPUs use an input electrode other than electrode "
                 f"{model.surrogate_input_electrode}, the one switched during the surrogate data collection. The "
                 f"5–15 ms timing was validated for that electrode only.\n")
    if dataset:
        L += dataset_section(dataset)
    L += results_section(res, task, noise_note=(
        "'with noise' adds the measured device noise to every RNPU output (mean ± std over "
        f"{tc.get('noise_eval_repeats', 20)} repeats): an estimate of what the hardware would give."))
    hw = model.hardware_parameters()
    v_in = np.array([[r['input_voltage_at_u_minus1'], r['input_voltage_at_u_plus1']] for r in hw['rnpus']])
    L += ["\n## Hardware view\n",
          f"- input voltage spans used: median {np.median(np.abs(v_in[:, 1] - v_in[:, 0])):.3f} V "
          f"(electrode ranges {[[round(a, 3), round(b, 3)] for a, b in hw['voltage_ranges']]})",
          f"- output scales: |s| median {np.median([abs(r['output_scale']) for r in hw['rnpus']]):.4g} per nA",
          f"- final affine: scale {np.round(hw['output_affine']['scale'], 4).tolist()}, "
          f"bias {np.round(hw['output_affine']['bias'], 4).tolist()}",
          "- per-RNPU settings are in hardware_parameters.json\n"]
    with open(os.path.join(out_dir, 'kan_report.md'), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")


def save_rnpu_outputs(out_dir, model, X, y, te, dev, n_grid=201, name='rnpu_outputs.npz'):
    """rnpu_outputs.npz: what every single RNPU does in the trained KAN (simulation).

    Rows of all rnpu_* / grid_* / point_* arrays = RNPUs, in the order of hardware_parameters.json['rnpus']
    (layer, output, input, rnpu index). 'current' = the current the KAN uses (output_mode absolute: I(V);
    relative_0V: I(V) - I(input at 0 V)); contribution = output_scale * current, i.e. what the RNPU adds to its edge.
      grid_*   each RNPU on its own, input u from -1 to 1 (u_grid), controls fixed: its transfer curve
      point_*  each RNPU at the operating points of the dataset (X, y; point_is_test marks the test split)
    """
    model.eval()
    hw = model.hardware_parameters(include_pruned=True)
    R = len(hw['rnpus'])
    el = list(model.electrodes)

    def flat(t):                                    # (B, out, in, E) -> (R_layer, B), order out, in, E
        return t.permute(1, 2, 3, 0).reshape(-1, t.shape[0]).cpu().numpy()

    g = dict(v_in=[], current=[], current_abs=[], current_0V=[], contribution=[])
    with torch.no_grad():
        ug = torch.linspace(-1, 1, n_grid, device=dev)
        for L in model.layers:
            U = ug[:, None].repeat(1, L.in_dim)
            V = L.voltages(U)
            I = L.rnpu_currents(U)
            g['v_in'].append(flat((V * F.one_hot(L.input_col, model.n_el).to(V.dtype)).sum(-1)))
            g['current'].append(flat(I))
            g['current_abs'].append(flat(model.device_currents(V, L.device_id)))
            g['current_0V'].append(flat(model.device_currents(L.voltages(U[:1], input_value=0.0), L.device_id))[:, 0])
            g['contribution'].append(flat(L.scale * I))
        pts = dict(u_in=[], current=[], contribution=[])
        Xt = torch.tensor(X, dtype=torch.float32, device=dev)
        out = []
        for s in range(0, len(X), 4096):
            u = 2 * (Xt[s:s + 4096] - model.x_min) / (model.x_max - model.x_min).clamp_min(1e-12) - 1
            per = dict(u_in=[], current=[], contribution=[])
            for L in model.layers:
                uc = u.clamp(-1, 1)
                I = L.rnpu_currents(uc)
                per['u_in'].append(flat(uc[:, None, :, None].expand_as(I)))
                per['current'].append(flat(I))
                per['contribution'].append(flat(L.scale * I))
                u = (L.scale * I).sum(dim=(2, 3))
            for k in pts:
                pts[k].append(np.concatenate(per[k], 0))
            out.append((model.out_scale * u + model.out_bias).cpu().numpy())
    ctrl = np.full((R, len(el)), np.nan)
    for n, r in enumerate(hw['rnpus']):
        for e, v in r['control_voltages'].items():
            ctrl[n, el.index(int(e))] = v
    is_test = np.zeros(len(X), bool)
    is_test[te] = True
    rr = hw['rnpus']
    np.savez_compressed(
        os.path.join(out_dir, name),
        output_mode=hw['output_mode'], electrodes=np.array(el),
        rnpu_layer=np.array([r['layer'] for r in rr]), rnpu_output=np.array([r['output'] for r in rr]),
        rnpu_input=np.array([r['input'] for r in rr]), rnpu_index=np.array([r['rnpu'] for r in rr]),
        rnpu_input_electrode=np.array([r['input_electrode'] for r in rr]),
        rnpu_scale=np.array([r['output_scale'] for r in rr]),
        rnpu_v_at_u_minus1=np.array([r['input_voltage_at_u_minus1'] for r in rr]),
        rnpu_v_at_u_plus1=np.array([r['input_voltage_at_u_plus1'] for r in rr]),
        rnpu_controls=ctrl,                                   # (R, electrodes), NaN = input electrode
        u_grid=ug.cpu().numpy(), **{'grid_' + k: np.concatenate(v, 0) for k, v in g.items()},
        X=X, y=y, point_is_test=is_test, kan_output=np.concatenate(out, 0),
        **{'point_' + k: np.concatenate(v, 1) for k, v in pts.items()})


def write_node_gains(out_dir, node_log, layers, inputs, prune_info, measure='gain'):
    """node_gains.csv / .png: G_h (||s||_2 over all RNPUs of the outgoing edges of node h) per epoch, per layer."""
    ks = list(range(0 if inputs else 1, len(layers) - 1))            # node layers: 0 = inputs, 1.. = hidden
    cols = [f'G_layer{k}_node{h}' for k in ks for h in range(layers[k])]
    A = np.array(node_log, float)
    with open(os.path.join(out_dir, 'node_gains.csv'), 'w', encoding='utf-8') as fh:
        fh.write('epoch,phase,' + ','.join(cols) + '\n')
        fh.write('\n'.join(','.join(f'{v:.6g}' for v in r) for r in A) + '\n')
    # the figure: akan/plot_node_gains.py (also to redraw it later, per layer, as pdf / svg)
    from akan.plot_node_gains import plot_file
    plot_file(os.path.join(out_dir, 'node_gains.csv'), out_dir,
              dict(separate=False, basename='node_gains', formats=['png', 'pdf'], titles=True,
                   ylabel='$G_h$ (outgoing ' + ('swing' if measure == 'swing' else 'gains') + ')',
                   style=dict(width_in=3.2, height_in=2.6, font_size=8)))


def make_plots(out_dir, model, X, y, tr, te, task, hist, dev):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from common.plotting import save_training_figure
    save_training_figure(os.path.join(out_dir, 'kan'), model, X, y, tr, te, task, hist, dev, 'KAN',
                         noise_label='KAN with device noise', class_histogram=False)

    # learned edge functions (first 36 edges)
    edges = [(l, j, i) for l, L in enumerate(model.layers) for j in range(L.out_dim) for i in range(L.in_dim)][:36]
    nc = min(6, len(edges))
    nr = int(np.ceil(len(edges) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.0 * nr), squeeze=False)
    u = np.linspace(-1, 1, 200)
    for a, (l, j, i) in zip(axs.flat, edges):
        a.plot(u, model.edge_function(l, j, i, u).cpu().numpy(), lw=1)
        a.set_title(f'layer {l}: {i}→{j}', fontsize=8)
        a.tick_params(labelsize=6)
    for a in list(axs.flat)[len(edges):]:
        a.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'kan_edges.png'), dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    run(CONFIG_PATH)
