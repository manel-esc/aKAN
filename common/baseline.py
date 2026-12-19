"""
Training loop shared by the software baselines (mlp/train_mlp.py, spline_kan/train_spline_kan.py).

A baseline is described by a spec dict:
    section   config section with the network settings ('mlp', 'spline_kan')
    label     name in reports and plots ('MLP', 'Spline KAN')
    file      prefix of the saved files and default results folder ('mlp' -> mlp.pt, mlp_report.md, ...)
    build     build(net_cfg, d_in, n_out, task) -> model, architecture (dict with 'layers'), description,
              kan_info (parameter matching, or None), extra (saved in the .pt)
The model must have buffers x_min / x_max (input scaling) and parameters out_scale / out_bias (output affine), and
forward(x, noise=False). Optional: regularization() (added to the loss), before_step(step, X_train) (e.g. grid
updates of a spline KAN), init_output(y_train, task) (instead of the default output affine), and in the spec
post(out_dir, model, X, y, tr, te, task, res, cfg) -> dict(lines=[report lines], json={results.json section}).

Everything that defines the task is identical to the RNPU-KAN (common/datasets.py, common/metrics.py, common/training.py):
same samples, split, seeds, input scaling, output affine initialisation, loss, class weights, metrics, results.json.
"""
import os
import time
from datetime import datetime

import numpy as np
import torch

from common.datasets import make_dataset, split_indices, dataset_info, n_outputs
from common.metrics import evaluate
from common.config import load_config, save_config
from common.reporting import make_out_dir, write_results_json, dataset_section, \
    results_section
from common.training import select_device, make_loss, make_optimizer, make_scheduler, schedule_text


def load_cfg(config_path, script_file=__file__):
    """Complete config (task and training files merged in): see common/config.py."""
    return load_config(config_path, script_file)


def akan_parameters(kan_path):
    """(used trainable parameters, model) of a trained RNPU-KAN, for parameter matching."""
    from akan.train_akan import load_kan, kan_parameter_count
    m = load_kan(kan_path)
    return kan_parameter_count(m), m


def run_baseline(config_path, spec, script_file=__file__):
    cfg, config_path = load_cfg(config_path, script_file)
    nc, dc, tc = cfg.get(spec['section']) or {}, cfg['task'], cfg['training']
    task = dc.get('type', 'regression')
    assert task in ('regression', 'classification')
    seed = int(tc.get('seed', 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(int(dc.get('seed', 0)))
    dev = select_device(tc.get('device', 'auto'))

    # data: identical to the RNPU-KAN (same functions, same random sequence)
    X, y = make_dataset(dc, rng)
    tr, te = split_indices(y, task, dc, rng)
    init_seed = int(nc['init_seed']) if nc.get('init_seed') is not None else seed
    dataset = dataset_info(dc, task, X, y, tr, te, init_seed, seed)
    n_out = n_outputs(y, task, dc)

    torch.manual_seed(init_seed)
    model, arch, describe, kan_info, extra = spec['build'](nc, X.shape[1], n_out, task)
    with torch.no_grad():
        model.x_min.copy_(torch.as_tensor(X[tr].min(0), dtype=torch.float32))
        model.x_max.copy_(torch.as_tensor(X[tr].max(0), dtype=torch.float32))
        if hasattr(model, 'init_output'):          # e.g. a fixed output affine (mlp_fixed)
            model.init_output(y[tr], task)
        elif task == 'regression':
            model.out_scale.fill_(float(np.std(y[tr])))
            model.out_bias.fill_(float(np.mean(y[tr])))
    model.to(dev)
    params = [q for q in model.parameters() if q.requires_grad]
    n_par = sum(q.numel() for q in params)

    Xt = torch.tensor(X, device=dev)
    yt = torch.tensor(y, device=dev, dtype=torch.float32 if task == 'regression' else torch.long)
    loss_fn, dataset['class_weights'] = make_loss(task, n_out, y[tr], tc.get('class_weight', 'none'), dev)
    opt = make_optimizer(params, tc)
    bs, epochs = int(tc.get('batch_size', 64)), int(tc.get('epochs', 200))
    sched = make_scheduler(opt, tc, epochs)

    out_dir = make_out_dir(cfg.get('output', {}).get('dir'), os.path.join('results', spec['file']))
    save_config(cfg, out_dir)      # config.yaml: the complete settings of this run (no pointers to other files)
    print(f"Config: {config_path}\nTask: {task} '{dc.get('name')}', {len(tr)} train / {len(te)} test samples\n"
          f"{describe}, {n_par} parameters"
          + (f" (matched to RNPU-KAN {kan_info['layers']}: {kan_info['parameters']} parameters)" if kan_info else "")
          + f", device {dev}\nOutput: {out_dir}")

    hist, best, best_state = [], np.inf, None
    g = torch.Generator(device='cpu').manual_seed(seed)
    key = 'rmse' if task == 'regression' else 'accuracy'
    has_reg, has_hook = hasattr(model, 'regularization'), hasattr(model, 'before_step')
    step, t0 = 0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        p = tr[torch.randperm(len(tr), generator=g).numpy()]
        tot = 0.0
        for s in range(0, len(p), bs):
            if has_hook:
                model.before_step(step, Xt[tr])
            step += 1
            b = torch.as_tensor(p[s:s + bs], dtype=torch.long, device=dev)
            loss = loss_fn(model(Xt[b]), yt[b])
            opt.zero_grad()
            (loss + model.regularization() if has_reg else loss).backward()
            opt.step()
            tot += loss.item() * len(b)
        m_tr = evaluate(model, Xt[tr], yt[tr], task)
        m_te = evaluate(model, Xt[te], yt[te], task) if len(te) else {}
        hist.append((ep, tot / len(tr), m_tr[key], m_te.get(key, np.nan), opt.param_groups[0]['lr']))
        if sched is not None:
            sched.step()
        score = m_tr[key] if task == 'regression' else -m_tr[key]
        if tc.get('keep_best', False) and score < best:
            best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % max(1, epochs // 20) == 0 or ep == epochs:
            print(f"epoch {ep:4d}  loss {tot / len(tr):.5g}  train {key} {m_tr[key]:.4f}  "
                  f"test {key} {m_te.get(key, np.nan):.4f}  ({time.time() - t0:.0f} s)")
    if best_state is not None:
        model.load_state_dict(best_state)

    full = task == 'classification'
    res = {s: dict(clean=evaluate(model, Xt[ids], yt[ids], task, full=full))
           for s, ids in (('train', tr), ('test', te)) if len(ids)}
    if getattr(model, 'has_noise', False):          # e.g. HERMES-like MLP: programming / read noise
        rep = int(tc.get('noise_eval_repeats', 20))
        for s, ids in (('train', tr), ('test', te)):
            if len(ids):
                res[s]['noisy'] = evaluate(model, Xt[ids], yt[ids], task, noise=True, repeats=rep, full=full)

    # optional: network-specific checks / exports (spec['post']) -> extra report lines and a results.json section
    post = spec['post'](out_dir, model, X, y, tr, te, task, res, cfg) if spec.get('post') else None
    torch.save(dict(state_dict=model.state_dict(), layers=arch['layers'], config=nc, task=dc, results=res,
                    dataset=dataset, **extra), os.path.join(out_dir, f"{spec['file']}.pt"))
    np.savez_compressed(os.path.join(out_dir, 'split.npz'), train_idx=tr, test_idx=te,
                        split_seed=dataset['split_seed'], stratified=dataset['stratified'])
    write_results_json(out_dir, spec['section'], task, arch, n_par, dataset, res, config=cfg, kan_match=kan_info,
                       **({spec.get('post_key', 'fixed_point'): post['json']} if post else {}))
    with open(os.path.join(out_dir, 'training_log.csv'), 'w', encoding='utf-8') as fh:
        fh.write(f'epoch,loss,train_{key},test_{key},lr\n' +
                 '\n'.join(','.join(f'{v:.6g}' for v in h) for h in hist) + '\n')
    write_report(out_dir, cfg, config_path, describe, n_par, kan_info, task, res, dataset, time.time() - t0, spec,
                 extra_lines=post['lines'] if post else None)
    make_plots(out_dir, model, X, y, tr, te, task, hist, dev, spec, input_names=dataset.get('inputs'))
    print(f"Saved to {out_dir}")
    return out_dir


def write_report(out_dir, cfg, config_path, describe, n_par, kan_info, task, res, ds, t_train, spec, extra_lines=None):
    tc = cfg['training']
    L = [f"# {spec['label']} baseline report\n",
         f"{datetime.now():%Y-%m-%d %H:%M}, from `{os.path.basename(config_path)}`"
         + ". Complete settings: config.yaml.\n",
         f"{describe}, **{n_par} trainable parameters**"
         + (f", width matched to the RNPU-KAN `{kan_info['path']}` ({kan_info['layers']}, {kan_info['n_rnpus']} "
            f"RNPUs, {kan_info['parameters']} trainable parameters)" if kan_info else "")
         + f". Training: {tc.get('optimizer', 'adam')} lr {tc.get('learning_rate', 1e-3)}, {tc.get('epochs', 200)} "
           f"epochs, batch {tc.get('batch_size', 64)}, learning rate {schedule_text(tc)}, keep_best {tc.get('keep_best', False)}, "
           f"{t_train / 60:.1f} min. Same data, split, input scaling and output layer as the RNPU-KAN.\n"]
    L += dataset_section(ds) + results_section(res, task) + (["", *extra_lines] if extra_lines else [])
    with open(os.path.join(out_dir, f"{spec['file']}_report.md"), 'w', encoding='utf-8') as fh:
        fh.write("\n".join(L) + "\n")


def make_plots(out_dir, model, X, y, tr, te, task, hist, dev, spec, input_names=None):
    try:
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        return
    from common.plotting import save_training_figure
    save_training_figure(os.path.join(out_dir, spec['file']), model, X, y, tr, te, task, hist, dev, spec['label'])

    if hasattr(model, 'edge_curves'):              # spline KAN: the learned edge functions
        from common.plotting import plot_edge_functions
        Xtr = torch.tensor(X[tr][:20000], device=dev)
        plot_edge_functions(os.path.join(out_dir, f"{spec['file']}_edges"), model.edge_curves(Xtr),
                            input_names=input_names, x_min=model.x_min.cpu().numpy(),
                            x_max=model.x_max.cpu().numpy(), label=spec['label'])
