"""
Configs built from parts: a network config points to a task file and a training file, so the same task or training
settings can be shared by every network.

    task_config: configs/tasks/sin1d.yaml           # the 'task' section (dataset, split, seeds)
    training_config: configs/training/default.yaml  # the 'training' section (optimizer, epochs, batch, seed, ...)
    task: {...}          # optional: single values that override the task file
    training: {...}      # optional: single values that override the training file
    <network>: {...}     # akan / mlp / spline_kan: the network settings

load_config() returns one complete config (task and training merged in, the *_config pointers removed). Every run
saves exactly that as config.yaml in its results folder, so a run can be repeated from its folder alone.
A part file may contain the section under its name (task: {...}) or directly the settings.
"""
import os
import copy

import yaml

from common.reporting import load_yaml, find_config

PARTS = ('task', 'training')


def _part(path, name, script_file):
    d = load_yaml(find_config(path, script_file)) or {}
    if isinstance(d.get(name), dict) and len(d) == 1:
        d = d[name]
    return copy.deepcopy(d)


def load_config(config_path, script_file):
    """Complete config of one run: (config dict, path of the file that was read)."""
    config_path = find_config(config_path, script_file)
    cfg = copy.deepcopy(load_yaml(config_path) or {})
    if isinstance(cfg.get('kan'), dict) and 'akan' not in cfg:      # older aKAN configs: section 'kan'
        cfg['akan'] = cfg.pop('kan')
    older = cfg.pop('kan_config', None)          # older baseline configs: task / training taken from an aKAN config
    older = load_config(older, script_file)[0] if older else {}
    for name in PARTS:
        src = cfg.pop(f'{name}_config', None)
        merged = _part(src, name, script_file) if src else copy.deepcopy(older.get(name, {}))
        merged.update(cfg.get(name) or {})
        cfg[name] = merged
    return cfg, config_path


def save_config(cfg, out_dir, name='config.yaml'):
    with open(os.path.join(out_dir, name), 'w', encoding='utf-8') as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
