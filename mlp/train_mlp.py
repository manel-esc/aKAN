"""
Baseline: a plain MLP trained on exactly the same tasks as the RNPU-KAN, for comparison.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

The MLP gets the same data, split, seeds, input scaling (min-max of the training split to [-1, 1], clamped), output
affine (y = out_scale * z + out_bias), loss, class weights and metrics as the aKAN (common/ and the shared training
loop in common/baseline.py). Point task_config / training_config to the same files as the aKAN run you compare with.
Activations: relu or tanh. No device noise, so no 'with noise' results.

Saved: mlp.pt, results.json, split.npz, training_log.csv, mlp_report.md, mlp_training.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import torch
import torch.nn as nn

from common.baseline import run_baseline, akan_parameters

CONFIG_PATH = 'configs/mlp_training_config.yaml'

ACTIVATIONS = {'relu': nn.ReLU, 'tanh': nn.Tanh}


class ScaledMLP(nn.Module):
    """u = min-max scaled input in [-1, 1] (clamped) -> MLP -> out_scale * z + out_bias."""

    def __init__(self, layers, activation='relu'):
        super().__init__()
        mods = []
        for k, (a, b) in enumerate(zip(layers[:-1], layers[1:])):
            mods.append(nn.Linear(a, b))
            if k < len(layers) - 2:
                mods.append(ACTIVATIONS[activation]())
        self.net = nn.Sequential(*mods)
        self.out_scale = nn.Parameter(torch.ones(layers[-1]))
        self.out_bias = nn.Parameter(torch.zeros(layers[-1]))
        self.register_buffer('x_min', -torch.ones(layers[0]))
        self.register_buffer('x_max', torch.ones(layers[0]))
        self.layers_dims = list(layers)

    def forward(self, x, noise=False):           # noise: accepted for compatibility with evaluate(); no effect
        u = (2 * (x - self.x_min) / (self.x_max - self.x_min).clamp_min(1e-12) - 1).clamp(-1, 1)
        return self.out_scale * self.net(u) + self.out_bias


def n_params(layers):
    return sum(a * b + b for a, b in zip(layers[:-1], layers[1:])) + 2 * layers[-1]


def build_mlp(c, d_in, n_out, task):
    hidden = list(c.get('hidden', [16]))
    kan_info = None
    if c.get('match_parameters_of'):           # same number of hidden layers, width for ~ the KAN's parameters
        target, km = akan_parameters(c['match_parameters_of'])
        w = min(range(1, 4097), key=lambda w: abs(n_params([d_in] + [w] * len(hidden) + [n_out]) - target))
        hidden = [w] * len(hidden)
        kan_info = dict(path=c['match_parameters_of'], parameters=int(target), layers=km.layers_dims,
                        n_rnpus=int(km.n_rnpus()))
    layers = [d_in] + hidden + [n_out]
    act = c.get('activation', 'relu')
    if act not in ACTIVATIONS:
        raise SystemExit(f"mlp.activation must be relu or tanh (got {act})")
    arch = dict(layers=layers, hidden=hidden, activation=act)
    return ScaledMLP(layers, act), arch, f"MLP {layers}, activation {act}", kan_info, dict(activation=act)


MLP_SPEC = dict(section='mlp', label='MLP', file='mlp', build=build_mlp)


def run(config_path=CONFIG_PATH):
    return run_baseline(config_path, MLP_SPEC, __file__)


def load_mlp(path, device='cpu'):
    ck = torch.load(path, map_location=device)
    m = ScaledMLP(ck['layers'], ck.get('activation', 'relu'))
    m.load_state_dict(ck['state_dict'])
    m.eval()
    return m


if __name__ == '__main__':
    run(CONFIG_PATH)
