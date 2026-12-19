"""
Baseline: the original (spline) KAN of Liu et al. (2024), trained on exactly the same tasks as the RNPU-KAN.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.
Needs pykan (pip install pykan); only its KANLayer is used, not MultKAN (no multiplication nodes, no symbolic
branch, no per-node affine): the network is a plain stack of KAN layers,

    x_{l+1, j} = sum_i phi_{l, j, i}(x_{l, i}),   phi(x) = w_b * silu(x) + w_s * spline(x)

  spline = B-spline of order k on G grid intervals with learnable coefficients; w_b, w_s learnable per edge.
  Optional, as in the original training: grid updates from the training data during the first steps
  (grid_update) and the sparsity regularisation (lamb: L1 of the mean |phi| per edge + entropy).

Everything else is identical to the MLP and the RNPU-KAN (same data, split, seeds, input scaling to [-1, 1] with the
training min/max, output y = out_scale * z + out_bias, loss, class weights, metrics, results.json/split.npz): the
shared training loop of common/baseline.py is used.

Saved: spline_kan.pt, results.json, split.npz, training_log.csv, spline_kan_report.md, spline_kan_training.png,
       spline_kan_edges_layer<l>.png (the learned edge functions per layer; layer 0 in the original input units)
       and spline_kan_edges.npz (the curves, for your own figures)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import torch
import torch.nn as nn

from common.baseline import run_baseline, akan_parameters

CONFIG_PATH = 'configs/spline_kan_training_config.yaml'


class SplineKAN(nn.Module):
    """u = min-max scaled input in [-1, 1] (clamped) -> stacked pykan KANLayers -> out_scale * z + out_bias."""

    def __init__(self, layers, grid=5, k=3, noise_scale=0.3, base_fun='silu', grid_eps=0.02,
                 lamb=0.0, lamb_l1=1.0, lamb_entropy=2.0,
                 grid_update=True, grid_update_num=10, stop_grid_update_step=50, grid_update_samples=10000):
        super().__init__()
        from kan.KANLayer import KANLayer
        base = {'silu': nn.SiLU(), 'identity': nn.Identity(), 'zero': None}[base_fun]
        self.kl = nn.ModuleList()
        for a, b in zip(layers[:-1], layers[1:]):
            lay = KANLayer(in_dim=a, out_dim=b, num=grid, k=k, noise_scale=noise_scale,
                           base_fun=base if base is not None else (lambda x: x * 0.0), grid_eps=grid_eps,
                           grid_range=[-1, 1])
            if base_fun == 'zero':                       # spline only
                lay.scale_base.data.zero_()
                lay.scale_base.requires_grad_(False)
            self.kl.append(lay)
        self.out_scale = nn.Parameter(torch.ones(layers[-1]))
        self.out_bias = nn.Parameter(torch.zeros(layers[-1]))
        self.register_buffer('x_min', -torch.ones(layers[0]))
        self.register_buffer('x_max', torch.ones(layers[0]))
        self.layers_dims = list(layers)
        self.lamb, self.lamb_l1, self.lamb_entropy = float(lamb), float(lamb_l1), float(lamb_entropy)
        self.grid_update = bool(grid_update)
        self.grid_every = max(1, int(stop_grid_update_step / max(grid_update_num, 1)))
        self.stop_grid = int(stop_grid_update_step)
        self.grid_samples = int(grid_update_samples)
        self._acts = []

    def scale(self, x):
        return (2 * (x - self.x_min) / (self.x_max - self.x_min).clamp_min(1e-12) - 1).clamp(-1, 1)

    def forward(self, x, noise=False):           # noise: accepted for compatibility with evaluate(); no effect
        u = self.scale(x)
        self._acts = []
        for lay in self.kl:
            u, _, postacts, _ = lay(u)
            if self.training and self.lamb > 0:
                self._acts.append(postacts)
        return self.out_scale * u + self.out_bias

    def regularization(self):
        """Sparsity regularisation of the original KAN: per layer L1 of the mean |phi| of every edge + entropy."""
        if self.lamb <= 0 or not self._acts:
            return 0.0
        reg = 0.0
        for a in self._acts:
            s = a.abs().mean(0)                                          # (out, in)
            l1 = s.sum()
            p = s / (l1 + 1e-4)
            reg = reg + self.lamb_l1 * l1 + self.lamb_entropy * (-(p * torch.log2(p + 1e-4)).sum())
        return self.lamb * reg

    @torch.no_grad()
    def update_grid(self, X):
        """Adapt every layer's grid to the distribution of its inputs (as pykan's update_grid)."""
        if len(X) > self.grid_samples:
            g = torch.Generator(device='cpu').manual_seed(0)
            X = X[torch.randperm(len(X), generator=g)[:self.grid_samples].to(X.device)]
        u = self.scale(X)
        for lay in self.kl:
            lay.update_grid_from_samples(u)
            u = lay(u)[0]

    @torch.no_grad()
    def edge_curves(self, X_train, n=200):
        """Every learned edge function phi_{l,j,i} on the range of its input over the training data.

        Returns a list of layers; per layer a dict with
          x           (n, in)        input values of every edge's curve (layer 0: the scaled input u in [-1, 1])
          phi         (n, out, in)   phi_{l,j,i}(x[:, i])
          importance  (out, in)      mean |phi| over the training data (pykan's edge attribution)
          x_data      (N, in)        the layer inputs of the training data (for the data range)
        """
        was = self.training
        self.eval()
        u = self.scale(X_train)
        out = []
        for lay in self.kl:
            lo, hi = u.min(0).values, u.max(0).values
            if len(out) == 0:
                lo, hi = torch.full_like(lo, -1.0), torch.full_like(hi, 1.0)
            t = torch.linspace(0, 1, n, device=u.device)[:, None]
            xg = lo + (hi - lo) * t                                           # (n, in)
            phi = lay(xg)[2]                                                  # postacts (n, out, in)
            y, _, post, _ = lay(u)
            out.append(dict(x=xg.cpu().numpy(), phi=phi.cpu().numpy(),
                            importance=post.abs().mean(0).cpu().numpy(), x_data=u.cpu().numpy()))
            u = y
        self.train(was)
        return out

    def before_step(self, step, X_train):
        if self.grid_update and step < self.stop_grid and step % self.grid_every == 0:
            self.update_grid(X_train)


def n_params(layers, grid, k):
    return sum(a * b * (grid + k + 2) for a, b in zip(layers[:-1], layers[1:])) + 2 * layers[-1]


def build_spline_kan(c, d_in, n_out, task):
    grid, k = int(c.get('grid', 5)), int(c.get('k', 3))
    hidden = list(c.get('hidden', [5]))
    kan_info = None
    if c.get('match_parameters_of'):
        target, km = akan_parameters(c['match_parameters_of'])
        w = min(range(1, 1025), key=lambda w: abs(n_params([d_in] + [w] * len(hidden) + [n_out], grid, k) - target))
        hidden = [w] * len(hidden)
        kan_info = dict(path=c['match_parameters_of'], parameters=int(target), layers=km.layers_dims,
                        n_rnpus=int(km.n_rnpus()))
    layers = [d_in] + hidden + [n_out]
    model = SplineKAN(layers, grid=grid, k=k, noise_scale=float(c.get('noise_scale', 0.3)),
                      base_fun=c.get('base_fun', 'silu'), grid_eps=float(c.get('grid_eps', 0.02)),
                      lamb=float(c.get('lamb', 0.0)), lamb_l1=float(c.get('lamb_l1', 1.0)),
                      lamb_entropy=float(c.get('lamb_entropy', 2.0)), grid_update=bool(c.get('grid_update', True)),
                      grid_update_num=int(c.get('grid_update_num', 10)),
                      stop_grid_update_step=int(c.get('stop_grid_update_step', 50)))
    desc = (f"spline KAN (Liu et al.) {layers}, G = {grid}, k = {k}, base {c.get('base_fun', 'silu')}, grid updates "
            + (f"every {model.grid_every} steps up to step {model.stop_grid}" if model.grid_update else "off")
            + (f", sparsity λ {model.lamb}" if model.lamb > 0 else ""))
    arch = dict(layers=layers, hidden=hidden, grid=grid, k=k, base_fun=c.get('base_fun', 'silu'))
    return model, arch, desc, kan_info, dict(grid=grid, k=k)


SPLINE_KAN_SPEC = dict(section='spline_kan', label='Spline KAN', file='spline_kan', build=build_spline_kan)


def run(config_path=CONFIG_PATH):
    return run_baseline(config_path, SPLINE_KAN_SPEC, __file__)


def load_spline_kan(path, device='cpu'):
    ck = torch.load(path, map_location=device)
    c = ck.get('config', {})
    m = SplineKAN(ck['layers'], grid=ck['grid'], k=ck['k'], base_fun=c.get('base_fun', 'silu'), grid_update=False)
    m.load_state_dict(ck['state_dict'])
    m.eval()
    return m


if __name__ == '__main__':
    run(CONFIG_PATH)
