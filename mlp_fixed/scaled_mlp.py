"""Input scaling, fixed output affine and float reference shared by the digital (FixedMLP) and the HERMES-like MLP.

A subclass sets linears, activation, output_margin, logit_scale and the buffers x_min, x_max, out_scale, out_bias.
"""
import numpy as np
import torch
import torch.nn as nn


class ScaledMLP(nn.Module):
    def init_output(self, y_train, task):
        """Fixed output affine: regression targets' range -> z in [-output_margin, output_margin]; classification:
        logits = logit_scale * z."""
        with torch.no_grad():
            if task == 'regression':
                lo, hi = float(np.min(y_train)), float(np.max(y_train))
                self.out_scale.fill_(max(hi - lo, 1e-12) / (2 * self.output_margin))
                self.out_bias.fill_((hi + lo) / 2)
            else:
                self.out_scale.fill_(self.logit_scale)
                self.out_bias.fill_(0.0)

    def scaled_input(self, x):
        return (2 * (x - self.x_min) / (self.x_max - self.x_min).clamp_min(1e-12) - 1).clamp(-1, 1)

    @torch.no_grad()
    def forward_float(self, x):
        """The same weights in float, exact tanh / relu, no quantisation and no noise (reference for the
        quantisation loss)."""
        h = self.scaled_input(x)
        for l, lin in enumerate(self.linears):
            h = lin(h)
            if l < len(self.linears) - 1:
                h = torch.relu(h) if self.activation == 'relu' else torch.tanh(h)
        return self.out_scale * h + self.out_bias
