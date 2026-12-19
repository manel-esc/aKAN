"""
HERMES-like MLP: a behavioural model of an MLP on IBM's 64-core phase-change-memory in-memory computing chip
(Le Gallo et al., Nature Electronics 2023, arXiv:2212.02872), for size studies: how large must the MLP be to reach a
given error at that precision?

Per layer, as on the chip:
  x (INT8 activations, signed, 127 levels; first layer: the scaled input in [-1, 1])
  -> analog matrix-vector product with the weights stored as conductances: W scaled to the layer's largest |W|
     (G = W Gmax / Wmax), optionally rounded to weight_bits levels, plus programming error
     N(0, (weight_noise * Wmax)^2), drawn once per programming of the chip
  -> ADC: adc_bits per polarity (12 on the chip: two unsigned 12-bit values) over a full scale set from the
     largest pre-activation seen in training (x adc_margin), plus optional read noise N(0, (adc_noise * FS)^2)
  -> local digital unit in FP16: scale, + bias, activation: relu (every core), tanh_pwl (the chip's tanh: lookup of
     the bin among tanh_bins bins + linear interpolation; bins-2 equal segments over [-tanh_range, tanh_range] and
     two saturated outer bins), or tanh (exact, reference)
  -> INT8 for the next layer: tanh over [-1, 1]; relu over [0, a_max], a_max from training (99.9th percentile)
  last layer: no activation; the FP16 result optionally as INT8 (output_bits) over [-1.1 m, 1.1 m] with m =
  output_margin (the training targets' range is mapped to [-m, m], as in the digital version).

Not modelled: conductance drift over time, the exact PWM input encoding, ADC nonlinearity after calibration,
inter-core routing. Defaults follow the paper where it gives numbers (12-bit ADC per polarity, INT8 activations,
FP16 digital units, 18-bin tanh); weight_noise is an assumption (see the config): the paper states an effective
weight precision of about 3 bits (one device per polarity) and 3-4 bits (two devices).

Training: noise-aware (fresh programming error at every step, train_noise_factor x the evaluation noise),
straight-through estimators for the roundings. Evaluation: 'clean' without noise, 'noisy' over noise_eval_repeats
programmings of the chip (mean and std).
"""
import math

import torch
import torch.nn as nn

from mlp_fixed.scaled_mlp import ScaledMLP

CORE = 256                     # crossbar size per core (256 x 256); 64 cores on the chip
N_CORES = 64


def ste(x, q):
    """forward q, backward identity."""
    return x + (q - x).detach()


def quant_sym(x, xmax, bits, pass_through=False):
    """Clipped uniform quantiser on [-xmax, xmax] with 2^(bits-1) - 1 levels per sign. Backward: clipped STE (zero
    gradient where the value is clipped), or pass_through (identity everywhere: used where a saturated value must be
    able to come back, e.g. the network output, else training can freeze with every output clipped)."""
    L = 2 ** (bits - 1) - 1
    xc = torch.maximum(torch.minimum(x, xmax), -xmax)
    q = torch.round(xc / xmax * L) / L * xmax
    return ste(x, q) if pass_through else ste(xc, q)


def fp16(x):
    return ste(x, x.to(torch.float16).to(x.dtype))


class HermesMLP(ScaledMLP):
    def __init__(self, layers, activation='relu', weight_bits=None, weight_noise=0.03, weight_scaling='layer',
                 adc_bits=12, adc_noise=0.0, adc_margin=1.0, act_bits=8, tanh_bins=18, tanh_range=4.0,
                 output_bits=8, output_margin=1.0, logit_scale=4.0, train_noise_factor=1.0, ema=0.98):
        super().__init__()
        assert activation in ('relu', 'tanh_pwl', 'tanh'), "hermes activation must be relu, tanh_pwl or tanh"
        assert weight_scaling in ('layer', 'channel')
        self.activation, self.weight_bits, self.weight_noise = activation, weight_bits, float(weight_noise)
        self.weight_scaling, self.adc_bits, self.adc_noise = weight_scaling, int(adc_bits), float(adc_noise)
        self.adc_margin, self.act_bits, self.output_bits = float(adc_margin), int(act_bits), output_bits
        self.output_margin, self.logit_scale = float(output_margin), float(logit_scale)
        self.train_noise_factor, self.ema = float(train_noise_factor), float(ema)
        self.tanh_bins, self.tanh_range = int(tanh_bins), float(tanh_range)
        self.linears = nn.ModuleList([nn.Linear(a, b) for a, b in zip(layers[:-1], layers[1:])])
        n = len(self.linears)
        self.register_buffer('adc_fs', torch.zeros(n))           # ADC full scale per layer (set in training)
        self.register_buffer('act_max', torch.ones(max(n - 1, 1)))  # relu INT8 range per hidden layer
        self.register_buffer('calibrated', torch.zeros(n, dtype=torch.bool))
        bp = torch.linspace(-self.tanh_range, self.tanh_range, self.tanh_bins - 1)
        self.register_buffer('tanh_bp', bp)
        self.register_buffer('tanh_val', torch.tanh(bp))
        self.register_buffer('x_min', -torch.ones(layers[0]))
        self.register_buffer('x_max', torch.ones(layers[0]))
        self.register_buffer('out_scale', torch.ones(layers[-1]))
        self.register_buffer('out_bias', torch.zeros(layers[-1]))
        self.layers_dims = list(layers)
        self.has_noise = self.weight_noise > 0 or self.adc_noise > 0

    def cores_used(self):
        return sum(math.ceil(l.in_features / CORE) * math.ceil(l.out_features / CORE) for l in self.linears)

    # pieces
    def _weights(self, W, noise):
        s = (W.detach().abs().amax(1, keepdim=True) if self.weight_scaling == 'channel'
             else W.detach().abs().max()).clamp_min(1e-8)
        Wq = W if not self.weight_bits else quant_sym(W, s, int(self.weight_bits))
        if noise > 0 and self.weight_noise > 0:
            Wq = Wq + noise * self.weight_noise * s * torch.randn_like(W)
        return Wq

    def _adc(self, y, l, noise):
        if self.training:
            m = y.detach().abs().max().clamp_min(1e-6)
            if not bool(self.calibrated[l]):
                self.adc_fs[l] = m
            else:
                self.adc_fs[l] = self.ema * self.adc_fs[l] + (1 - self.ema) * m
        fs = (self.adc_fs[l] * self.adc_margin).clamp_min(1e-6).detach().clone()   # buffers change in place later
        if noise > 0 and self.adc_noise > 0:
            y = y + noise * self.adc_noise * fs * torch.randn_like(y)
        L = 2 ** self.adc_bits - 1                              # per polarity (unsigned magnitude)
        yc = torch.maximum(torch.minimum(y, fs), -fs)
        return ste(y, torch.round(yc / fs * L) / L * fs)              # pass-through gradient (see quant_sym)

    def _tanh_pwl(self, a):
        bp, v = self.tanh_bp, self.tanh_val
        ac = a.clamp(bp[0], bp[-1])
        i = torch.bucketize(ac.detach(), bp).clamp(1, len(bp) - 1)
        x0, x1, y0, y1 = bp[i - 1], bp[i], v[i - 1], v[i]
        return y0 + (y1 - y0) * (ac - x0) / (x1 - x0)

    def _act(self, a, l):
        if self.activation == 'relu':
            r = torch.relu(a)
            if self.training:
                q = torch.quantile(r.detach().flatten()[:200000].float(), 0.999).clamp_min(1e-3)
                with torch.no_grad():
                    self.act_max[l] = q if not bool(self.calibrated[l]) else \
                        self.ema * self.act_max[l] + (1 - self.ema) * q
            return quant_sym(r, self.act_max[l].detach().clone(), self.act_bits)
        t = self._tanh_pwl(a) if self.activation == 'tanh_pwl' else torch.tanh(a)
        return quant_sym(t, torch.tensor(1.0, device=a.device), self.act_bits)

    def forward(self, x, noise=False):
        """noise=True (evaluation): one programming of the chip (fresh weight error) + ADC read noise.
        In training the noise is always on (x train_noise_factor)."""
        nz = self.train_noise_factor if self.training else (1.0 if noise else 0.0)
        one = torch.tensor(1.0, device=x.device)
        h = quant_sym(self.scaled_input(x), one, self.act_bits)
        n = len(self.linears)
        for l, lin in enumerate(self.linears):
            y = h @ self._weights(lin.weight, nz).t()                        # analog MVM
            y = self._adc(y, l, nz)
            a = fp16(y + lin.bias)                                           # local digital unit (FP16)
            if l == n - 1:
                z = a
                if self.output_bits:
                    z = quant_sym(z, torch.tensor(1.1 * self.output_margin, device=x.device), int(self.output_bits),
                                  pass_through=True)
            else:
                h = self._act(a, l)
            if self.training:
                self.calibrated[l] = True
        return self.out_scale * z + self.out_bias

    def describe(self):
        return (f"HERMES-like MLP {self.layers_dims}, activation {self.activation}"
                + (f" ({self.tanh_bins} bins)" if self.activation == 'tanh_pwl' else '')
                + f", weights {'analog' if not self.weight_bits else f'{self.weight_bits}-bit'} "
                  f"(per {self.weight_scaling}) + programming error {self.weight_noise:g}·Wmax, ADC {self.adc_bits} bit"
                  f"/polarity" + (f" + read noise {self.adc_noise:g}·FS" if self.adc_noise else '')
                + f", INT{self.act_bits} activations, FP16 digital, {self.cores_used()} of {N_CORES} cores")
