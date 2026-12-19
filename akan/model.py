"""
Kolmogorov-Arnold network (KAN) whose edge functions are RNPUs, simulated with a frozen surrogate model.

Structure
---------
layer l maps in_dim -> out_dim. Every pair (input i, output j) is an *edge*; an edge contains `edge_size` RNPUs:

    phi_ij(u_i) = sum_k  s_ijk * I( V_ijk(u_i) )           output_j = sum_i phi_ij(u_i)

  * u_i in [-1, 1] is the layer input (first layer: data features normalised by their training min/max;
    hidden layers: the previous layer's outputs, clamped to [-1, 1] = the physical limit, with an optional penalty
    that keeps them inside).
  * Input mapping (input_mapping): u_i -> input voltage of RNPU k, always inside the allowed range:
        edge_w / rnpu_w     V = w * u            one w per edge (shared by its RNPUs) / per RNPU
        edge_wb / rnpu_wb   V = w * u + b        one w and b per edge / per RNPU
        endpoints           V = V_a + (V_b - V_a) * (u + 1) / 2, V_a, V_b per RNPU (earlier scheme)
    w < 0 is allowed (an inverted mapping).
  * Every other electrode of the RNPU is a control: one learnable, range-limited voltage per electrode.
  * The input electrode d of every RNPU is chosen at random (fixed after construction) among the allowed electrodes.
  * I = surrogate current I_x [nA] (frozen surrogate). output_mode 'relative_0V' uses I(V) - I(input electrode at 0 V)
    instead, i.e. the return-to-zero difference measured in hardware.
  * s_ijk = learnable output scale of every RNPU.
  * After the last layer: y = out_scale * z + out_bias (learnable, per output) for any task output range.

Voltage ranges default to the range each electrode covered in the surrogate's training data (the surrogate is not
valid outside it); they can be narrowed with `voltage_ranges`.

Several devices: every RNPU has a device (layer buffer device_id; 0 = the surrogate given at construction).
add_device() adds another device's surrogate, set_rnpu_device() moves one RNPU to it (its voltages are kept), so a
trained KAN can have single RNPUs replaced by RNPUs of other devices (akan/replace_rnpu.py).

Noise: forward(x, noise=True) adds the measured noise of the surrogate (meta['noise_model'] for absolute currents,
meta['noise_model_value'] for the 0 V-referenced difference) to every RNPU output. forward(x, noise='train') uses the
training noise instead: the measured model times noise_factor, plus a floor noise_floor_nA (in quadrature).
gain_penalty(): sum of the squared current-to-output gains of all RNPUs (for the scale_l2 penalty in training).

Sparsity (akan/train_akan.py, sparsity section), at the level of nodes (default) or edges:
  node: G_h = ||s||_2 over every RNPU of every OUTGOING edge of hidden node h (the gains that read h out);
        sparsity_penalty('ratio', 'node') = per hidden layer sum_h G_h / sqrt(sum_h G_h^2) - 1, the Hoyer-type
        concentration on few nodes. Outgoing gains, because the gains into a node could be shrunk and compensated by
        the next layer's input weights of that node alone; rescaling all gains into a next node changes every G_h
        alike, which the ratio ignores (plain L1 would not). prune_nodes() removes a hidden node when its largest
        incoming or largest outgoing edge swing is below threshold x the largest of its layer (as Liu et al., KAN).
  edge: g_ji = ||s_ji||_2 over the RNPUs of an edge; ratio per node over its incoming edges; prune_edges().
'group_l1' = the plain sum of the norms (for comparison). Pruned edges are zeroed (edge_mask, saved with the model);
hardware_parameters() then lists only the RNPUs of the remaining edges.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sigma(nm, current):
    """Noise sigma [nA] from a noise-model dict (see surrogate_training.fit_noise_model)."""
    if not nm:
        return torch.zeros_like(current)
    i = current.abs()
    if nm['type'] == 'fit':
        return torch.sqrt(torch.tensor(nm['a'] ** 2, dtype=i.dtype, device=i.device) + (nm['b'] * i) ** 2)
    return torch.from_numpy(np.interp(i.detach().cpu().numpy(), nm['I'], nm['sigma'])).to(i)


class RNPUKANLayer(nn.Module):
    def __init__(self, kan, in_dim, out_dim, edge_size, input_cols, generator):
        super().__init__()
        self._kan = [kan]                       # parent (shared surrogate, ranges); list = not a submodule
        self.in_dim, self.out_dim, self.edge_size = in_dim, out_dim, edge_size
        n_el = kan.n_el
        shape = (out_dim, in_dim, edge_size)
        self.register_buffer('input_col', input_cols.reshape(shape).long())
        self.register_buffer('device_id', torch.zeros(shape, dtype=torch.long))   # which device (surrogate) per RNPU
        self.register_buffer('edge_mask', torch.ones(out_dim, in_dim))          # 0 = edge pruned (all its RNPUs)
        # controls: unconstrained parameters, voltage = lo + (hi - lo) * sigmoid(p); random start inside the range
        u = torch.rand(*shape, n_el, generator=generator) * 0.8 + 0.1
        self.ctrl_raw = nn.Parameter(torch.logit(u))
        # input mapping endpoints (fraction of the input electrode's range): start at 10 % / 90 %, random orientation
        a = torch.full(shape, 0.1)
        flip = torch.rand(shape, generator=generator) < 0.5
        self.mapping = kan.input_mapping
        # mapping groups: the RNPUs of an edge are split into n_groups consecutive groups of group_size RNPUs that
        # share one w (and b). edge_*: input_groups groups (default 1 = the whole edge); rnpu_*: one group per RNPU
        if self.mapping.startswith('rnpu') or self.mapping == 'endpoints':
            self.n_groups = edge_size
        else:
            self.n_groups = int(kan.input_groups or 1)
            assert 1 <= self.n_groups <= edge_size and edge_size % self.n_groups == 0, \
                f"input_groups {self.n_groups} must divide edge_size {edge_size}"
        self.group_size = edge_size // self.n_groups
        if self.mapping == 'endpoints':
            ends = torch.stack([torch.where(flip, 1 - a, a), torch.where(flip, a, 1 - a)], -1)
            self.in_raw = nn.Parameter(torch.logit(ends))
        else:
            # V = b + w * u with |w| <= the largest value that keeps V inside the allowed range for every u in [-1, 1]
            # w = w_max * tanh(p): starts at 80 % of w_max with a random sign; b (if any) starts mid-range
            n = self.n_groups
            sgn = torch.where(flip, -1.0, 1.0)[..., :n]
            self.in_w = nn.Parameter(math.atanh(0.8) * sgn)
            if self.mapping.endswith('_wb'):
                self.in_b = nn.Parameter(torch.zeros(out_dim, in_dim, n))
            lo, hi = self._input_range()
            if self.mapping.endswith('_w'):
                assert bool((lo < 0).all() and (hi > 0).all()), \
                    f"input_mapping {self.mapping} (V = w*u) needs 0 V strictly inside the input electrodes' ranges"
            assert bool((hi > lo).all()), \
                "input_mapping per edge / group: the RNPUs sharing a mapping use input electrodes whose ranges do not overlap"
        # output scale: random sign, size so that the layer output starts at roughly unit spread
        i_rms = kan.current_rms
        self.scale = nn.Parameter((torch.rand(shape, generator=generator) * 2 - 1)
                                  * math.sqrt(3.0 / (in_dim * edge_size)) / i_rms)

    @property
    def kan(self):
        return self._kan[0]

    def _lohi(self):
        """Voltage ranges of every RNPU's electrodes, (out, in, E, n_el): those of its device."""
        k = self.kan
        return k.dev_lo[self.device_id], k.dev_hi[self.device_id]

    def control_voltages(self):
        lo, hi = self._lohi()
        return lo + (hi - lo) * torch.sigmoid(self.ctrl_raw)                          # (out, in, E, n_el)

    def _input_electrode_range(self):
        lo, hi = self._lohi()
        idx = self.input_col[..., None]
        return lo.gather(-1, idx)[..., 0], hi.gather(-1, idx)[..., 0]                 # (out, in, E)

    def _input_range(self):
        """Allowed input voltage range per mapping group (out, in, n_groups): the overlap of its RNPUs' ranges (per
        RNPU for rnpu_* mappings, per edge for edge_* with one group)."""
        lo, hi = self._input_electrode_range()
        if self.mapping.startswith('edge'):
            sh = lo.shape[:-1] + (self.n_groups, self.group_size)
            lo, hi = lo.reshape(sh).max(-1).values, hi.reshape(sh).min(-1).values
        return lo, hi

    def input_endpoints(self):
        """Input voltage at u = -1 and u = +1 for every RNPU, (out, in, E, 2). Always inside the allowed range."""
        if self.mapping == 'endpoints':
            lo, hi = self._input_electrode_range()                                      # (out, in, E)
            return lo[..., None] + (hi - lo)[..., None] * torch.sigmoid(self.in_raw)    # (out, in, E, 2)
        lo, hi = self._input_range()
        if self.mapping.endswith('_w'):
            c = torch.zeros_like(lo)
            w_max = torch.minimum(-lo, hi)
        else:
            c = lo + (hi - lo) * torch.sigmoid(self.in_b)
            w_max = torch.minimum(c - lo, hi - c)
        w = w_max * torch.tanh(self.in_w)
        e = torch.stack([c - w, c + w], -1)                                            # (out, in, n_groups, 2)
        return e.repeat_interleave(self.group_size, dim=2)                             # (out, in, E, 2)

    def voltages(self, u, input_value=None):
        """All electrode voltages, (B, out, in, E, n_el). input_value overrides the input electrode voltage."""
        e = self.input_endpoints()
        if input_value is None:
            v_in = e[..., 0] + (e[..., 1] - e[..., 0]) * (u[:, None, :, None] + 1) / 2
        else:
            v_in = torch.full((u.shape[0],) + e.shape[:-1], float(input_value), device=u.device, dtype=u.dtype)
        mask = F.one_hot(self.input_col, self.kan.n_el).to(u.dtype)
        return self.control_voltages() * (1 - mask) + v_in[..., None] * mask

    def rnpu_currents(self, u, noise=False):
        """Current of every RNPU, (B, out, in, E) [nA]."""
        k = self.kan
        V = self.voltages(u)
        I = k.device_currents(V, self.device_id)
        if k.output_mode == 'relative_0V':
            I0 = k.device_currents(self.voltages(u, input_value=0.0), self.device_id)
            if noise:
                D = I - I0
                return D + k.noise_sigma('noise_model_value', torch.maximum(I.abs(), I0.abs()), self.device_id,
                                         noise) * torch.randn_like(D)
            return I - I0
        if noise:
            I = I + k.noise_sigma('noise_model', I, self.device_id, noise) * torch.randn_like(I)
        return I

    @torch.no_grad()
    def set_voltages(self, ctrl_V, ends):
        """Set the parameters so that every RNPU gets these control voltages (out, in, E, n_el) and input voltages at
        u = -1 / +1 (out, in, E, 2), with the ranges of its (possibly new) device. Values outside a device's range are
        clipped to it. Returns the largest change of any voltage [V] (0 = reproduced exactly)."""
        lo, hi = self._lohi()
        eps = 1e-5
        f = ((ctrl_V - lo) / (hi - lo).clamp_min(1e-12)).clamp(eps, 1 - eps)
        self.ctrl_raw.copy_(torch.logit(f))
        if self.mapping == 'endpoints':
            elo, ehi = self._input_electrode_range()
            f = ((ends - elo[..., None]) / (ehi - elo).clamp_min(1e-12)[..., None]).clamp(eps, 1 - eps)
            self.in_raw.copy_(torch.logit(f))
        else:
            e = ends[..., ::self.group_size, :]                    # per group: the (shared) values of its first RNPU
            w = (e[..., 1] - e[..., 0]) / 2
            if self.mapping.endswith('_wb'):
                rlo, rhi = self._input_range()
                c = (e[..., 1] + e[..., 0]) / 2
                fb = ((c - rlo) / (rhi - rlo).clamp_min(1e-12)).clamp(eps, 1 - eps)
                self.in_b.copy_(torch.logit(fb))
            # w_max follows from the range (and, for _wb, from the centre just set)
            lo_r, hi_r = self._input_range()
            if self.mapping.endswith('_w'):
                w_max = torch.minimum(-lo_r, hi_r)
            else:
                cc = lo_r + (hi_r - lo_r) * torch.sigmoid(self.in_b)
                w_max = torch.minimum(cc - lo_r, hi_r - cc)
            self.in_w.copy_(torch.atanh((w / w_max.clamp_min(1e-12)).clamp(-1 + eps, 1 - eps)))
        dv = max(float((self.control_voltages() - ctrl_V).abs().max()),
                 float((self.input_endpoints() - ends).abs().max()))
        return dv

    def forward(self, u, noise=False):
        c = self.scale * self.edge_mask[..., None] * self.rnpu_currents(u, noise)     # (B, out, in, E)
        if getattr(self, 'track', False):
            self.last_phi = c.sum(-1)                         # edge functions of this batch (sparsity: swing)
        return c.sum(dim=(2, 3))                              # (B, out)


class RNPUKAN(nn.Module):
    def __init__(self, surrogate, layers, edge_size=1, input_electrode='random', input_electrode_choices='all',
                 output_mode='absolute', voltage_ranges=None, seed=0, input_mapping='endpoints', input_groups=None):
        """
        surrogate               model from surrogate_training.load_surrogate (frozen here)
        layers                  e.g. [2, 5, 1]: input features, hidden widths, outputs
        edge_size               RNPUs per edge
        input_electrode         'random' or a physical electrode number (same for all RNPUs)
        input_electrode_choices 'all' or a list of physical electrode numbers allowed as input
        output_mode             'absolute' (I) or 'relative_0V' (I - I(input electrode at 0 V))
        input_mapping           how u in [-1, 1] becomes the input voltage V (always inside the allowed range):
                                  'edge_w'    V = w * u, one w per edge (shared by its RNPUs)
                                  'edge_wb'   V = w * u + b, one w and b per edge
                                  'rnpu_w'    V = w * u, one w per RNPU
                                  'rnpu_wb'   V = w * u + b, one w and b per RNPU
                                  'endpoints' learnable V(u=-1) and V(u=+1) per RNPU (older KANs)
                                Per edge, the allowed range is the overlap of the ranges of the edge's input electrodes;
                                '_w' mappings need 0 V inside it and use the symmetric part [-min(|lo|, hi), +...].
        input_groups            edge_w / edge_wb only: split every edge into this many groups of consecutive RNPUs,
                                each group with its own w (and b); must divide edge_size. None / 1 = one per edge,
                                edge_size = one per RNPU (as rnpu_w / rnpu_wb). E.g. edge_size 6, input_groups 2:
                                RNPUs 0-2 share one mapping, RNPUs 3-5 another.
        voltage_ranges         None (= ranges seen in the surrogate training data) or {electrode: [min, max]}
        """
        super().__init__()
        assert output_mode in ('absolute', 'relative_0V')
        assert input_mapping in ('endpoints', 'edge_w', 'edge_wb', 'rnpu_w', 'rnpu_wb'), \
            "input_mapping must be edge_w, edge_wb, rnpu_w, rnpu_wb or endpoints"
        self.input_mapping = input_mapping
        self.input_groups = int(input_groups) if input_groups else None
        if self.input_groups and input_mapping.startswith('rnpu'):
            assert self.input_groups == int(edge_size), "input_groups is for edge_w / edge_wb (rnpu_* = one group per RNPU)"
        self.surrogate = surrogate
        for p in self.surrogate.parameters():
            p.requires_grad_(False)
        self.surrogate.eval()
        m = surrogate.meta
        # column order of the surrogate: meta['electrodes'] (electrode-agnostic surrogates), or controls + input
        self.electrodes = [int(e) for e in m['electrodes']] if m.get('electrodes') else \
            list(m['control_electrodes']) + [m['input_electrode']]
        self.n_el = len(self.electrodes)
        self.out_col = m['outputs'].index('I_x') if 'I_x' in m['outputs'] else 0
        rng = torch.tensor(m['input_ranges'], dtype=torch.float32)
        if voltage_ranges:
            for el, (a, b) in voltage_ranges.items():
                c = self.electrodes.index(int(el))
                assert rng[c, 0] <= a < b <= rng[c, 1], f"range for electrode {el} outside the surrogate's data range"
                rng[c] = torch.tensor([a, b])
        self.register_buffer('v_lo', rng[:, 0].clone())
        self.register_buffer('v_hi', rng[:, 1].clone())
        # devices: 0 = the surrogate above; more can be added (add_device) and given to single RNPUs (set_rnpu_device)
        self.voltage_ranges = voltage_ranges
        self.device_labels = ['device1']
        self.device_surrogates = [None]                 # file of every added device's surrogate (for saving)
        self.extra_surrogates = nn.ModuleList()
        self.register_buffer('dev_lo', rng[:, 0].clone()[None])
        self.register_buffer('dev_hi', rng[:, 1].clone()[None])
        self.output_mode = output_mode
        self.layers_dims = list(layers)
        self.edge_size = int(edge_size)
        self.surrogate_input_electrode = m.get('input_electrode')     # None: no electrode was special in the data

        g = torch.Generator().manual_seed(int(seed))
        # typical current magnitude, for the initial output scales
        with torch.no_grad():
            V = self.v_lo + (self.v_hi - self.v_lo) * torch.rand(4096, self.n_el, generator=g)
            I = self.surrogate_current(V)
            if output_mode == 'relative_0V':
                V0 = V.clone()
                V0[:, -1] = 0.0
                I = I - self.surrogate_current(V0)
            self.current_rms = float(torch.sqrt((I ** 2).mean()).clamp_min(1e-6))

        if input_electrode_choices == 'all':
            choices = list(range(self.n_el))
        else:
            choices = [self.electrodes.index(int(e)) for e in input_electrode_choices]
        if input_electrode != 'random':
            choices = [self.electrodes.index(int(input_electrode))]
        if output_mode == 'relative_0V':
            for c in choices:
                assert self.v_lo[c] <= 0 <= self.v_hi[c], \
                    f"relative_0V needs 0 V inside the range of electrode {self.electrodes[c]}"
        self.layers = nn.ModuleList()
        for d_in, d_out in zip(layers[:-1], layers[1:]):
            n = d_out * d_in * self.edge_size
            if input_electrode == 'random':
                cols = torch.tensor(choices)[torch.randint(len(choices), (n,), generator=g)]
            else:
                cols = torch.full((n,), self.electrodes.index(int(input_electrode)))
            self.layers.append(RNPUKANLayer(self, d_in, d_out, self.edge_size, cols, g))
        self.out_scale = nn.Parameter(torch.ones(layers[-1]))
        self.out_bias = nn.Parameter(torch.zeros(layers[-1]))
        self.register_buffer('x_min', -torch.ones(layers[0]))
        self.register_buffer('x_max', torch.ones(layers[0]))
        self.penalty = torch.tensor(0.0)
        self.noise_factor, self.noise_floor_nA = 1.0, 0.0    # training noise only (noise_sigma with noise='train')

    def surrogate_current(self, V, device=0):
        shape = V.shape[:-1]
        sur = self.surrogate if device == 0 else self.extra_surrogates[device - 1]
        return sur(V.reshape(-1, self.n_el))[:, self.out_col].reshape(shape)

    def device_meta(self, device):
        return (self.surrogate if device == 0 else self.extra_surrogates[device - 1]).meta

    def device_currents(self, V, device_id):
        """Surrogate currents of RNPUs that may sit on different devices: V (B, out, in, E, n_el), device_id (out, in, E)."""
        I = self.surrogate_current(V, 0)
        for d in range(1, len(self.device_labels)):
            if bool((device_id == d).any()):
                I = torch.where(device_id == d, self.surrogate_current(V, d), I)
        return I

    def device_sigma(self, key, I, device_id):
        s = _sigma(self.device_meta(0).get(key), I)
        for d in range(1, len(self.device_labels)):
            if bool((device_id == d).any()):
                s = torch.where(device_id == d, _sigma(self.device_meta(d).get(key), I), s)
        return s

    def noise_sigma(self, key, I, device_id, noise=True):
        """Noise sigma per RNPU [nA]. noise=True: the measured noise model (evaluation, robustness). noise='train':
        the training noise, sqrt((noise_factor * measured)^2 + noise_floor_nA^2); the floor stands for errors the
        noise model does not contain (surrogate error), so training avoids RNPUs whose small current swing needs a
        large gain."""
        s = self.device_sigma(key, I, device_id)
        if noise == 'train' and (self.noise_factor != 1.0 or self.noise_floor_nA > 0):
            s = torch.sqrt((self.noise_factor * s) ** 2 + self.noise_floor_nA ** 2)
        return s

    # edge sparsity
    def edge_gain_norms(self):
        """Per layer: (out, in) group norm of the output gains of every edge, ||s_ji.||_2 (pruned edges: 0)."""
        return [torch.sqrt((L.scale ** 2).sum(-1) + 1e-20) * L.edge_mask for L in self.layers]

    def track_edges(self, on=True):
        """Keep every layer's edge functions of the last forward pass (needed for measure 'swing')."""
        for L in self.layers:
            L.track = bool(on)
            if not on and hasattr(L, 'last_phi'):
                del L.last_phi

    def _edge_swing(self, L):
        """(out, in) std over the last batch of every edge function phi_ji (differentiable)."""
        phi = getattr(L, 'last_phi', None)
        if phi is None:
            raise RuntimeError("measure 'swing' needs track_edges(True) and a forward pass first")
        return torch.sqrt(phi.var(0, unbiased=False) + 1e-20) * L.edge_mask

    def node_gain_norms(self, inputs=False, measure='gain'):
        """Per hidden layer (and the input layer if inputs), G_h over the OUTGOING edges of node h:
        gain:  ||s||_2 over all their RNPUs
        swing: sqrt(sum_j std(phi_jh)^2), the swing of the edge functions over the last batch, i.e. what the node
               actually passes on (a small gain on a large current swing counts as much as the reverse)"""
        out = []
        for k in range(0 if inputs else 1, len(self.layers)):
            L = self.layers[k]
            if measure == 'swing':
                out.append(torch.sqrt((self._edge_swing(L) ** 2).sum(0) + 1e-20))                # (in,)
            else:
                out.append(torch.sqrt(((L.scale * L.edge_mask[..., None]) ** 2).sum(dim=(0, 2)) + 1e-20))
        return out

    def sparsity_penalty(self, form='ratio', level='node', inputs=False, measure='gain'):
        if level == 'node':
            p = self.out_scale.new_zeros(())
            for G in self.node_gain_norms(inputs, measure):
                if form == 'ratio':
                    p = p + G.sum() / torch.sqrt((G ** 2).sum() + 1e-20) - 1
                elif form == 'group_l1':
                    p = p + G.sum()
                else:
                    raise ValueError("sparsity form must be 'ratio' or 'group_l1'")
            return p
        return self.edge_sparsity_penalty(form, measure)

    def edge_sparsity_penalty(self, form='ratio', measure='gain'):
        """ratio: sum over every node j of sum_i g_ji / sqrt(sum_i g_ji^2) - 1 (0 if one edge carries the node,
        sqrt(n) - 1 if n edges share it equally; invariant to rescaling all gains into a node).
        group_l1: sum of all g_ji, the last layer times |out_scale| (NOT rescaling-proof)."""
        p = self.out_scale.new_zeros(())
        gs = [self._edge_swing(L) for L in self.layers] if measure == 'swing' else self.edge_gain_norms()
        for k, (L, g) in enumerate(zip(self.layers, gs)):
            if form == 'ratio':
                p = p + (g.sum(1) / torch.sqrt((g ** 2).sum(1) + 1e-20) - 1).sum()
            elif form == 'group_l1':
                p = p + (g * (self.out_scale.abs()[:, None] if k == len(self.layers) - 1 else 1.0)).sum()
            else:
                raise ValueError("sparsity form must be 'ratio' or 'group_l1'")
        return p

    @torch.no_grad()
    def edge_importance(self, x):
        """Per layer: (out, in) swing of every edge function over the points x = std of phi_ji(u_i) (no noise)."""
        u = 2 * (x - self.x_min) / (self.x_max - self.x_min).clamp_min(1e-12) - 1
        out = []
        for L in self.layers:
            u = u.clamp(-1, 1)
            phi = (L.scale * L.edge_mask[..., None] * L.rnpu_currents(u)).sum(-1)      # (B, out, in)
            out.append(phi.std(0) if len(phi) > 1 else phi.abs()[0])
            u = phi.sum(-1)
        return out

    @torch.no_grad()
    def apply_masks(self):
        for L in self.layers:
            L.scale.mul_(L.edge_mask[..., None])

    @torch.no_grad()
    def remove_dead_nodes(self):
        """A hidden node without incoming or without outgoing edges loses all its edges (repeated until stable)."""
        changed = True
        while changed:
            changed = False
            for k in range(len(self.layers) - 1):
                A, B = self.layers[k], self.layers[k + 1]
                dead = (A.edge_mask.sum(1) == 0) | (B.edge_mask.sum(0) == 0)
                if bool(((A.edge_mask[dead] != 0).any()) or ((B.edge_mask[:, dead] != 0).any())):
                    A.edge_mask[dead] = 0
                    B.edge_mask[:, dead] = 0
                    changed = True

    @torch.no_grad()
    def prune_nodes(self, x, threshold=0.02, inputs=False):
        """Remove every hidden node whose incoming score (largest swing of its incoming edges) or outgoing score
        (largest swing of its outgoing edges) is below threshold x the largest score of that kind in its layer; with
        inputs, also input features whose outgoing score is below. Then dead nodes. Returns a summary."""
        imp = self.edge_importance(x)
        nodes = []
        for k in range(len(self.layers) - 1):                  # hidden layer k+1: outputs of layers[k]
            s_in = imp[k].max(1).values                         # (h,)
            s_out = imp[k + 1].max(0).values                    # (h,)
            r_in = s_in / s_in.max().clamp_min(1e-30)
            r_out = s_out / s_out.max().clamp_min(1e-30)
            drop = (r_in < threshold) | (r_out < threshold)
            self.layers[k].edge_mask[drop] = 0
            self.layers[k + 1].edge_mask[:, drop] = 0
            nodes.append(dict(layer=k + 1, in_score=[round(float(v), 4) for v in r_in],
                              out_score=[round(float(v), 4) for v in r_out],
                              removed=[int(h) for h in torch.nonzero(drop).flatten()]))
        if inputs:
            s_out = imp[0].max(0).values
            r_out = s_out / s_out.max().clamp_min(1e-30)
            drop = r_out < threshold
            self.layers[0].edge_mask[:, drop] = 0
            nodes.insert(0, dict(layer=0, out_score=[round(float(v), 4) for v in r_out],
                                 removed=[int(h) for h in torch.nonzero(drop).flatten()]))
        self.remove_dead_nodes()
        self.apply_masks()
        return dict(self.pruning_summary(imp, threshold), level='node', nodes=nodes)

    @torch.no_grad()
    def prune_edges(self, x, threshold=0.02):
        """Prune every edge whose swing over x is below threshold x the largest swing into the same node, then
        dead nodes: a hidden node with no incoming or no outgoing edge left loses all its edges. Returns a summary."""
        imp = self.edge_importance(x)
        for L, m in zip(self.layers, imp):
            keep = m >= threshold * m.max(1, keepdim=True).values.clamp_min(1e-30)
            L.edge_mask.mul_(keep.to(L.edge_mask.dtype))
        self.remove_dead_nodes()
        self.apply_masks()
        return dict(self.pruning_summary(imp, threshold), level='edge')

    def pruning_summary(self, imp=None, threshold=None):
        layers = []
        for k, L in enumerate(self.layers):
            m = L.edge_mask
            layers.append(dict(layer=k, edges_kept=int(m.sum()), edges_total=int(m.numel()),
                               kept=[[int(i), int(j)] for j, i in zip(*torch.nonzero(m, as_tuple=True))],
                               importance=None if imp is None else imp[k].cpu().numpy().round(6).tolist()))
        widths = [int((self.layers[0].edge_mask.sum(0) > 0).sum())] + \
                 [int((L.edge_mask.sum(1) > 0).sum()) for L in self.layers]
        return dict(threshold=threshold, layers=layers, effective_layers=widths,
                    n_rnpus_active=self.n_rnpus_active(), n_rnpus_total=self.n_rnpus())

    def n_rnpus_active(self):
        return int(sum(int(L.edge_mask.sum()) * L.edge_size for L in self.layers))

    def gain_penalty(self):
        """Sum over RNPUs of the squared gain from its current to what follows [(unit / nA)^2]: |s * out_scale| in the
        last layer (the |s·a| of hardware_noise_check.py), |s| in hidden layers (hidden values live in [-1, 1]).
        With an MSE loss, scale_l2 * gain_penalty() is what a noise of sqrt(scale_l2) nA on every last-layer RNPU
        would add to the loss, without the randomness."""
        p = self.out_scale.new_zeros(())
        for k, L in enumerate(self.layers):
            s = L.scale
            if k == len(self.layers) - 1:
                s = s * self.out_scale[:, None, None]
            p = p + (s ** 2).sum()
        return p

    def add_device(self, surrogate, label, path=None):
        """Another device (its surrogate, frozen) that single RNPUs can be moved to. Same electrodes required."""
        m = surrogate.meta
        el = [int(e) for e in m['electrodes']] if m.get('electrodes') else \
            list(m['control_electrodes']) + [m['input_electrode']]
        assert el == self.electrodes, f"device {label}: electrodes {el} differ from {self.electrodes}"
        assert label not in self.device_labels, f"device label {label} is used already"
        for q in surrogate.parameters():
            q.requires_grad_(False)
        surrogate.eval()
        rng = torch.tensor(m['input_ranges'], dtype=torch.float32)
        for e, (a, b) in (self.voltage_ranges or {}).items():         # the same narrowing as for the first device
            c = self.electrodes.index(int(e))
            rng[c, 0], rng[c, 1] = max(float(rng[c, 0]), a), min(float(rng[c, 1]), b)
        self.extra_surrogates.append(surrogate)
        self.device_labels.append(label)
        self.device_surrogates.append(path)
        self.dev_lo = torch.cat([self.dev_lo, rng[None, :, 0].to(self.dev_lo)])
        self.dev_hi = torch.cat([self.dev_hi, rng[None, :, 1].to(self.dev_hi)])
        return len(self.device_labels) - 1

    @torch.no_grad()
    def set_rnpu_device(self, layer, output, input, rnpu, device):
        """Move one RNPU to another device, keeping all its voltages (controls and input mapping) where possible.
        Returns the largest voltage change [V] needed to stay inside the new device's ranges (0 = none)."""
        L = self.layers[layer]
        ctrl, ends = L.control_voltages().clone(), L.input_endpoints().clone()
        L.device_id[output, input, rnpu] = int(device)
        return L.set_voltages(ctrl, ends)

    def train(self, mode=True):
        super().train(mode)
        self.surrogate.eval()                   # the surrogates always stay in eval mode
        for s in self.extra_surrogates:
            s.eval()
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def set_input_normalization(self, x_min, x_max):
        self.x_min.copy_(torch.as_tensor(x_min, dtype=torch.float32))
        self.x_max.copy_(torch.as_tensor(x_max, dtype=torch.float32))

    def set_output_affine(self, scale, bias):
        with torch.no_grad():
            self.out_scale.copy_(torch.as_tensor(scale, dtype=torch.float32))
            self.out_bias.copy_(torch.as_tensor(bias, dtype=torch.float32))

    # forward
    def forward(self, x, noise=False):
        u = 2 * (x - self.x_min) / (self.x_max - self.x_min).clamp_min(1e-12) - 1
        pen = x.new_zeros(())
        for k, layer in enumerate(self.layers):
            if k > 0:
                pen = pen + (F.relu(u.abs() - 1) ** 2).mean()       # hidden inputs outside the physical range
            u = layer(u.clamp(-1, 1), noise)
        self.penalty = pen
        return self.out_scale * u + self.out_bias

    def edge_function(self, layer, j, i, u, noise=False):
        """phi_ij(u) of one edge (sum over its RNPUs, scales included), for plotting."""
        L = self.layers[layer]
        U = torch.zeros(len(u), L.in_dim, dtype=torch.float32, device=self.v_lo.device)
        U[:, i] = torch.as_tensor(u, dtype=torch.float32, device=self.v_lo.device)
        with torch.no_grad():
            I = L.rnpu_currents(U, noise)[:, j, i, :]
            return (L.scale[j, i] * L.edge_mask[j, i] * I).sum(-1)

    def n_rnpus(self):
        return sum(L.out_dim * L.in_dim * L.edge_size for L in self.layers)

    def hardware_parameters(self, include_pruned=False):
        """Everything needed to run the trained KAN on hardware, as plain python types. RNPUs of pruned edges are
        left out (nothing to measure), unless include_pruned (then with pruned=True)."""
        rnpus = []
        with torch.no_grad():
            for l, L in enumerate(self.layers):
                ctrl, ends = L.control_voltages(), L.input_endpoints()
                for j in range(L.out_dim):
                    for i in range(L.in_dim):
                        pruned = bool(L.edge_mask[j, i] == 0)
                        if pruned and not include_pruned:
                            continue
                        for k in range(L.edge_size):
                            d = int(L.input_col[j, i, k])
                            rnpus.append(dict(
                                layer=l, output=j, input=i, rnpu=k, mapping_group=k // L.group_size,
                                input_electrode=self.electrodes[d],
                                device=self.device_labels[int(L.device_id[j, i, k])],
                                input_voltage_at_u_minus1=float(ends[j, i, k, 0]),
                                input_voltage_at_u_plus1=float(ends[j, i, k, 1]),
                                input_weight=float((ends[j, i, k, 1] - ends[j, i, k, 0]) / 2),
                                input_bias=float((ends[j, i, k, 1] + ends[j, i, k, 0]) / 2),
                                control_voltages={str(self.electrodes[c]): float(ctrl[j, i, k, c])
                                                  for c in range(self.n_el) if c != d},
                                output_scale=0.0 if pruned else float(L.scale[j, i, k]), pruned=pruned))
        return dict(layers=self.layers_dims, edge_size=self.edge_size, output_mode=self.output_mode,
                    input_mapping=dict(type=self.input_mapping, groups_per_edge=self.layers[0].n_groups,
                                       note='V_in = input_bias + input_weight * u'),
                    electrodes=self.electrodes, voltage_ranges=np.c_[self.v_lo.cpu().numpy(), self.v_hi.cpu().numpy()].tolist(),
                    input_normalization=dict(x_min=self.x_min.tolist(), x_max=self.x_max.tolist(),
                                             note='u = 2 (x - x_min) / (x_max - x_min) - 1, clamped to [-1, 1]'),
                    hidden_inputs='previous layer output, clamped to [-1, 1]',
                    output_affine=dict(scale=self.out_scale.tolist(), bias=self.out_bias.tolist()),
                    devices=[dict(label=lab, surrogate=sp, voltage_ranges=np.c_[self.dev_lo[d].cpu().numpy(),
                                                                                  self.dev_hi[d].cpu().numpy()].tolist())
                             for d, (lab, sp) in enumerate(zip(self.device_labels, self.device_surrogates))],
                    rnpus=rnpus)
