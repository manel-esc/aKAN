"""
Figure: the aKAN as a KAN diagram, with the measured nonlinearity of every RNPU from a hardware inference run.

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Panels (panels in the config):
  'edge'  one panel per edge (default): the measured edge function phi(u) = sum over the edge's RNPUs of scale * I,
          against the KAN input u of the edge (edge_content 'sum'), or the scaled current of every RNPU of the edge
          on top of each other in shades of blue (edge_content 'overlay')
  'rnpu'  one panel per RNPU, the RNPUs of an edge side by side (quantity below)
  'both'  every edge as a grey frame holding its RNPU panels side by side (quantity below), with the edge function
          (edge_content, normally 'sum') in a panel beside the frame. One line from the node to the bottom centre of
          the frame, split inside the frame by a T into one vertical line per RNPU panel; above the panels the lines
          join at a summing bubble (+) and one line leaves the top centre of the frame to the next node. The hidden
          and output nodes are drawn as summing bubbles (+) too (node_style), since they add their edges up.

Layout: the layers from bottom (inputs) to top (outputs), nodes as black dots. Above every node, centred on it, the
group of its outgoing edges to all nodes of the next layer: one small panel per RNPU (the RNPUs of an edge side by
side). Black lines: node -> each of its RNPU panels -> the node of the next layer. Every panel shows the
measured points of that RNPU (blue) and, optionally, the surrogate prediction at the same voltages (grey line).
No text, ticks or labels: the plot only.

Data: hardware_results.npz of akan/akan_hardware_inference.py (per RNPU: input voltage, measured current, KAN input u,
contribution to the node, surrogate current), or rnpu_outputs*.npz of akan/train_akan.py (simulation, at the training
points; with sparsity also rnpu_outputs_trained.npz and rnpu_outputs_sparse.npz = before pruning).

Pruned / weak edges (sparsity in train_akan.py):
  pruned: compact  redraw the network without the pruned edges and dead nodes (e.g. [2, 3, 3, 1] -> [2, 1, 1, 1])
          hide     same positions as the full network, pruned edges left out
          fade     pruned edges drawn faint (alpha_min)
          show     everything as it is
  importance_alpha: every edge (panels, lines, frame) and node drawn with an opacity that follows its importance =
          swing of the edge function (std over the points) / the largest in its layer: alpha_min + (1 - alpha_min) x
          that ratio (^ importance_gamma); shows which edges a sparsity phase is fading out before they are pruned.

  quantity (panels 'rnpu'):
  quantity 'current'       measured current I_x vs the applied input voltage (the physical nonlinearity)
  quantity 'contribution'  scale * I (the current used by the KAN, after gain correction / relative_0V) vs the KAN
                           input u of that edge (the edge function phi(u) in the KAN's own units)

Saved in results/figures/kan_diagram/<date_time>/: kan_diagram.png / .pdf / .svg, config.yaml.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from common.config import save_config
from common.reporting import load_yaml, find_config, make_out_dir

CONFIG_PATH = 'configs/plot_kan_diagram_config.yaml'


def from_rnpu_outputs(z):
    """rnpu_outputs.npz of train_akan.py (simulation) in the layout of hardware_results.npz (at the dataset points)."""
    u = z['point_u_in']
    va, vb = z['rnpu_v_at_u_minus1'][:, None], z['rnpu_v_at_u_plus1'][:, None]
    return dict(rnpu_layer=z['rnpu_layer'], rnpu_output=z['rnpu_output'], rnpu_input=z['rnpu_input'],
                rnpu_index=z['rnpu_index'], rnpu_scale=z['rnpu_scale'], u_in=u, v_in=va + (vb - va) * (u + 1) / 2,
                I_x=z['point_current'], contribution=z['point_contribution'])


def load_hardware(path):
    if os.path.isdir(path):
        hp = os.path.join(path, 'hardware_results.npz')
        path = hp if os.path.isfile(hp) else os.path.join(path, 'rnpu_outputs.npz')
    z = np.load(path, allow_pickle=False)
    if 'point_u_in' in z:
        return from_rnpu_outputs(z)
    d = z
    need = ['rnpu_layer', 'rnpu_output', 'rnpu_input', 'rnpu_index', 'v_in', 'I_x', 'u_in', 'contribution']
    miss = [k for k in need if k not in d]
    if miss:
        raise SystemExit(f"{path}: missing {miss} (needs hardware_results.npz of akan_hardware_inference.py)")
    return {k: d[k] for k in d}


def rnpu_curves(d, quantity, points, sort=True):
    """Per RNPU: (layer, out, in, k, x, y, y_sim or None), points sorted by x."""
    n_pts = d['I_x'].shape[1]
    cal = d['point_is_calibration'].astype(bool) if 'point_is_calibration' in d and \
        len(d['point_is_calibration']) == n_pts else np.zeros(n_pts, bool)
    keep = ~cal if points == 'evaluation' else np.ones(n_pts, bool)
    out = []
    for r in range(len(d['rnpu_layer'])):
        if quantity == 'current':
            x, y = d['v_in'][r], d['I_x'][r]
            ys = d['I_surrogate'][r] if 'I_surrogate' in d else None
        else:
            x, y = d['u_in'][r], d['contribution'][r]
            ys = None
            if 'I_surrogate' in d and 'rnpu_scale' in d:
                # surrogate in the same units (absolute mode; with relative_0V the 0 V surrogate current is subtracted)
                I0 = d['I0_surrogate'][r] if 'I0_surrogate' in d and d['I0_surrogate'].size else 0.0
                rel = not np.allclose(d['I_used'][r], d['I_x'][r]) if 'I_used' in d else False
                ys = d['rnpu_scale'][r] * (d['I_surrogate'][r] - (I0 if rel else 0.0))
        x, y = x[keep], y[keep]
        ys = ys[keep] if ys is not None else None
        if sort:
            o = np.argsort(x)
            x, y, ys = x[o], y[o], (ys[o] if ys is not None else None)
        out.append((int(d['rnpu_layer'][r]), int(d['rnpu_output'][r]), int(d['rnpu_input'][r]),
                    int(d['rnpu_index'][r]), x, y, ys))
    return out


def edge_curves(d, points, content):
    """Per edge: (layer, out, in, 0, x, y, y_sim or None) with x = the KAN input u of the edge and
    content 'sum': y = phi(u) = sum over the edge's RNPUs of scale * I (what the edge adds to its node);
    content 'overlay': y = list of scale * I of every RNPU of the edge (drawn on top of each other)."""
    per = rnpu_curves(d, 'contribution', points, sort=False)
    edges = {}
    for c in per:
        edges.setdefault((c[0], c[1], c[2]), []).append(c)
    out = []
    for (l, j, i), cc in edges.items():
        cc.sort(key=lambda c: c[3])
        x = cc[0][4]                                              # all RNPUs of an edge see the same u
        o = np.argsort(x)
        sims = [c[6] for c in cc]
        if content == 'overlay':
            y = [c[5][o] for c in cc]
            ys = [s[o] for s in sims] if all(s is not None for s in sims) else None
        else:
            y = np.sum([c[5] for c in cc], 0)[o]
            ys = np.sum(sims, 0)[o] if all(s is not None for s in sims) else None
        out.append((l, j, i, 0, x[o], y, ys))
    return out


def edge_stats(d):
    """Per edge (layer, out, in): swing = std over the points of the edge function (sum of its RNPUs'
    contributions) and pruned = every output scale of its RNPUs is 0."""
    st = {}
    for r in range(len(d['rnpu_layer'])):
        key = (int(d['rnpu_layer'][r]), int(d['rnpu_output'][r]), int(d['rnpu_input'][r]))
        e = st.setdefault(key, dict(phi=0.0, scales=[]))
        e['phi'] = e['phi'] + d['contribution'][r]
        e['scales'].append(float(d['rnpu_scale'][r]) if 'rnpu_scale' in d else 1.0)
    return {k: dict(swing=float(np.std(v['phi'])), pruned=all(sc == 0 for sc in v['scales'])) for k, v in st.items()}


def compact(d, stats):
    """d without the RNPUs of pruned edges and of dead hidden nodes, node indices renumbered per layer."""
    alive = {k for k, v in stats.items() if not v['pruned']}
    n_layers = max(k[0] for k in stats) + 1
    changed = True
    while changed:                                            # hidden node = output of layer l = input of layer l+1
        changed = False
        for l in range(n_layers - 1):
            outs = {k[1] for k in alive if k[0] == l}
            ins = {k[2] for k in alive if k[0] == l + 1}
            dead = [k for k in alive if (k[0] == l and k[1] not in ins) or (k[0] == l + 1 and k[2] not in outs)]
            if dead:
                alive -= set(dead)
                changed = True
    remap = {}                                                # (hidden layer l+1, old) -> new
    for l in range(n_layers - 1):
        for new, old in enumerate(sorted({k[1] for k in alive if k[0] == l})):
            remap[(l + 1, old)] = new
    rows = [r for r in range(len(d['rnpu_layer'])) if (int(d['rnpu_layer'][r]), int(d['rnpu_output'][r]),
                                                       int(d['rnpu_input'][r])) in alive]
    n_r = len(d['rnpu_layer'])
    out = {k: (v[rows] if hasattr(v, 'shape') and v.ndim >= 1 and len(v) == n_r else v) for k, v in d.items()}
    L = out['rnpu_layer']
    out['rnpu_output'] = np.array([remap.get((int(l) + 1, int(j)), int(j)) if l < n_layers - 1 else int(j)
                                   for l, j in zip(L, out['rnpu_output'])])
    out['rnpu_input'] = np.array([remap.get((int(l), int(i)), int(i)) if l > 0 else int(i)
                                  for l, i in zip(L, out['rnpu_input'])])
    return out


def edge_alphas(stats, cfg):
    """Opacity per edge (0 = not drawn) from the pruned / importance_alpha settings."""
    mode = str(cfg.get('pruned', 'compact'))
    a_min = float(cfg.get('alpha_min', 0.12))
    gamma = float(cfg.get('importance_gamma', 1.0))
    imp = bool(cfg.get('importance_alpha', False))
    mx = {}
    for (l, j, i), v in stats.items():
        if not v['pruned']:
            mx[l] = max(mx.get(l, 0.0), v['swing'])
    out = {}
    for (l, j, i), v in stats.items():
        if v['pruned']:
            out[(l, j, i)] = 0.0 if mode == 'hide' else (a_min if mode == 'fade' or imp else 1.0)
        elif imp:
            out[(l, j, i)] = a_min + (1 - a_min) * (v['swing'] / mx[l] if mx.get(l) else 1.0) ** gamma
        else:
            out[(l, j, i)] = 1.0
    return out


def node_alphas(alphas, n_layers):
    """A node is as visible as its most visible edge (inputs and outputs always fully)."""
    na = {}
    for (l, j, i), a in alphas.items():
        if l > 0:
            na[(l, i)] = max(na.get((l, i), 0.0), a)
        if l < n_layers - 1:
            na[(l + 1, j)] = max(na.get((l + 1, j), 0.0), a)
    return na


def prepare(d, cfg):
    """Apply the pruned setting: returns the data to draw and the opacity per edge and per node."""
    stats = edge_stats(d)
    if str(cfg.get('pruned', 'compact')) == 'compact' and any(v['pruned'] for v in stats.values()):
        d = compact(d, stats)
        stats = edge_stats(d)
    alphas = edge_alphas(stats, cfg)
    n_layers = max(k[0] for k in stats) + 1
    return d, alphas, node_alphas(alphas, n_layers)


def draw_panel(fig, rect, c, cfg, matplotlib, alpha=1.0):
    """One curve panel at rect = [left, bottom, width, height] (figure fractions); c = a curve tuple or None."""
    blue = cfg.get('color', '#1f5fbf')
    pa = fig.add_axes(rect)
    pa.set_facecolor(cfg.get('panel_color', 'white'))
    if c is not None:
        xs, ys, ysim = c[4], c[5], c[6]
        Y = ys if isinstance(ys, list) else [ys]
        S = (ysim if isinstance(ysim, list) else [ysim]) if ysim is not None else []
        if cfg.get('show_simulation', False):
            for q in S:
                pa.plot(xs, q, '-', color='0.55', lw=0.7, zorder=1, alpha=alpha)
        shades = [blue] if len(Y) == 1 else [matplotlib.colors.to_hex(v) for v in np.linspace(
            np.array(matplotlib.colors.to_rgb(blue)), np.array([0.62, 0.78, 0.97]), len(Y))]
        for q, col in zip(Y, shades):
            pa.plot(xs, q, '.', color=col, ms=float(cfg.get('marker_size', 1.5)), zorder=2,
                    alpha=float(cfg.get('alpha', 0.8)) * alpha, rasterized=True)
        allv = np.concatenate(Y)
        pad = 0.08 * (np.ptp(allv) or 1.0)
        pa.set_ylim(allv.min() - pad, allv.max() + pad)
        if np.ptp(xs) > 0:                                        # (a dead node feeds a constant input)
            pa.set_xlim(xs.min(), xs.max())
    pa.set_xticks([])
    pa.set_yticks([])
    for sp in pa.spines.values():
        sp.set_linewidth(float(cfg.get('frame_width', 0.6)))
        sp.set_color((0, 0, 0, alpha))
    return pa


def plus_bubble(ax, x, y, r, lw, zorder=4, alpha=1.0):
    """A summing junction: white circle with a black rim and a plus sign (radius r in inches)."""
    from matplotlib.patches import Circle
    ax.add_patch(Circle((x, y), r, facecolor='white', edgecolor=(0, 0, 0, alpha), lw=lw, zorder=zorder))
    a = 0.55 * r
    ax.plot([x - a, x + a], [y, y], color='k', lw=lw, zorder=zorder + 1, solid_capstyle='butt', alpha=alpha)
    ax.plot([x, x], [y - a, y + a], color='k', lw=lw, zorder=zorder + 1, solid_capstyle='butt', alpha=alpha)


def main_both(cfg, d, plt, matplotlib):
    """panels 'both': a frame per edge with its RNPU panels, the edge function beside it, T split and + join."""
    from matplotlib.patches import Rectangle
    d, alphas, nalphas = prepare(d, cfg)
    rn = rnpu_curves(d, cfg.get('quantity', 'contribution'), cfg.get('points', 'all'))
    ed = edge_curves(d, cfg.get('points', 'all'), cfg.get('edge_content', 'sum'))
    rn_by = {(c[0], c[1], c[2], c[3]): c for c in rn}
    ed_by = {(c[0], c[1], c[2]): c for c in ed}
    n_layers = max(c[0] for c in rn) + 1
    width = [max(c[2] for c in rn if c[0] == 0) + 1] + \
            [max(c[1] for c in rn if c[0] == l) + 1 for l in range(n_layers)]
    E = max(c[3] for c in rn) + 1

    pw, ph = float(cfg.get('panel_width_in', 0.45)), float(cfg.get('panel_height_in', 0.38))
    epw = float(cfg.get('edge_panel_width_in') or pw)
    eph = float(cfg.get('edge_panel_height_in') or ph)
    gap_k, gap_e = float(cfg.get('gap_rnpu_in', 0.04)), float(cfg.get('gap_edge_in', 0.14))
    gap_g = float(cfg.get('gap_group_in', 0.35))
    gap_side = float(cfg.get('edge_panel_gap_in', 0.06))         # frame <-> edge-function panel
    node_gap = float(cfg.get('node_to_panel_in', 0.35))
    fpad = float(cfg.get('frame_pad_in', 0.06))                  # frame margin left / right of the panels
    fbot = float(cfg.get('frame_bottom_in', 0.12))               # room for the T below the panels
    ftop = float(cfg.get('frame_top_in', 0.16))                  # room for the + junction above the panels
    side = cfg.get('edge_panel_side', 'outer')                   # outer | left | right | none
    valign = cfg.get('edge_panel_valign', 'panels')              # panels | top
    show_side = side != 'none'
    sw = (epw + gap_side) if show_side else 0.0
    fw = 2 * fpad + E * pw + (E - 1) * gap_k
    fh = fbot + ph + ftop
    extra_top = eph / 2 if (show_side and valign == 'top') else 0.0
    margin = 0.15

    rows = []                     # per layer: {(i, j): dict(frame_x, side)} and the row width
    for l in range(n_layers):
        n_in, n_out = width[l], width[l + 1]
        T = n_in * n_out
        place, x, t = {}, 0.0, 0
        for i in range(n_in):
            for j in range(n_out):
                sd = (('left' if t < T / 2 else 'right') if side == 'outer' else side) if show_side else 'none'
                if sd == 'left':
                    place[(i, j)] = dict(fx=x + sw, side='left', px=x)
                else:
                    place[(i, j)] = dict(fx=x, side=sd, px=x + fw + gap_side)
                x += fw + sw + (gap_e if j < n_out - 1 else 0.0)
                t += 1
            x += gap_g if i < n_in - 1 else 0.0
        rows.append((place, x))
    W = max(t for _, t in rows) + 2 * margin
    layer_h = fh + 2 * node_gap + extra_top
    H = n_layers * layer_h + 2 * margin
    for place, total in rows:
        off = (W - total) / 2
        for v in place.values():
            v['fx'] += off
            v['px'] += off
    nodes_x = []
    for l in range(n_layers):
        place = rows[l][0]
        nodes_x.append([np.mean([place[(i, j)]['fx'] + fw / 2 for j in range(width[l + 1])])
                        for i in range(width[l])])
    place = rows[-1][0]
    nodes_x.append([np.mean([place[(i, j)]['fx'] + fw / 2 for i in range(width[-2])]) for j in range(width[-1])])
    node_y = [margin + l * layer_h for l in range(n_layers + 1)]

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    lw = float(cfg.get('line_width', 0.8))
    rb = float(cfg.get('sum_bubble_in', 0.045))
    rn_node = float(cfg.get('node_bubble_in', 0.065))
    node_style = cfg.get('node_style', 'plus')                   # plus | dot (hidden and output nodes)
    single = bool(cfg.get('sum_bubble_single', False))          # + junction also for an edge with one RNPU
    kw = dict(color='k', lw=lw, solid_capstyle='round', zorder=2)
    for l, (place, _) in enumerate(rows):
        fb = node_y[l] + node_gap                                 # frame bottom
        pb, pt, ft = fb + fbot, fb + fbot + ph, fb + fh           # panels bottom / top, frame top
        ys, yj = fb + fbot / 2, pt + ftop / 2                     # T split level, + junction level
        for (i, j), v in place.items():
            ea = alphas.get((l, j, i), 1.0)
            if ea <= 0:
                continue                                          # pruned edge, hidden
            kw = dict(color='k', lw=lw, solid_capstyle='round', zorder=2, alpha=ea)
            fx = v['fx']
            cx = fx + fw / 2
            ax.add_patch(Rectangle((fx, fb), fw, fh, facecolor=cfg.get('frame_color', '#d4d4d4'),
                                   edgecolor=cfg.get('frame_edge_color', '#8c8c8c'),
                                   lw=float(cfg.get('frame_line_width', 0.6)), zorder=1, alpha=ea))
            pcx = [fx + fpad + k * (pw + gap_k) + pw / 2 for k in range(E)]
            # in: node -> frame bottom centre -> T -> every panel
            ax.plot([nodes_x[l][i], cx], [node_y[l], fb], **kw)
            if E == 1:
                ax.plot([cx, cx], [fb, pb], **kw)
            else:
                ax.plot([cx, cx], [fb, ys], **kw)
                ax.plot([pcx[0], pcx[-1]], [ys, ys], **kw)
                for x in pcx:
                    ax.plot([x, x], [ys, pb], **kw)
            # out: every panel -> + junction -> frame top centre -> next node
            if E == 1 and not single:
                ax.plot([cx, cx], [pt, ft], **kw)
            else:
                for x in pcx:
                    ax.plot([x, x], [pt, yj], **kw)
                if E > 1:
                    ax.plot([pcx[0], pcx[-1]], [yj, yj], **kw)
                ax.plot([cx, cx], [yj, ft], **kw)
                plus_bubble(ax, cx, yj, rb, lw, alpha=ea)
            ax.plot([cx, nodes_x[l + 1][j]], [ft, node_y[l + 1]], **kw)
            for k, x in enumerate(pcx):
                draw_panel(fig, [(x - pw / 2) / W, pb / H, pw / W, ph / H], rn_by.get((l, j, i, k)), cfg, matplotlib,
                           alpha=ea)
            if v['side'] != 'none':
                py = (pb + pt) / 2 - eph / 2 if valign == 'panels' else ft - eph / 2
                draw_panel(fig, [v['px'] / W, py / H, epw / W, eph / H], ed_by.get((l, j, i)), cfg, matplotlib,
                           alpha=ea)
    ms = float(cfg.get('node_size', 5.0))
    for l in range(n_layers + 1):
        for n_, x in enumerate(nodes_x[l]):
            na = 1.0 if l in (0, n_layers) else nalphas.get((l, n_), 1.0)
            if na <= 0:
                continue
            if l > 0 and node_style == 'plus':
                plus_bubble(ax, x, node_y[l], rn_node, lw, zorder=5, alpha=na)
            else:
                ax.plot(x, node_y[l], 'o', color='k', ms=ms, zorder=5, alpha=na)
    return fig, width, E


def main(config_path=CONFIG_PATH):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg = load_yaml(find_config(config_path, __file__))
    d = load_hardware(cfg['hardware_results'])
    if cfg.get('panels', 'edge') == 'both':
        fig, width, E = main_both(cfg, d, plt, matplotlib)
        out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'figures', 'kan_diagram'))
        save_config(cfg, out)
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(os.path.join(out, f'kan_diagram.{ext}'), dpi=300,
                        transparent=bool(cfg.get('transparent', False)))
        plt.close(fig)
        print(f"KAN {width}, {E} RNPU(s) per edge, edge frames with RNPU panels and the edge function. "
              f"Saved {out}/kan_diagram.png / .pdf / .svg")
        return out
    d, alphas, nalphas = prepare(d, cfg)
    per_edge = cfg.get('panels', 'edge') == 'edge'
    if per_edge:
        curves = edge_curves(d, cfg.get('points', 'all'), cfg.get('edge_content', 'sum'))
    else:
        curves = rnpu_curves(d, cfg.get('quantity', 'current'), cfg.get('points', 'all'))
    n_layers = max(c[0] for c in curves) + 1
    width = [max(c[2] for c in curves if c[0] == 0) + 1] + \
            [max(c[1] for c in curves if c[0] == l) + 1 for l in range(n_layers)]      # nodes per layer
    E = max(c[3] for c in curves) + 1                             # panels per edge (1 with panels: edge)
    E_rnpu = int(max(d['rnpu_index'])) + 1

    # geometry (inches). Between layer l and l+1: one group of panels per node i of layer l (its edges to all
    # nodes of layer l+1, the RNPUs of an edge side by side), and node i sits centred below its group. The nodes of
    # the last layer sit above the mean position of their incoming panels.
    pw, ph = float(cfg.get('panel_width_in', 0.45)), float(cfg.get('panel_height_in', 0.38))
    gap_k, gap_e = float(cfg.get('gap_rnpu_in', 0.04)), float(cfg.get('gap_edge_in', 0.14))
    gap_g = float(cfg.get('gap_group_in', 0.35))                 # between the groups of two nodes
    node_gap = float(cfg.get('node_to_panel_in', 0.35))           # vertical distance node row <-> panel row
    margin = 0.15
    rows = []                                                     # per layer: {(i, j, k): x of the panel's left edge}
    for l in range(n_layers):
        n_in, n_out = width[l], width[l + 1]
        gw = n_out * E * pw + n_out * (E - 1) * gap_k + (n_out - 1) * gap_e
        total = n_in * gw + (n_in - 1) * gap_g
        pos, x = {}, -total / 2
        for i in range(n_in):
            xi = x
            for j in range(n_out):
                for k in range(E):
                    pos[(i, j, k)] = xi
                    xi += pw + (gap_k if k < E - 1 else gap_e)
            x += gw + gap_g
        rows.append((pos, total))
    W = max(t for _, t in rows) + 2 * margin
    H = n_layers * (ph + 2 * node_gap) + 2 * margin
    for pos, _ in rows:                                           # to figure coordinates (centred)
        for key in pos:
            pos[key] += W / 2
    nodes_x = []
    for l in range(n_layers):
        pos = rows[l][0]
        nodes_x.append([np.mean([pos[(i, j, k)] + pw / 2 for j in range(width[l + 1]) for k in range(E)])
                        for i in range(width[l])])
    pos = rows[-1][0]
    nodes_x.append([np.mean([pos[(i, j, k)] + pw / 2 for i in range(width[-2]) for k in range(E)])
                    for j in range(width[-1])])
    node_y = [margin + l * (ph + 2 * node_gap) for l in range(n_layers + 1)]

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    lw = float(cfg.get('line_width', 0.8))
    by_key = {(c[0], c[1], c[2], c[3]): c for c in curves}
    for l, (pos, _) in enumerate(rows):
        y_bot = node_y[l] + node_gap
        y_top = y_bot + ph
        for (i, j, k), x in pos.items():
            ea = alphas.get((l, j, i), 1.0)
            if ea <= 0:
                continue                                          # pruned edge, hidden
            cx = x + pw / 2
            ax.plot([nodes_x[l][i], cx], [node_y[l], y_bot], color='k', lw=lw, zorder=1, solid_capstyle='round',
                    alpha=ea)
            ax.plot([cx, nodes_x[l + 1][j]], [y_top, node_y[l + 1]], color='k', lw=lw, zorder=1,
                    solid_capstyle='round', alpha=ea)
            draw_panel(fig, [x / W, y_bot / H, pw / W, ph / H], by_key.get((l, j, i, k)), cfg, matplotlib, alpha=ea)
    ms = float(cfg.get('node_size', 5.0))
    for l in range(n_layers + 1):
        for n_, x in enumerate(nodes_x[l]):
            na = 1.0 if l in (0, n_layers) else nalphas.get((l, n_), 1.0)
            if na > 0:
                ax.plot(x, node_y[l], 'o', color='k', ms=ms, zorder=3, alpha=na)

    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'figures', 'kan_diagram'))
    save_config(cfg, out)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(out, f'kan_diagram.{ext}'), dpi=300, transparent=bool(cfg.get('transparent', False)))
    plt.close(fig)
    print(f"KAN {width}, {E_rnpu} RNPU(s) per edge, one panel per {'edge' if per_edge else 'RNPU'}. Saved {out}/kan_diagram.png / .pdf / .svg")
    return out


if __name__ == '__main__':
    main(CONFIG_PATH)
