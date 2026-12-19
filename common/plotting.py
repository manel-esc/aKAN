"""
Shared plot style for the 2-D classification tasks (moons, spirals, hex_lattice, star, ...).

Background: the network's class probability on a fine grid, blue for class 0 and orange for class 1, fading to a pale
cream at the decision boundary (p = 0.5). Points: filled circles in the class colour with a black edge.
More than two classes: the class colours mixed by the softmax probabilities and faded by the confidence.
"""
import numpy as np

CLASS_COLORS = ['#3b4cdf', '#ff5a1a', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22']
BG_STOPS = ['#a7b2f2', '#d4d9f8', '#fff6dc', '#f9d2b6', '#f2a57a']     # class 0 ... boundary ... class 1
BOUNDARY = np.array([1.0, 0.965, 0.863])                               # the cream at p = 0.5


def background_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('akan_bg', list(zip([0, 0.3, 0.5, 0.7, 1], BG_STOPS)))


def grid_for(X, n=200, margin=0.05):
    """Grid over the data range plus a small margin: (g0, g1, points (n*n, 2) float32)."""
    lo, hi = X.min(0), X.max(0)
    pad = margin * (hi - lo)
    g0 = np.linspace(lo[0] - pad[0], hi[0] + pad[0], n)
    g1 = np.linspace(lo[1] - pad[1], hi[1] + pad[1], n)
    return g0, g1, np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2).astype(np.float32)


def probabilities(out):
    """Network output (N, 1) logit or (N, K) scores -> class probabilities (N, K)."""
    out = np.asarray(out, float)
    if out.shape[1] == 1:
        p1 = 1 / (1 + np.exp(-np.clip(out[:, 0], -60, 60)))
        return np.c_[1 - p1, p1]
    e = np.exp(out - out.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def decision_panel(ax, out_grid, g0, g1, X, y, point_size=26, edge_width=0.7):
    """Draw the probability background (out_grid: network output on the grid) and the points X, y."""
    from matplotlib.colors import to_rgb
    P = probabilities(out_grid)
    n0, n1 = len(g0), len(g1)
    ext = [g0[0], g0[-1], g1[0], g1[-1]]
    if P.shape[1] == 2:
        ax.imshow(P[:, 1].reshape(n1, n0), origin='lower', extent=ext, aspect='auto', cmap=background_cmap(),
                  vmin=0, vmax=1, interpolation='bilinear', zorder=0)
    else:
        K = P.shape[1]
        C = np.array([to_rgb(CLASS_COLORS[k % len(CLASS_COLORS)]) for k in range(K)])
        pale = 0.45 * C + 0.55                                         # pale class colours, like the binary case
        conf = (P.max(1) - 1 / K) / (1 - 1 / K)                        # 0 at a tie, 1 when certain
        rgb = (P @ pale) * conf[:, None] + BOUNDARY * (1 - conf[:, None])
        ax.imshow(rgb.reshape(n1, n0, 3), origin='lower', extent=ext, aspect='auto', interpolation='bilinear',
                  zorder=0)
    y = np.asarray(y).astype(int)
    for c in np.unique(y):
        k = y == c
        ax.scatter(X[k, 0], X[k, 1], s=point_size, color=CLASS_COLORS[c % len(CLASS_COLORS)], edgecolors='k',
                   linewidths=edge_width, zorder=2)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_box_aspect(1)                       # the plot box itself is square, whatever the tick labels need
    ax.set_box_aspect(1)          # the plot box itself is exactly square, whatever the tick labels take


def save_decision_figure(path_prefix, out_grid, g0, g1, X, y, size_in=3.0):
    """Standalone panel (for papers) with an exactly square plot box: <prefix>.png and .pdf. The figure is a bit
    wider than tall, so the y tick labels do not take width from the box."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(size_in * 1.08, size_in))
    decision_panel(ax, out_grid, g0, g1, X, y, point_size=18, edge_width=0.6)
    for s in ax.spines.values():
        s.set_linewidth(1.2)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path_prefix + '.png', dpi=300)
    fig.savefig(path_prefix + '.pdf', dpi=300)
    plt.close(fig)


def plot_edge_functions(path_prefix, curves, input_names=None, x_min=None, x_max=None, max_out=16, label='Spline KAN'):
    """Learned edge functions, one figure per layer: rows = output nodes j, columns = input nodes i.

    curves: list per layer of dict(x (n, in), phi (n, out, in), importance (out, in), x_data (N, in)).
    Layer 0 is drawn in the original input units when x_min / x_max are given (u = 2 (x - x_min)/(x_max - x_min) - 1).
    The line width and the panel title show the edge importance (mean |phi| over the training data), relative to the
    most important edge of the layer. Shaded: the 5-95 % range of the training data. Saves <prefix>_layer<l>.png and
    one <prefix>.npz with all curves.
    """
    import matplotlib.pyplot as plt
    files, arrays = [], {}
    for l, c in enumerate(curves):
        x, phi, imp, xd = c['x'], c['phi'], c['importance'], c['x_data']
        n_out, n_in = imp.shape
        rows = list(np.argsort(-imp.sum(1))[:max_out]) if n_out > max_out else list(range(n_out))
        orig = l == 0 and x_min is not None
        if orig:
            lo, hi = np.asarray(x_min, float), np.asarray(x_max, float)
            x = lo + (x + 1) / 2 * (hi - lo)
            xd = lo + (xd + 1) / 2 * (hi - lo)
        rel = imp / max(imp.max(), 1e-12)
        fig, axs = plt.subplots(len(rows), n_in, figsize=(1.7 * n_in + 0.4, 1.35 * len(rows) + 0.5), squeeze=False)
        for r, j in enumerate(rows):
            for i in range(n_in):
                a = axs[r, i]
                q = np.percentile(xd[:, i], [5, 95])
                a.axvspan(q[0], q[1], color='0.92', lw=0, zorder=0)
                a.plot(x[:, i], phi[:, j, i], color='k', lw=0.5 + 2.0 * rel[j, i], alpha=0.35 + 0.65 * rel[j, i])
                a.set_title(f'{i}→{j}   {rel[j, i]:.2f}', fontsize=6, pad=2)
                a.tick_params(labelsize=5, length=2, pad=1)
                if r == len(rows) - 1:
                    nm = (input_names[i] if (l == 0 and input_names and i < len(input_names)) else f'node {i}')
                    a.set_xlabel(nm if orig or l > 0 else f'{nm} (scaled)', fontsize=6)
            axs[r, 0].set_ylabel(f'φ → node {j}', fontsize=6)
        fig.suptitle(f'{label}, layer {l}: edge functions (title: input→output, relative importance)', fontsize=8)
        fig.tight_layout()
        f = f'{path_prefix}_layer{l}.png'
        fig.savefig(f, dpi=200)
        plt.close(fig)
        files.append(f)
        arrays.update({f'layer{l}_x': x, f'layer{l}_phi': phi, f'layer{l}_importance': imp})
    np.savez_compressed(path_prefix + '.npz', n_layers=len(curves),
                        input_names=np.array(input_names or [], dtype=str), **arrays)
    return files


def save_training_figure(path_prefix, model, X, y, tr, te, task, hist, dev, label, noise_label=None,
                         class_histogram=True):
    """<path_prefix>_training.png: loss curve and the task (1-D regression: fit; regression: parity; 2-D
    classification: decision map, also saved as <path_prefix>_decision; otherwise, with class_histogram, the output
    distribution per class). noise_label: also the 1-D fit with noise=True, under this label."""
    import torch
    import matplotlib.pyplot as plt
    model.eval()
    h = np.array(hist)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].semilogy(h[:, 0], h[:, 1])
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('training loss'); ax[0].set_title('Loss')
    with torch.no_grad():
        if task == 'regression' and X.shape[1] == 1:
            xs = np.linspace(X[:, 0].min(), X[:, 0].max(), 400, dtype=np.float32)[:, None]
            p = model(torch.tensor(xs, device=dev))[:, 0].cpu().numpy()
            ax[1].plot(X[tr, 0], y[tr], '.', ms=2, color='0.7', label='train data')
            if noise_label:
                pn = model(torch.tensor(xs, device=dev), noise=True)[:, 0].cpu().numpy()
                ax[1].plot(xs[:, 0], pn, '-', lw=0.6, color='C1', alpha=0.7, label=noise_label)
            ax[1].plot(xs[:, 0], p, 'C0-', label=label)
            ax[1].set_xlabel('x'); ax[1].set_ylabel('y'); ax[1].legend()
        elif task == 'regression':
            p = model(torch.tensor(X, device=dev))[:, 0].cpu().numpy()
            ax[1].plot(y[tr], p[tr], '.', ms=2, color='0.7', label='train')
            ax[1].plot(y[te], p[te], '.', ms=3, color='C3', label='test')
            ax[1].plot([y.min(), y.max()], [y.min(), y.max()], 'k-', lw=0.8)
            ax[1].set_xlabel('target'); ax[1].set_ylabel(label + ' output'); ax[1].legend()
        elif X.shape[1] == 2:
            g0, g1, G = grid_for(X)
            og = np.concatenate([model(torch.tensor(G[s:s + 8192], device=dev)).cpu().numpy()
                                 for s in range(0, len(G), 8192)])
            decision_panel(ax[1], og, g0, g1, X[te], y[te])
            ax[1].set_title('Class probability (test points)')
            save_decision_figure(path_prefix + '_decision', og, g0, g1, X[te], y[te])
        elif class_histogram:
            s = model(torch.tensor(X[te], device=dev)).cpu().numpy()
            s = s[:, 0] if s.shape[1] == 1 else s.max(1)
            for c in np.unique(y[te]):
                ax[1].hist(s[y[te] == c], bins=60, alpha=0.5, label=f'class {c}')
            ax[1].set_xlabel(label + ' output (test)'); ax[1].legend()
            ax[1].set_title('Output distribution per class')
    ax[1].set_title(ax[1].get_title() or 'Result')
    fig.tight_layout()
    fig.savefig(path_prefix + '_training.png', dpi=120)
    plt.close(fig)
