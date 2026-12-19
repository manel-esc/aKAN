"""
Figure: measured noise of the RNPU, standard deviation vs mean current of repeated readings (or of the single
samples within each reading), for one or several devices, with one noise model fitted to all of them (and optionally
one per device).

Run this file (e.g. the Run button in VS Code); all settings are in the YAML file at CONFIG_PATH.

Every point is one repeat group of the measurements: the same configuration and input value measured several times
in one driver call (n_repeats readings, each the mean over the 5-15 ms window). x = |mean current|, y = std of the
readings. Data: surrogate_data.npz files of the surrogate data collection or transfer_curves.npz files.

  quantity 'absolute'    the readings I_x themselves (the noise the surrogate models: meta['noise_model'])
  quantity 'difference'  the return-to-zero difference I(x) - 0.5 [I(0 V before) + I(0 V after)], x = max(|I_x|, |I_0V|)
  quantity 'single_sample'  every reading on its own: x = |mean of its samples|, y = std of the n_samples single
                         samples within its read window (e.g. 500 samples at 50 kS/s in 5-15 ms): the noise of ONE
                         sample of the lab readout, from ~1/window up to the readout bandwidth (surrogate_data.npz only).
                         overlay_repeat_model also draws the model of the repeated readings (the 'absolute' fit) of
                         the same files, for comparison; overlay_repeat_points also draws their points (std of the
                         repeated N-sample means), and show_white_line the single-sample fit divided by sqrt(N), i.e.
                         what averaging N samples would leave if the single-sample noise were white
  show_binned            pooled sigma per logarithmic current bin with its 95% bootstrap interval (for the single
                         samples and, with overlay_repeat_points, for the repeated readings): compares the two at
                         equal currents, independent of the scatter of the individual small-sample std's

Model (as in surrogate/surrogate_training.py): sigma = sqrt(sigma_0^2 + (r |mu|)^2), fitted to the variances pooled
in current bins (weighted by degrees of freedom), so that the many small-sample std's do not bias the fit.

Saved in results/figures/noise/<date_time>/: noise.png / .pdf, noise_points.csv, noise_fit.json, config.yaml.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

import numpy as np

from common.config import save_config
from common.reporting import load_yaml, find_config, make_out_dir, _clean
from surrogate.surrogate_training import fit_noise_model

CONFIG_PATH = 'configs/plot_noise_config.yaml'


def single_sample_points(path, exclude_ref=True):
    """(|mean| [nA], std of the samples in the read window [nA], n_samples) of every reading."""
    d = np.load(path, allow_pickle=False)
    for k in ('points_I_x', 'points_std_x', 'points_n_samples'):
        if k not in d.files:
            raise SystemExit(f"{path} has no '{k}' (surrogate_data.npz of surrogate_data_collection.py needed)")
    I, s, n = np.abs(d['points_I_x']), d['points_std_x'], d['points_n_samples']
    ok = np.isfinite(I) & np.isfinite(s) & (s > 0) & (n > 1)
    if exclude_ref and 'points_is_ref' in d.files:
        ok &= ~d['points_is_ref'].astype(bool)
    return np.c_[I[ok], s[ok], n[ok]].astype(float)


def binned_sigma(p, per_decade=2, min_groups=3, conf=0.95, n_boot=2000, seed=0):
    """Pooled sigma per logarithmic current bin, sqrt(sum (n-1) s^2 / sum (n-1)), with a bootstrap confidence
    interval (resampling the points of the bin, so it also holds for non-Gaussian, heavy-tailed scatter).
    Rows: (geometric mean |mu|, sigma, low, high, number of points, degrees of freedom)."""
    rng = np.random.default_rng(seed)
    lo, hi = np.floor(np.log10(p[:, 0].min()) * per_decade), np.ceil(np.log10(p[:, 0].max()) * per_decade)
    edges = 10 ** (np.arange(lo, hi + 1) / per_decade)
    q = 100 * (1 - conf) / 2
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p[:, 0] >= a) & (p[:, 0] < b)
        if m.sum() < min_groups:
            continue
        dof, v = p[m, 2] - 1, p[m, 1] ** 2
        sig = float(np.sqrt(np.sum(dof * v) / dof.sum()))
        k = rng.integers(0, len(v), (n_boot, len(v)))
        boot = np.sqrt(np.sum(dof[k] * v[k], axis=1) / np.sum(dof[k], axis=1))
        out.append((float(np.exp(np.mean(np.log(p[m, 0])))), sig, float(np.percentile(boot, q)),
                    float(np.percentile(boot, 100 - q)), int(m.sum()), float(dof.sum())))
    return np.array(out)


def noise_points(path, quantity, exclude_ref=True):
    """(|mean| [nA], std [nA], n) of every repeat group (n readings) or, for 'single_sample', of every reading
    (n samples) in a measurement file."""
    if quantity == 'single_sample':
        return single_sample_points(path, exclude_ref)
    d = np.load(path, allow_pickle=False)
    if 'noise_kind' not in d.files:
        raise SystemExit(f"{path} has no noise information (no repeated points)")
    k = d['noise_kind'] == 'repeat'
    if quantity == 'absolute':
        return np.c_[d['noise_I'][k], d['noise_sigma_level'][k], d['noise_n'][k]].astype(float)
    return np.c_[d['noise_I_eff'][k], d['noise_sigma'][k], d['noise_n'][k]].astype(float)


def main(config_path=CONFIG_PATH):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg = load_yaml(find_config(config_path, __file__))
    quantity = cfg.get('quantity', 'absolute')
    assert quantity in ('absolute', 'difference', 'single_sample'), \
        "quantity must be absolute, difference or single_sample"
    single = quantity == 'single_sample'
    excl = bool(cfg.get('exclude_reference_points', True))
    devices = cfg['devices']
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'figures', 'noise'))
    save_config(cfg, out)

    data, rep = [], []
    for dv in devices:
        files = dv['files'] if isinstance(dv['files'], (list, tuple)) else [dv['files']]
        pts = np.vstack([noise_points(f, quantity, excl) for f in files])
        pts = pts[(pts[:, 0] > 0) & (pts[:, 1] > 0)]
        data.append((dv.get('label', os.path.basename(os.path.dirname(files[0]))), pts))
        if single and (cfg.get('overlay_repeat_model', False) or cfg.get('overlay_repeat_points', False)):
            rp = np.vstack([noise_points(f, 'absolute') for f in files])
            rep.append(rp[(rp[:, 0] > 0) & (rp[:, 1] > 0)])
    allp = np.vstack([p for _, p in data])
    fit = fit_noise_model(allp, 'fit')
    rfit = fit_noise_model(np.vstack(rep), 'fit') if rep else None
    fits = {lab: fit_noise_model(p, 'fit') for lab, p in data} if cfg.get('per_device_fits', False) else {}

    plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8})
    fig, a = plt.subplots(figsize=(float(cfg.get('width_in', 3.2)), float(cfg.get('height_in', 2.4))))
    colors = cfg.get('colors') or ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
    both = single and cfg.get('overlay_repeat_points', False) and rep
    n_avg = int(np.median(allp[:, 2])) if single else None
    for k, ((lab, p), c) in enumerate(zip(data, colors)):
        if both:                                 # single samples light, repeated readings in the device colour
            a.plot(p[:, 0], p[:, 1], '.', ms=float(cfg.get('marker_size', 2)), alpha=float(cfg.get('alpha', 0.35)),
                   color=cfg.get('single_color', '0.7'), rasterized=True,
                   label='single samples (std within a reading)' if k == 0 else None)
            rp = rep[k]
            a.plot(rp[:, 0], rp[:, 1], 'o', ms=float(cfg.get('repeat_marker_size', 2.5)),
                   alpha=float(cfg.get('repeat_alpha', 0.8)), color=c, mec='none', rasterized=True,
                   label=f'{lab}: repeated readings (std of {n_avg}-sample means)')
        else:
            a.plot(p[:, 0], p[:, 1], '.', ms=float(cfg.get('marker_size', 2)), alpha=float(cfg.get('alpha', 0.35)),
                   color=c, label=lab, rasterized=True)
    lo = np.log10(max(allp[:, 0].min(), 1e-3)) - 0.2
    hi = np.log10(allp[:, 0].max()) + 0.1
    ii = np.logspace(lo, hi, 300)
    if fit and fit.get('type') == 'fit':
        a.plot(ii, np.sqrt(fit['a'] ** 2 + (fit['b'] * ii) ** 2), 'k-', lw=1.4,
               label=('fit, single samples' if both else
                      r'$\sigma=\sqrt{\sigma_0^2+(r|\mu|)^2}$' + (' (single samples)' if single else '')))
    if rfit and rfit.get('type') == 'fit':
        a.plot(ii, np.sqrt(rfit['a'] ** 2 + (rfit['b'] * ii) ** 2), '--', color=colors[0] if both else '0.45',
               lw=1.4 if both else 1.2,
               label=('fit, repeated readings' if both else f'repeated readings (mean of {n_avg} samples)'))
    if single and cfg.get('show_white_line', False) and fit and fit.get('type') == 'fit':
        a.plot(ii, np.sqrt(fit['a'] ** 2 + (fit['b'] * ii) ** 2) / np.sqrt(n_avg), ':', color='k', lw=1.0,
               label=rf'single samples / $\sqrt{{{n_avg}}}$ (if white)')
    for (lab, _), c in zip(data, colors):
        f = fits.get(lab)
        if f and f.get('type') == 'fit':
            a.plot(ii, np.sqrt(f['a'] ** 2 + (f['b'] * ii) ** 2), '--', color=c, lw=1.0)
    bins_out = {}
    if cfg.get('show_binned', False):                # pooled sigma per current bin with confidence interval
        kw = dict(per_decade=float(cfg.get('bins_per_decade', 2)), min_groups=int(cfg.get('min_groups_per_bin', 3)))
        sets = [('single samples' if both else lab, p, 'k' if both else c, 's')
                for (lab, p), c in zip(data, colors)] if not both else [('single samples', allp, 'k', 's')]
        if both:
            sets += [(f'{lab}: repeated readings', rp, c, 'o') for (lab, _), rp, c in zip(data, rep, colors)]
        for j, (lab, p, c, mk) in enumerate(sets):
            b = binned_sigma(p, **kw)
            if not len(b):
                continue
            sh = 1.06 if mk == 'o' else 1.0              # small x shift so that the error bars do not overlap
            a.errorbar(b[:, 0] * sh, b[:, 1], yerr=[b[:, 1] - b[:, 2], b[:, 3] - b[:, 1]], fmt=mk, ms=4,
                       mfc='white' if mk == 's' else c, mec=c, ecolor=c, elinewidth=1.0, capsize=2, zorder=5,
                       label=f'{lab}, pooled per bin (95% bootstrap CI)')
            bins_out[lab] = dict(mu_nA=b[:, 0].tolist(), sigma_nA=b[:, 1].tolist(), ci_low_nA=b[:, 2].tolist(),
                                 ci_high_nA=b[:, 3].tolist(), n_points=b[:, 4].astype(int).tolist(),
                                 dof=b[:, 5].tolist())
    if cfg.get('show_pooled', False) and fit:
        a.plot(fit['I'], fit['sigma'], 'ks', ms=3, mfc='none', label='pooled bins')
    a.set_xscale('log'); a.set_yscale('log')
    sym = r'\max(|i_x|, |i_{0V}|)' if quantity == 'difference' else r'|\mu(i_s)|'
    a.set_xlabel(cfg.get('xlabel') or rf'${sym}$ (nA)')
    a.set_ylabel(cfg.get('ylabel') or ('standard deviation (nA)' if both else None) or {'absolute': r'$s(i_s)$ (nA)', 'difference': r'$s(\Delta i)$ (nA)',
                                       'single_sample': r'$s_\mathrm{sample}(i_s)$ (nA)'}[quantity])
    loc = cfg.get('legend_loc', 'best')
    lkw = dict(fontsize=float(cfg.get('legend_fontsize', 7)), frameon=False, markerscale=1.5 if both else 3)
    if loc == 'outside':                         # below the x label, so it covers no data
        fig.tight_layout()
        a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), **lkw)
    else:
        a.legend(loc=loc, **lkw)
        fig.tight_layout()
    bb = 'tight' if loc == 'outside' else None
    fig.savefig(os.path.join(out, 'noise.png'), dpi=300, bbox_inches=bb)
    fig.savefig(os.path.join(out, 'noise.pdf'), dpi=300, bbox_inches=bb)
    plt.close(fig)

    if rep:
        with open(os.path.join(out, 'noise_points_repeat.csv'), 'w', encoding='utf-8') as fh:
            fh.write('device,abs_mean_nA,std_nA,n_readings\n')
            for (lab, _), rp in zip(data, rep):
                for r in rp:
                    fh.write(f'{lab},{r[0]:.6g},{r[1]:.6g},{int(r[2])}\n')
    with open(os.path.join(out, 'noise_points.csv'), 'w', encoding='utf-8') as fh:
        fh.write('device,abs_mean_nA,std_nA,' + ('n_samples' if single else 'n_readings') + '\n')
        for lab, p in data:
            for r in p:
                fh.write(f'{lab},{r[0]:.6g},{r[1]:.6g},{int(r[2])}\n')
    res = dict(quantity=quantity, model='sigma = sqrt(sigma_0^2 + (r |mu|)^2)',
               all_devices=dict(sigma_0_nA=fit.get('a') if fit else None, r=fit.get('b') if fit else None,
                                max_rel_dev_pooled=fit.get('max_rel_dev') if fit else None,
                                n_groups=int(len(allp)), pooled=dict(I=fit.get('I'), sigma=fit.get('sigma'))
                                if fit else None),
               per_device={lab: dict(sigma_0_nA=f.get('a'), r=f.get('b'), n_groups=int(len(p)))
                           for (lab, p), f in ((d, fits.get(d[0])) for d in data) if f},
               n_groups={lab: int(len(p)) for lab, p in data},
               **({'samples_per_reading' if single else 'readings_per_group': {lab: float(np.median(p[:, 2]))
                                                                               for lab, p in data}}),
               repeat_model=dict(sigma_0_nA=rfit.get('a'), r=rfit.get('b')) if rfit else None,
               binned=bins_out or None,
               files={dv.get('label', str(i)): dv['files'] for i, dv in enumerate(devices)})
    with open(os.path.join(out, 'noise_fit.json'), 'w', encoding='utf-8') as fh:
        json.dump(_clean(res), fh, indent=1)
    if fit and fit.get('type') == 'fit':
        print(f"All devices: sigma_0 = {fit['a']:.4g} nA, r = {fit['b']:.4g} ({len(allp)} "
              f"{'readings' if single else 'repeat groups'})")
    if rfit and rfit.get('type') == 'fit':
        print(f"Repeated readings (same files): sigma_0 = {rfit['a']:.4g} nA, r = {rfit['b']:.4g}")
    print(f"Saved {out}/noise.png / .pdf")
    return out


if __name__ == '__main__':
    main(CONFIG_PATH)
