"""
Energy per edge of the aKAN and the digital spline KAN, split into the same three parts (Fig. 6b):

  nonlinear function   aKAN: the RNPUs of one edge over the inference
                       spline KAN: the MAC cycles of one edge evaluation (normalisation, Horner, interval search)
  parameter storage    aKAN: hold circuits (and refresh) of the control voltages of one edge
                       spline KAN: coefficient reads of one edge + storage leakage per edge
  linear operations,   the rest of the energy per inference divided by the number of edges
  interface, control   (aKAN: input mapping stages, summing TIAs, input buffers, DACs, ADC;
                        spline KAN: node overhead cycles and leakage of the MAC unit)

Input: the output folder of experiments/hw_compare.py (its hw_edge_cost.csv), so the plot always matches the table.
Run this file (e.g. the Run button in VS Code); settings in the YAML file at CONFIG_PATH.
Saved in output_dir: hw_edge_energy.{png,pdf,svg}, hw_edge_energy.csv (source data, pJ per edge).
"""
import os
import sys
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the akan folder

CONFIG_PATH = 'configs/hw_edge_plot_config.yaml'

PARTS = ('nonlinear', 'storage', 'rest')


def read_edge_cost(folder):
    """Per-edge energies [pJ] of the three parts for the aKAN and the spline KAN from hw_edge_cost.csv."""
    path = folder if folder.endswith('.csv') else os.path.join(folder, 'hw_edge_cost.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run experiments/hw_compare.py with both the aKAN and the spline "
                                "KAN (the file is written by its section 'Cost of one edge-function evaluation')")
    q = {}
    with open(path, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            q[r['quantity'].strip()] = (float(r['akan_J']) * 1e12 if r['akan_J'] else None,
                                        float(r['spline_kan_J']) * 1e12 if r['spline_kan_J'] else None)
    f_ak, f_sk_all = q['nonlinear function alone']
    st_ak, st_sk = q['+ parameter storage']
    tot_ak, tot_sk = q['whole system per edge']
    ar_sk = q['spline arithmetic per edge'][1]
    akan = dict(nonlinear=f_ak, storage=st_ak - f_ak, rest=tot_ak - st_ak, total=tot_ak)
    spline = dict(nonlinear=ar_sk, storage=st_sk - ar_sk, rest=tot_sk - st_sk, total=tot_sk)
    return akan, spline


def plot(akan, spline, cfg, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = cfg.get('plot') or {}
    labels = p.get('part_labels', {'nonlinear': 'nonlinear function', 'storage': 'parameter storage',
                                   'rest': 'linear operations, interface and control'})
    colors = p.get('colors', {'nonlinear': '#004488', 'storage': '#DDAA33', 'rest': '#BBBBBB'})
    names = p.get('design_labels', ['aKAN', 'Digital spline KAN'])
    fs = p.get('fontsize', 7)
    fig, ax = plt.subplots(figsize=tuple(p.get('figsize', [3.5, 1.6])))
    rows = [akan, spline]
    y = [1, 0]
    h = 0.5
    xmax = max(akan['total'], spline['total'])
    for yi, r in zip(y, rows):
        left = 0.0
        for k in PARTS:
            ax.barh(yi, r[k], left=left, height=h, color=colors[k], edgecolor='white', linewidth=0.6,
                    label=labels[k] if yi == 1 else None)
            left += r[k]
        ax.text(r['total'] + 0.01 * xmax, yi, f"{r['total']:.3g} pJ", va='center', ha='left', fontsize=fs)
        # value of the nonlinear part: inside its segment if it is wide enough, else just below the bar
        txt = f"{r['nonlinear']:.3g} pJ"
        if r['nonlinear'] > 0.18 * xmax:
            ax.text(r['nonlinear'] / 2, yi, txt, va='center', ha='center', fontsize=fs - 1, color='white')
        else:
            ax.text(0.01 * xmax, yi - h / 2 - 0.06, f"{labels['nonlinear']}: {txt}", va='top', ha='left', fontsize=fs - 1,
                    color=colors['nonlinear'])
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=fs)
    ax.set_ylim(-0.45, 1.45)
    ax.set_xlim(0, xmax * float(p.get('xpad', 1.25)))
    ax.set_xlabel(p.get('xlabel', 'Energy per edge (pJ)'), fontsize=fs)
    ax.tick_params(labelsize=fs)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=int(p.get('legend_ncol', 2)), frameon=False,
              fontsize=fs - 1, handlelength=1.0, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout()
    for f in p.get('formats', ['png', 'pdf', 'svg']):
        fig.savefig(os.path.join(out, f'hw_edge_energy.{f}'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def run(config_path=CONFIG_PATH):
    from common.reporting import load_yaml, find_config, make_out_dir
    cfg = load_yaml(find_config(config_path, __file__))
    akan, spline = read_edge_cost(cfg['hw_compare_dir'])
    out = make_out_dir(cfg.get('output_dir'), os.path.join('results', 'hw_edge_plot'))
    with open(os.path.join(out, 'hw_edge_energy.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['design', 'nonlinear_function_pJ', 'parameter_storage_pJ', 'linear_interface_control_pJ',
                    'total_pJ'])
        for name, r in (('aKAN', akan), ('spline KAN', spline)):
            w.writerow([name] + [f"{r[k]:.6g}" for k in PARTS + ('total',)])
    plot(akan, spline, cfg, out)
    for name, r in (('aKAN', akan), ('spline KAN', spline)):
        print(f"{name:11s} per edge: nonlinear {r['nonlinear']:.3g} pJ, storage {r['storage']:.3g} pJ, "
              f"rest {r['rest']:.3g} pJ, total {r['total']:.3g} pJ")
    print(f"saved {out}")
    return out


if __name__ == '__main__':
    run(CONFIG_PATH)
