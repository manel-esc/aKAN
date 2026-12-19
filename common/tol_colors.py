"""
Colour-blind safe, print-friendly colours of Paul Tol (https://sronpersonalpages.nl/~pault/).

Qualitative: HIGH_CONTRAST (without white), BRIGHT, MUTED, VIBRANT (lists of hex colours). Sequential: YLORBR (9 colours, light -> dark).
tol_cmap(name, lo, hi): a matplotlib colormap from a scheme, optionally cropped (e.g. lo=0.3 drops the near-white end).
shades(n, scheme, lo, hi): n colours evenly spaced along a sequential scheme.
"""
import numpy as np

BRIGHT = dict(blue='#4477AA', cyan='#66CCEE', green='#228833', yellow='#CCBB44', red='#EE6677', purple='#AA3377',
              grey='#BBBBBB')
VIBRANT = dict(orange='#EE7733', blue='#0077BB', cyan='#33BBEE', magenta='#EE3377', red='#CC3311', teal='#009988',
               grey='#BBBBBB')
HIGH_CONTRAST = dict(blue='#004488', yellow='#DDAA33', red='#BB5566', black='#000000')   # (white left out)
MUTED = ['#332288', '#88CCEE', '#44AA99', '#117733', '#999933', '#DDCC77', '#CC6677', '#882255', '#AA4499']
YLORBR = ['#FFFFE5', '#FFF7BC', '#FEE391', '#FEC44F', '#FB9A29', '#EC7014', '#CC4C02', '#993404', '#662506']
IRIDESCENT = ['#FEFBE9', '#FCF7D5', '#F5F3C1', '#EAF0B5', '#DDECBF', '#D0E7CA', '#C2E3D2', '#B5DDD8', '#A8D8DC',
              '#9BD2E1', '#8DCBE4', '#81C4E7', '#7BBCE7', '#7EB2E4', '#88A5DD', '#9398D2', '#9B8AC4', '#9D7DB2',
              '#9A709E', '#906388', '#805770', '#684957', '#46353A']
SEQUENTIAL = {'YlOrBr': YLORBR, 'iridescent': IRIDESCENT}
QUALITATIVE = {'high_contrast': list(HIGH_CONTRAST.values()), 'bright': list(BRIGHT.values()), 'muted': MUTED, 'vibrant': list(VIBRANT.values())}


def tol_cmap(name='YlOrBr', lo=0.0, hi=1.0):
    from matplotlib.colors import LinearSegmentedColormap
    base = LinearSegmentedColormap.from_list(f'tol_{name}', SEQUENTIAL[name])
    if lo == 0 and hi == 1:
        return base
    return LinearSegmentedColormap.from_list(f'tol_{name}_{lo}_{hi}', base(np.linspace(lo, hi, 256)))


def shades(n, scheme='YlOrBr', lo=0.45, hi=1.0):
    """n colours along a sequential scheme (default: YlOrBr from orange to dark brown, no near-white)."""
    from matplotlib.colors import to_hex
    cm = tol_cmap(scheme)
    if n == 1:
        return [to_hex(cm(0.5 * (lo + hi) + 0.15))]
    return [to_hex(cm(v)) for v in np.linspace(lo, hi, n)]
