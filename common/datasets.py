"""
Tasks shared by every network (RNPU-KAN, MLP, spline KAN): datasets, the train/test split and a description of both.

    X, y = make_dataset(task_cfg, rng)         # task_cfg = the 'task' section of a training config
    tr, te = split_indices(y, task, task_cfg, rng)
    info = dataset_info(task_cfg, task, X, y, tr, te, init_seed, training_seed)

Every training script calls exactly these functions in this order with rng = np.random.default_rng(task.seed), so all
networks see the same samples and the same split for the same task settings (the hardware script rebuilds it the
same way).

Tasks (task.name):
  regression, 1-D on [-1, 1]: see FUNCS_1D, and bessel1d (J_order(bessel_k x))
  regression, 2-D: kan2d = exp(sin(pi x1) + x2^2), product2d = x1 x2
  regression, 4-D: kan4d = exp(c [sin(pi (x1^2 + x2^2)) + sin(pi (x3^2 + x4^2))]), c = exp_factor (0.5: Liu et al.)
  classification, synthetic: moons, spirals (two interleaved arms, `turns` sets the difficulty), hex_lattice, star
  classification, real (binary): skin, magic (UCI; downloaded with ucimlrepo when task.path is null), cod_rna (LIBSVM)
  regression, real: air_quality (UCI gas-sensor calibration; target CO, NOx, NO2 or benzene)
  file: .npz with X, y or .csv with the target/label in the last column
"""
import os
import sys

import numpy as np


def _planck(x):
    u = 2.5 * (x + 1) + 0.01
    return u ** 3 / (np.exp(u) - 1)


# 1-D regression targets on x in [-1, 1] (task.name = key)
FUNCS_1D = {
    'sin1d': lambda x: np.sin(np.pi * x),
    'cos1d': lambda x: np.cos(np.pi * x),
    'square': lambda x: np.sign(np.sin(2 * np.pi * x)),
    'sawtooth': lambda x: np.mod(x, 0.5) * 4 - 1,
    'staircase': lambda x: np.floor(4 * x) / 4,
    'triangle': lambda x: (2 / np.pi) * np.arcsin(np.sin(3 * np.pi * x)),          # 3 periods, 6 corners
    'triangle2': lambda x: (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * x)),         # 2 periods, 4 corners
    'triangle175': lambda x: (2 / np.pi) * np.arcsin(np.sin(1.75 * np.pi * x)),    # 1.75 periods, 4 corners,
                                                                                  #   odd like cheb_T5, ends at -+0.5
    'semicircle': lambda x: np.sqrt(1 - x ** 2),
    'log_edge': lambda x: np.log(1.05 + x),
    'offc_bump': lambda x: np.exp(-50 * (x - 0.5) ** 2),
    'chirp': lambda x: np.sin(2 * np.pi * (x + 1) ** 2),
    'grow_osc': lambda x: np.exp(x) * np.sin(3 * np.pi * x),
    'weierstr': lambda x: sum(0.5 ** n * np.cos(3 ** n * np.pi * x) for n in range(4)),
    'cheb_T5': lambda x: 16 * x ** 5 - 20 * x ** 3 + 5 * x,
    'morse': lambda x: (1 - np.exp(-3 * (x + 0.3))) ** 2,
    'planck': _planck,
    'diode': lambda x: (np.exp(3 * x) - 1) / (np.exp(3) - 1),
}


# real-world binary classification datasets: original files (task.path, one file or a list that is concatenated);
# a preprocessed .npz (X, y) or .csv (label in the last column) also works. Positive class = 1.
REAL_DATASETS = {
    'skin': 'UCI Skin Segmentation: B, G, R values of image pixels (Skin_NonSkin.txt; label 1 = skin -> class 1, '
            '2 = non-skin -> class 0)',
    'cod_rna': 'cod-rna, detection of non-coding RNAs, 8 features (LIBSVM files cod-rna / cod-rna.t; '
               '+1 -> class 1, -1 -> class 0)',
    'magic': 'UCI MAGIC Gamma Telescope, 10 features (magic04.data; g = gamma -> class 1, h = hadron -> class 0)',
    'air_quality': 'UCI Air Quality (id 360): hourly responses of 5 metal-oxide gas sensors + temperature, relative '
                   'and absolute humidity -> concentration from a certified reference analyser; rows with a missing '
                   'value (-200) in the inputs or the target removed; research use only',
}

# UCI Air Quality: gas-sensor calibration (regression)
AIR_INPUTS = ['PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH']
AIR_TARGETS = {'CO': 'CO(GT)', 'NOx': 'NOx(GT)', 'NO2': 'NO2(GT)', 'benzene': 'C6H6(GT)'}


def _read_air_file(path):
    """The Air Quality table from AirQualityUCI.csv (';' separated, ',' decimals), AirQualityUCI.xlsx or the UCI
    download air+quality.zip (the csv inside is used)."""
    import io
    import zipfile
    import pandas as pd
    from common.paths import find_file
    path = find_file(path)
    with open(path, 'rb') as fh:
        head = fh.read(4)
    if head == b'PK\x03\x04':                       # zip container: the UCI download (.zip) or an Excel file (.xlsx)
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if any(n.startswith('xl/') for n in names):
                return pd.read_excel(path)
            csvs = [n for n in names if n.lower().endswith('.csv')]
            if not csvs:
                sys.exit(f"air_quality: no .csv inside {path} (contains {names})")
            raw = z.read(csvs[0])
    else:
        with open(path, 'rb') as fh:
            raw = fh.read()
    for enc in ('utf-8', 'latin-1'):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.StringIO(text), sep=';', decimal=',')


def _air_table(path):
    """All numeric columns of the Air Quality data in time order, -200 (missing) as NaN. path: None = ucimlrepo
    (cached in data/air_quality_uci360.npz), or the original AirQualityUCI.csv (';' separated, ',' decimals)."""
    import pandas as pd
    from common.paths import find_file
    if path is not None and str(path).lower().endswith('.npz'):      # the cache written by an earlier download
        d = np.load(find_file(path), allow_pickle=False)
        return {str(c): d['values'][:, i] for i, c in enumerate(d['columns'])}
    if path is None:
        akan_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cache = find_file(os.path.join(UCI_CACHE, 'air_quality_uci360.npz'), required=False,
                          hints=[akan_dir, os.path.dirname(akan_dir)])
        if cache and os.path.isfile(cache):
            d = np.load(cache, allow_pickle=False)
            return {str(c): d['values'][:, i] for i, c in enumerate(d['columns'])}
        try:
            from ucimlrepo import fetch_ucirepo
        except ImportError:
            sys.exit("'air_quality' without task.path needs ucimlrepo (pip install ucimlrepo), or give AirQualityUCI.csv")
        ds = fetch_ucirepo(id=360)
        df = pd.concat([f for f in (ds.data.features, ds.data.targets) if f is not None], axis=1)
    else:
        df = _read_air_file(path).dropna(how='all')
    df.columns = [str(c).strip() for c in df.columns]
    num = df.drop(columns=[c for c in df.columns if c in ('Date', 'Time') or c.startswith('Unnamed')])
    num = num.apply(pd.to_numeric, errors='coerce')
    vals = np.array(num.to_numpy(dtype=float), dtype=float, copy=True)
    vals[vals == -200] = np.nan
    if path is None:
        os.makedirs(UCI_CACHE, exist_ok=True)
        np.savez_compressed(os.path.join(UCI_CACHE, 'air_quality_uci360.npz'), values=vals,
                            columns=np.array(list(num.columns)))
    return {c: vals[:, i] for i, c in enumerate(num.columns)}


def load_air_quality(dc):
    """X = sensor responses (+ T, RH, AH), y = reference concentration of task.target (CO, NOx, NO2, benzene)."""
    tab = _air_table(dc.get('path'))
    target = dc.get('target', 'CO')
    tcol = AIR_TARGETS.get(target, target)
    inputs = list(dc.get('inputs') or AIR_INPUTS)
    missing = [c for c in inputs + [tcol] if c not in tab]
    if missing:
        sys.exit(f"air_quality: column(s) {missing} not found; available: {list(tab)}")
    X = np.stack([tab[c] for c in inputs], 1)
    y = tab[tcol]
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if dc.get('log_target', False):
        y = np.log1p(np.maximum(y, 0))
    return X.astype(np.float32), y.astype(np.float32)


# 2-D pattern classification
def spirals(n, rng, turns=1.0, noise=0.05, r_min=0.1, equal_spacing=True):
    """Two interleaved spiral arms in [-1, 1]^2, one per class (the second rotated by 180 degrees).

    Arm: radius r = r_min + (1 - r_min) t, angle theta = 2 pi turns t (+ pi for class 1), t in [0, 1], so every arm
    winds `turns` times around the centre from r_min to 1 (turns = 1: easy, 1.5 / 2 / 3: harder). Equal class sizes
    (n // 2 each, the extra point to class 0). equal_spacing: t drawn so that the points are uniform along the arc
    (otherwise uniform in t, denser near the centre). noise: Gaussian std on both coordinates (0 = on the arms).
    """
    n0 = n - n // 2
    c = np.r_[np.zeros(n0, np.int64), np.ones(n // 2, np.int64)]
    u = rng.uniform(0, 1, n)
    if equal_spacing:
        # arc length of r(theta) grows ~ (r_min + (1 - r_min) t)^2: invert it for a uniform density along the arm
        t = (np.sqrt(r_min ** 2 + u * (1 - r_min ** 2)) - r_min) / (1 - r_min)
    else:
        t = u
    r = r_min + (1 - r_min) * t
    th = 2 * np.pi * turns * t + np.pi * c
    X = np.c_[r * np.cos(th), r * np.sin(th)]
    if noise:
        X = X + rng.normal(0, noise, X.shape)
    p = rng.permutation(n)
    return X[p], c[p]


def hex_lattice(n, rng, k=10.0, noise=0.0):
    """Rounded hexagonal cells from a sum of three cosines; k sets the cell density (k = 10: ~17-23 cells in the
    square). The threshold is the median score, so the two classes are balanced."""
    X = rng.uniform(-1, 1, size=(n, 2))
    angles = np.array([0, np.pi / 3, 2 * np.pi / 3])
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)      # (3, 2)
    score = np.cos(k * X @ dirs.T).sum(axis=1)
    if noise > 0:
        score = score + rng.normal(0, noise, n)
    return X, (score > np.median(score)).astype(np.int64)


def star(n, rng, lobes=5, depth=0.2, radius=0.75, noise=0.0):
    """Class 1 inside r < radius + depth cos(lobes theta). More lobes or a larger depth make the boundary harder;
    radius 0.75 gives roughly balanced classes for the default lobes / depth."""
    X = rng.uniform(-1, 1, size=(n, 2))
    r = np.hypot(X[:, 0], X[:, 1])
    theta = np.arctan2(X[:, 1], X[:, 0])
    score = radius + depth * np.cos(lobes * theta) - r
    if noise > 0:
        score = score + rng.normal(0, noise, n)
    return X, (score > 0).astype(np.int64)


def _load_libsvm(path, n_features=None):
    rows, labels = [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            labels.append(float(parts[0]))
            rows.append({int(i): float(v) for i, v in (q.split(':') for q in parts[1:])})
    n = n_features or max(max(d) for d in rows if d)
    X = np.zeros((len(rows), n), np.float32)
    for r, d in enumerate(rows):
        for i, v in d.items():
            X[r, i - 1] = v
    return X, np.array(labels)


UCI_IDS = {'skin': 229, 'magic': 159}          # UCI Machine Learning Repository ids (ucimlrepo)
UCI_CACHE = 'data'    # relative to the folder you run from


def fetch_uci(name):
    """Download skin / magic with ucimlrepo (pip install ucimlrepo) the first time; afterwards read the local copy
    data/<name>_uci<id>.npz (also used by every repeated trial and the hardware script)."""
    cache = os.path.join(UCI_CACHE, f'{name}_uci{UCI_IDS[name]}.npz')
    if os.path.isfile(cache):
        d = np.load(cache)
        return d['X'], d['y']
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        sys.exit(f"'{name}' without task.path needs ucimlrepo (pip install ucimlrepo), or give the data file in task.path")
    ds = fetch_ucirepo(id=UCI_IDS[name])
    X = ds.data.features.to_numpy(dtype=np.float32)
    t = ds.data.targets.iloc[:, 0]
    if name == 'skin':
        y = (t.astype(int).to_numpy() == 1)                     # 1 = skin, 2 = non-skin
    else:
        y = (t.astype(str).str.strip().to_numpy() == 'g')       # g = gamma, h = hadron
    y = y.astype(np.int64)
    os.makedirs(UCI_CACHE, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, uci_id=UCI_IDS[name], features=np.array(list(ds.data.features.columns)))
    return X, y


def load_real_dataset(name, path):
    paths = path if isinstance(path, (list, tuple)) else [path]
    if not paths or paths[0] is None:
        if name in UCI_IDS:
            return fetch_uci(name)
        sys.exit(f"task.path: give the data file(s) for '{name}' ({REAL_DATASETS[name]})")
    Xs, ys = [], []
    for f in paths:
        if f.endswith('.npz'):
            d = np.load(f)
            X, y = d['X'], d['y']
        elif f.endswith('.csv'):
            a = np.loadtxt(f, delimiter=',', skiprows=1)
            X, y = a[:, :-1], a[:, -1]
        elif name == 'skin':
            a = np.loadtxt(f)
            X, y = a[:, :3], (a[:, 3] == 1)
        elif name == 'magic':
            a = np.genfromtxt(f, delimiter=',', dtype=str)
            X, y = a[:, :10].astype(float), (np.char.strip(a[:, 10]) == 'g')
        elif name == 'cod_rna':
            X, lab = _load_libsvm(f, 8)
            y = lab > 0
        Xs.append(np.asarray(X, np.float32))
        ys.append(np.asarray(y).astype(np.int64))
    return np.vstack(Xs), np.concatenate(ys)


def stratified_subset(y, n, rng):
    """n indices with the class proportions of y (random within every class), sorted."""
    idx = []
    for c in np.unique(y):
        k = np.flatnonzero(y == c)
        idx.append(rng.choice(k, int(round(n * len(k) / len(y))), replace=False))
    return np.sort(np.concatenate(idx)).astype(np.int64)


def split_indices(y, task, dc, rng):
    """Train / test indices. task.split: 'random' (default) or 'time' (the last test_fraction of the samples, in
    their original order, is the test set: no leakage between neighbouring hours of a time series).
    Classification with task.stratify: the test fraction is taken from every class separately (same class balance
    in both splits). Without stratify: one random permutation (earlier runs)."""
    tf = float(dc.get('test_fraction', 0.2))
    if dc.get('split', 'random') == 'time':
        n_te = int(round(tf * len(y)))
        return np.arange(len(y) - n_te, dtype=np.int64), np.arange(len(y) - n_te, len(y), dtype=np.int64)
    if not (task == 'classification' and dc.get('stratify', False)):
        perm = rng.permutation(len(y)).astype(np.int64)       # int64: Windows/NumPy 1.x default is int32
        n_te = int(round(tf * len(y)))
        return perm[n_te:], perm[:n_te]
    tr, te = [], []
    for c in np.unique(y):
        k = np.flatnonzero(y == c)
        k = k[rng.permutation(len(k))]
        n = int(round(tf * len(k)))
        te.append(k[:n])
        tr.append(k[n:])
    tr, te = np.concatenate(tr), np.concatenate(te)
    return tr[rng.permutation(len(tr))].astype(np.int64), te[rng.permutation(len(te))].astype(np.int64)


def make_dataset(dc, rng):
    """Returns X (N, d), y (N,) float for regression or int class labels for classification."""
    name, n = dc.get('name', 'sin1d'), int(dc.get('n_samples', 1000))
    noise = float(dc.get('noise', 0.0))
    if name in REAL_DATASETS:
        X, y = load_air_quality(dc) if name == 'air_quality' else load_real_dataset(name, dc.get('path'))
        if dc.get('max_samples') and len(y) > int(dc['max_samples']):     # optional random subset, in data order
            m = int(dc['max_samples'])
            k = stratified_subset(y, m, rng) if name != 'air_quality' else \
                np.sort(rng.choice(len(y), m, replace=False)).astype(np.int64)
            X, y = X[k], y[k]
        return X, y
    if name == 'file':
        path = dc['path']
        if path.endswith('.npz'):
            d = np.load(path)
            X, y = d['X'], d['y']
        else:
            a = np.loadtxt(path, delimiter=',', skiprows=int(dc.get('skip_rows', 1)))
            X, y = a[:, :-1], a[:, -1]
        return X.astype(np.float32).reshape(len(X), -1), y
    if name in FUNCS_1D:                                  # 1-D functions on [-1, 1], see FUNCS_1D
        X = rng.uniform(-1, 1, (n, 1))
        y = FUNCS_1D[name](X[:, 0])
    elif name == 'kan2d':                                 # y = exp(sin(pi x1) + x2^2)   (classic KAN toy problem)
        X = rng.uniform(-1, 1, (n, 2))
        y = np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
    elif name == 'bessel1d':                              # y = J_n(k x), default J_0(20 x) (pykan example)
        from scipy.special import jv
        X = rng.uniform(-1, 1, (n, 1))
        y = jv(float(dc.get('bessel_order', 0)), float(dc.get('bessel_k', 20.0)) * X[:, 0])
    elif name == 'kan4d':                                 # 4-D example of Liu et al. (2024)
        X = rng.uniform(-1, 1, (n, 4))
        c = float(dc.get('exp_factor', 0.5))           # 0.5: Liu et al.; 1.0: exp(sin(..) + sin(..)) without the 1/2
        y = np.exp(c * (np.sin(np.pi * (X[:, 0] ** 2 + X[:, 1] ** 2)) + np.sin(np.pi * (X[:, 2] ** 2 + X[:, 3] ** 2))))
    elif name == 'product2d':                             # y = x1 * x2
        X = rng.uniform(-1, 1, (n, 2))
        y = X[:, 0] * X[:, 1]
    elif name == 'moons' and dc.get('generator', 'akan') == 'sklearn':
        # exactly sklearn.datasets.make_moons: equal class sizes, points equally spaced along the curves, Gaussian
        # noise of std `noise` on both coordinates (noise 0 = no noise), shuffled
        from sklearn.datasets import make_moons
        state = int(rng.integers(2 ** 31 - 1))           # reproducible from task.seed
        X, c = make_moons(n_samples=n, noise=noise or None, random_state=state)
        return X.astype(np.float32), c.astype(np.int64)
    elif name == 'moons':
        t = rng.uniform(0, np.pi, n)
        c = rng.integers(0, 2, n)
        X = np.c_[np.where(c == 0, np.cos(t), 1 - np.cos(t)), np.where(c == 0, np.sin(t), 0.5 - np.sin(t))]
        X = X + rng.normal(0, noise or 0.1, X.shape)
        return X.astype(np.float32), c
    elif name == 'hex_lattice':
        X, c = hex_lattice(n, rng, k=float(dc.get('hex_k', 10.0)), noise=noise)
        return X.astype(np.float32), c
    elif name == 'star':
        X, c = star(n, rng, lobes=int(dc.get('lobes', 5)), depth=float(dc.get('depth', 0.2)),
                    radius=float(dc.get('radius', 0.75)), noise=noise)
        return X.astype(np.float32), c
    elif name == 'spirals':
        X, c = spirals(n, rng, turns=float(dc.get('turns', 1.0)), noise=noise, r_min=float(dc.get('r_min', 0.1)),
                       equal_spacing=bool(dc.get('equal_spacing', True)))
        return X.astype(np.float32), c
    else:
        sys.exit(f"unknown dataset '{name}' (1-D: {', '.join(FUNCS_1D)}, bessel1d; 2-D: kan2d, product2d; 4-D: kan4d; "
                 f"classification: moons, spirals, hex_lattice, star, skin, magic, cod_rna; real regression: "
                 f"air_quality; file)")
    y = y + rng.normal(0, noise, y.shape) if noise else y
    return X.astype(np.float32), y.astype(np.float32)


def dataset_info(dc, task, X, y, tr, te, init_seed, training_seed):
    """Everything a paper needs about the data and the protocol (size, balance, split procedure, seeds)."""
    info = dict(name=dc.get('name'), type=task, description=REAL_DATASETS.get(dc.get('name'), ''),
                path=dc.get('path'), n_samples=int(len(X)), n_features=int(X.shape[1]), n_train=int(len(tr)),
                n_test=int(len(te)), test_fraction=float(dc.get('test_fraction', 0.2)),
                split_seed=int(dc.get('seed', 0)),
                stratified=bool(task == 'classification' and dc.get('stratify', False)),
                max_samples=dc.get('max_samples'), split=dc.get('split', 'random'),
                init_seed=int(init_seed), training_seed=int(training_seed),
                normalization='min-max of the training split to [-1, 1] (test values outside are clamped)')
    if dc.get('name') == 'air_quality':
        info.update(target=AIR_TARGETS.get(dc.get('target', 'CO'), dc.get('target', 'CO')),
                    inputs=list(dc.get('inputs') or AIR_INPUTS), log_target=bool(dc.get('log_target', False)))
    if task == 'classification':
        info['class_counts'] = {s: [int((y[ids] == c).sum()) for c in range(int(y.max()) + 1)]
                                for s, ids in (('all', np.arange(len(y))), ('train', tr), ('test', te))}
    return info


def n_outputs(y, task, dc):
    """Output nodes: 1 for regression; classes for classification (1 for two classes with binary_output single)."""
    if task != 'classification':
        return 1
    n = int(np.max(y)) + 1
    binary = dc.get('binary_output', 'single')
    assert binary in ('single', 'two'), "task.binary_output must be single or two"
    return 1 if (n == 2 and binary == 'single') else n


def task_points(dc, which, n_grid, max_points, rng):
    """Input points (and targets) of a trained run's task settings dc: its train/test split rebuilt exactly as in
    training (which = test, train or all), or a grid for 1-D regression. max_points: random subset (stratified for
    classification), drawn with rng."""
    task = dc.get('type', 'regression')
    r = np.random.default_rng(int(dc.get('seed', 0)))           # same sequence as in every training script
    X, y = make_dataset(dc, r)
    tr, te = split_indices(y, task, dc, r)
    if which == 'grid':
        if task != 'regression' or X.shape[1] != 1:
            sys.exit("points: grid is only available for 1-D regression")
        xs = np.linspace(X[tr, 0].min(), X[tr, 0].max(), int(n_grid), dtype=np.float32)[:, None]
        return xs, None, task
    ids = {'test': te, 'train': tr, 'all': np.r_[tr, te]}[which]
    if max_points and len(ids) > max_points:          # random subset; stratified for classification
        ids = ids[stratified_subset(y[ids], int(max_points), rng)] if task == 'classification' else \
            rng.choice(ids, int(max_points), replace=False)
    return X[ids], y[ids], task
