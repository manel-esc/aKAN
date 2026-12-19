"""Which networks the experiment scripts can run, where their settings live, and which settings are 'size'."""
import importlib


MODELS = {
    # name: module with run(config_path), config section of the network, settings that define the network size
    'akan': dict(module='akan.train_akan', section='akan', sizes=('hidden', 'edge_size')),
    'mlp': dict(module='mlp.train_mlp', section='mlp', sizes=('hidden',)),
    'spline_kan': dict(module='spline_kan.train_spline_kan', section='spline_kan', sizes=('hidden', 'grid', 'k')),
    'mlp_fixed': dict(module='mlp_fixed.train_mlp_fixed', section='mlp_fixed', sizes=('hidden', 'lut_entries', 'weight_bits', 'weight_noise', 'adc_bits')),
}
ALIASES = {'kan': 'akan'}


def model_entry(name):
    name = ALIASES.get(name, name)
    if name not in MODELS:
        raise SystemExit(f"model must be one of {', '.join(MODELS)} (got {name})")
    return name, MODELS[name]


def runner(name):
    return importlib.import_module(model_entry(name)[1]['module']).run


def load_base(name, path):
    """The complete settings of one training (task and training files merged in, common/config.py)."""
    from common.config import load_config
    return load_config(path, __file__)[0]
