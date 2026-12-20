import argparse
import importlib
import inspect
import os
import sys
import warnings
from pathlib import Path
from pprint import pformat
from types import ModuleType


class ConfigurationModule(ModuleType):

    __loaded__: bool

    @property
    def image_shape(config):
        return tuple(map(int, config.image_format.split('x')))


class _Extras:
    from pathlib import PosixPath
    from datetime import time, date, datetime


config = ConfigurationModule('config')
config.__file__ = None
config.__loaded__ = False
config.__dict__.update(_Extras.__dict__)
_initial_dict = config.__dict__.copy()


def install() -> None:
    sys.modules['config'] = config


def _exec_module(config_name) -> None:
    config_name = os.environ['CONFIG'] if config_name is None else config_name
    if config_name.endswith('.py') or '/' in config_name:
        loader = importlib.machinery.SourceFileLoader('config', config_name)
        config.__file__ = loader.get_filename()
        loader.exec_module(config)
    else:
        modnew = importlib.import_module(config_name, package=__package__)
        config.__dict__.update(modnew.__dict__)
    config.__loaded__ = True


def load(config_name=None) -> None:
    _exec_module(config_name)
    install()


def autoload() -> None:
    "Load only if not already loaded"
    if not config.__loaded__:
        load()


def boolish(val):
    if val.casefold() in {'yes', 'y', '有'}:
        return True
    elif val.casefold() in {'no', 'n', '不'}:
        return False
    else:
        raise ValueError(f'Expected yes/y or no/n, got {val!r}')


def make_argparser(configurable_names):
    def formatter_class(**k):
        return argparse.ArgumentDefaultsHelpFormatter(max_help_position=100, **k)
    parser = argparse.ArgumentParser(formatter_class=formatter_class)
    parser.add_argument('--set', action='append', default=[])
    for line in configurable_names:
        name, metavar, desc = line.strip().split(maxsplit=2)
        default = getattr(config, name)
        opt = f'--{name.replace("_", "-")}'
        if name == 'dataset_spec':
            parser.add_argument(dest=name, nargs='*', help=desc, default=default)
        else:
            typ = boolish if isinstance(default, bool) else type(default)
            parser.add_argument(opt, dest=name, help=desc, type=typ,
                                metavar=metavar, default=default)
    return parser


def update_from_args(config_names, *, args=None):
    argparser = make_argparser(config_names)
    args = argparser.parse_args(args=args)
    for setarg in args.__dict__.pop('set', []):
        kw, valstr = setarg.split('=', 1)
        kw = kw.strip()
        args.__dict__[kw] = eval(valstr)
    config_dict = dict(args.__dict__)
    update(**config_dict)


def update(**change):

    unset = set(change) - set(config.__dict__)
    if unset:
        warnings.warn(f'update() with unset keys {unset}, this is likely a mistake')

    config.__dict__.update(change)


setdefault = config.__dict__.setdefault


def get_dict():
    return config.__dict__.copy()


def clear():
    config.__dict__.clear()
    config.__dict__.update(_initial_dict)


def dump(*, save_file=False):
    from .utils import Tee
    if save_file:
        #config.log_dir.mkdir(parents=True, exist_ok=False)
        with open(Path(config.log_dir) / save_file, 'w') as save_file_f:
            _dump_into(Tee(sys.stdout, save_file_f))
    else:
        _dump_into(sys.stdout)


def _dump_into(f):
    print('# config module attributes:', file=f)
    for name, value in config.__dict__.items():
        if name == '__file__':
            print(f'#{name} = {pformat(value)}', file=f)
        elif name.startswith('_'):
            continue
        elif hasattr(value, '__code__'):
            print(inspect.getsource(value), end='', file=f)
        else:
            print(f'{name} = {pformat(value)}', file=f)
