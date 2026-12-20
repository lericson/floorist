import numpy as np

from .tee import Tee
from .unload import unload_modules
from .execute import execute_seq
from .execute import execute_many
from .kv_heapq import KVHeapQ
from .split_pct import split_pct
from .zip_named import zip_named
from .args_in_tb import arguments_in_traceback


# Just needs to register overloads
from . import nb_isclose
del nb_isclose


def implies(p, q):
    return (not p) or q


def divisible(a, b):
    return (a % b) == 0 if b != 0 else False


def statstr(L):
    return f'µ={np.mean(L):.5g}, σ={np.std(L):.5g}, min={np.min(L):.5g}, max={np.max(L):.5g}'


def print_arr(*args, axis=Ellipsis):
    *text, arr = args
    if hasattr(arr, 'cpu'):
        if hasattr(arr, 'detach'):
            arr = arr.detach()
        arr = arr.cpu()
    arr = np.asarray(arr)
    if axis is Ellipsis:
        axis = tuple(range(arr.ndim-1)) if 1 < arr.ndim else None
    if text:
        print(*text)
    print(f'{arr.dtype} {arr.shape}')
    if arr.size < 110:
        print(arr)
    else:
        print('mean, std:', arr.mean(axis=axis), arr.std(axis=axis))
        print('min, max:', arr.min(axis=axis), arr.max(axis=axis))


__all__ = ['KVHeapQ', 'Tee', 'divisible', 'execute_many', 'execute_seq',
           'implies', 'print_arr', 'split_pct', 'statstr', 'unload_modules',
           'zip_named', 'arguments_in_traceback']


def human_size(n) -> str:
    if n == 1:
        return '1 byte'
    elif n < 1024:
        return f'{n:.0f} bytes'
    unit, unit_iter = 'bytes', iter('KiB MiB GiB TiB PiB EiB'.split())
    while 1024 <= n:
        n /= 1024.0
        unit = next(unit_iter)
    return f'{n:.2f} {unit}'
