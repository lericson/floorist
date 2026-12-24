import numpy as np
import torch
from lisa.utils import human_size


def _visit_module(module, name):

    nbytes, leaves, subtrees = 0, [], []

    for name_i, param_i in module.named_parameters(recurse=False):
        dtype = param_i.dtype
        if dtype is torch.bool:
            dtype = torch.uint8
        info = torch.finfo(dtype) if dtype.is_floating_point else torch.iinfo(dtype)
        nbytes_i = info.bits * np.prod(param_i.size()) // 8
        nbytes += nbytes_i
        leaves.append((nbytes_i, name_i, param_i))

    for name_i, submod_i in module.named_children():
        nbytes_i, name_i, leaves_i, tree_i = st = _visit_module(submod_i, name_i)
        nbytes += nbytes_i
        subtrees.append(st)

    modtp = type(module)
    tpnam = f'{modtp.__module__}.{modtp.__name__}'
    if tpnam.startswith('torch.nn.'):
        tpnam = f'{modtp.__name__}'
    extra_repr = module.extra_repr().replace("\n", " ")
    if name.isdigit():
        name = f'[{name}]'
    decl = f'{name} = {tpnam}({extra_repr})'

    # Collapse trivial tree nodes
    if len(subtrees) == 1 and len(leaves) == 0:
        name_i, submod_i = next(module.named_children())
        nbytes, decl_i, leaves, subtrees = _visit_module(submod_i, name_i)
        decl = f'({decl.replace("=", ":=")}).{decl_i}'

    return nbytes, decl, leaves, subtrees


def _print_module(nbytes, name, leaves, subtrees, max_depth=np.inf, indent=''):
    print(f'{indent}─ {name} ({human_size(nbytes)})')
    if max_depth <= 0:
        return
    if indent and indent[-1] == '├':
        indent = indent[:-1] + '│'
    if indent and indent[-1] == '└':
        indent = indent[:-1] + ' '
    indent += '  '
    # Use these characters: │├└┌
    indentf = lambda i: indent + '├└├└'[((i == 0) << 1) | (len(leaves) + len(subtrees) <= i+1)]
    for i, (nbytes_i, name_i, param_i) in enumerate(leaves):
        dtype_name = str(param_i.dtype)
        if dtype_name.startswith('torch.'):
            dtype_name = dtype_name[len('torch.'):]
        shape_str = f'[{"][".join(map(str, param_i.shape))}]'
        if not param_i.shape:
            shape_str = ''
        print(f'{indentf(i)}─ {dtype_name} {name_i}{shape_str} ({human_size(nbytes_i)})')
    for i, st in enumerate(subtrees, len(leaves)):
        _print_module(*st, indent=indentf(i), max_depth=max_depth - 1)


def print_module_tree(module, name='model', max_depth=np.inf):
    print()
    _print_module(*_visit_module(module, name), max_depth=max_depth)
    print()
