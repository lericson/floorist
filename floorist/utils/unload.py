import re
import sys
import logging


log = logging.getLogger(__name__)


def _translate(name):
    res = re.escape(name)
    res = res.replace(r'\*', '.*')
    res = res.replace(r'\?', '.')
    res += r'(?:\.__init__)?'
    return rf'\A(?:{res})\Z'


def _match_maker(names):
    res = '|'.join(_translate(name) for name in names)
    return re.compile(res).match


def _filter_matches(match, haystack):
    return {modname for modname in haystack
            if match(f'{modname}.__init__')}


def unload_modules(*names):
    match = _match_maker(names)
    for modname in sorted(_filter_matches(match, list(sys.modules))):
        log.info('unloading %s', modname)
        del sys.modules[modname]
