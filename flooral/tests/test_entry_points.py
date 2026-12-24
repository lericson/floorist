"""flooral's entry points default to the flooral model."""

from flooral.train import flooral_args


def test_default_model_is_flooral():
    assert flooral_args(['ds/test']) == ['--model=flooral', 'ds/test']


def test_explicit_model_or_config_is_kept():
    for args in (['--model=floorist'], ['--model', 'flooral'], ['--config=run/config.toml'],
                 ['--config', 'run/config.toml'], ['--global.model=flooral']):
        assert flooral_args(args) == args
