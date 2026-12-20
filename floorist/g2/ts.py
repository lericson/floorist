import numpy as np
from typing import SupportsFloat


class TS(SupportsFloat):
    "Time series"

    __slots__ = ('_y',)

    def __init__(self, y=None):
        self._y = None if y is None else float(y)

    def __repr__(s):
        args = [f'{a}={getattr(s, a)!r}' if a != '_y' else f'{getattr(s, a)!r}'
                for a in s.__slots__]
        name = f'{s.__module__}.{type(s).__qualname__}'
        return f'{name}({", ".join(args)})'

    def __float__(self):
        return self._y

    def __call__(self, x):
        x = float(x)
        yp = self._y
        if yp is None:
            yp = x
        return self._new(y=self._1step(yp=yp, x=x))

    def _1step(self, yp, x):
        return x

    def _new(self, y, **kwargs):
        return type(self)(y=y, **kwargs)

    def reset(self):
        return self._new(y=None)

    def get(self):
        return self._y


class EMA(TS):
    "Exponential moving average"

    __slots__ = ('_y', 'alpha')

    def __init__(self, y=None, *, alpha):
        super().__init__(y=y)
        self.alpha = alpha

    def _1step(self, yp, x):
        y = x + self.alpha*(yp - x)
        return super()._1step(yp=yp, x=y)

    def _new(self, y):
        return super()._new(y=y, alpha=self.alpha)


assert np.allclose(list(map(float, map(EMA(0.0, alpha=1.0), np.arange(10)))), 0*np.arange(10))
assert np.allclose(list(map(float, map(EMA(0.0, alpha=0.0), np.arange(10)))), 1*np.arange(10))
