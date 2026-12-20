from functools import wraps
from typing import Callable, TypeVar, cast


class FailedFunctionCall(Exception):
    pass


T = TypeVar('T', bound=Callable)
def arguments_in_traceback(f: T | None = None, *, exceptions=Exception, raise_as=FailedFunctionCall) -> T:
    def deco(f: T) -> T:
        @wraps(f)
        def inner(*args, **kwds):
            try:
                return f(*args, **kwds)
            except exceptions as e:
                raise raise_as((f, args, kwds)) from e
        return cast(T, inner)
    return cast(T, deco if f is None else deco(f))
