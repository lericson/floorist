import os
from contextlib import nullcontext
import warnings
from concurrent.futures import (ProcessPoolExecutor, ThreadPoolExecutor,
                                as_completed)


def tqdm(it, *a, **kw):
    try:
        from tqdm import tqdm as actual
    except ImportError:
        warnings.warn('tqdm not installed!')
        return it
    else:
        return actual(it, *a, **kw)


_cpu_count = os.cpu_count()
if _cpu_count is None:
    raise RuntimeError('cannot determine the number of CPUs')
default_max_workers = _cpu_count*3//4 + 1


def execute_seq(jobs, *, print_progress=True):
    if print_progress:
        jobs = tqdm(jobs)
    return [f(*a) for f, *a in jobs]


def execute_many(jobs, *, max_workers=None, pool_type='thread', print_progress=True, executor=None):
    "Run jobs in a new pool of *pool_type*, or in *executor* if given (not shut down after)"

    if multi_disabled():
        return execute_seq(jobs, print_progress=print_progress)

    max_workers = default_max_workers if max_workers is None else max_workers

    n = len(jobs)

    pool_cls = {'process': ProcessPoolExecutor,
                'thread': ThreadPoolExecutor}[pool_type]

    with (pool_cls(max_workers=max_workers) if executor is None else nullcontext(executor)) as executor:

        futs = {executor.submit(f, *args): i for (i, (f, *args)) in enumerate(jobs)}
        completed = as_completed(futs)
        res = [None]*n

        if print_progress:
            completed = tqdm(completed, total=n)

        for fut in completed:
            i = futs[fut]
            try:
                res_i = fut.result()
            except Exception:
                print(f'{jobs[i]} failed')
                import traceback
                traceback.print_exc()
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                res[i] = res_i

    return res


def execute_ordered(jobs, *, executor, max_pending=None, print_progress=True):
    """Yield results of *jobs* in order as they finish in *executor*. At most
    *max_pending* jobs (default: twice the workers) are queued or finished but
    not yet yielded, which bounds memory. Exceptions propagate."""

    if multi_disabled():
        yield from (f(*a) for f, *a in (tqdm(jobs) if print_progress else jobs))
        return

    from collections import deque
    max_workers = getattr(executor, '_max_workers', default_max_workers)
    max_pending = 2*max_workers if max_pending is None else max_pending
    jobs_it     = iter(jobs)
    pending     = deque()
    pbar        = tqdm(None, total=len(jobs)) if print_progress else None

    try:
        while True:
            while len(pending) < max_pending and (job := next(jobs_it, None)) is not None:
                f, *args = job
                pending.append(executor.submit(f, *args))
            if not pending:
                break
            result = pending.popleft().result()
            if pbar is not None:
                pbar.update()
            yield result
    finally:
        for fut in pending:
            fut.cancel()
        if pbar is not None:
            pbar.close()


def multi_disabled():
    return bool(os.environ.get('DISABLE_EXECUTE_MANY'))


def force_single():
    os.environ['DISABLE_EXECUTE_MANY'] = 'yes'


def multi_map(f, *its, **kw):
    return execute_many([(f, args) for args in zip(*its)], **kw)
