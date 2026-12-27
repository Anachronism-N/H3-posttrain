"""Bounded, opt-in intra-clip parallelism. Collect receipts in logical order."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from threading import BoundedSemaphore
from dataclasses import dataclass
from time import perf_counter

RECEIPTS = ContextVar('receipts', default=None)
TIMINGS = ContextVar('timings', default=None)
POOL = ContextVar('pool', default=None)
GATE = ContextVar('gate', default=None)


@dataclass(frozen=True)
class Policy:
    prune: bool = False
    direct_local: bool = False
    direct_grammar: bool = False

    def thinking(self, stage, requested):
        if self.direct_local and stage.startswith('local34F'):
            return False
        if self.direct_grammar and stage == 'language32':
            return False
        return requested


POLICY = ContextVar('policy', default=Policy())


@contextmanager
def jobs(request_workers, policy):
    """Return a wrapper for clip jobs. A single pool and HTTP cap serve all clips."""
    if request_workers < 0:
        raise ValueError('request_workers must be non-negative')
    gate = BoundedSemaphore(request_workers) if request_workers else None
    with (ThreadPoolExecutor(request_workers) if request_workers > 1 else nullcontext()) as pool:
        def run(fn, *args, **kwargs):
            def invoke():
                POOL.set(pool)
                GATE.set(gate)
                POLICY.set(policy)
                return fn(*args, **kwargs)
            return copy_context().run(invoke)
        yield run


def ordered(fn, items):
    """Fork receipts per independent task. Never nest pools or share mutable lists."""
    pool = POOL.get()
    if pool is None:
        return [fn(item) for item in items]

    def invoke(item):
        POOL.set(None)
        RECEIPTS.set([])
        TIMINGS.set([])
        result = fn(item)
        return result, RECEIPTS.get(), TIMINGS.get()

    futures = [pool.submit(copy_context().run, invoke, item) for item in items]
    # Do not leave background writes racing a subsequent resume after an error.
    wait(futures)
    results = []
    for future in futures:
        value, paths, times = future.result()
        if RECEIPTS.get() is not None:
            RECEIPTS.get().extend(paths)
        if TIMINGS.get() is not None:
            TIMINGS.get().extend(times)
        results.append(value)
    return results


@contextmanager
def timed_attempt(stage, path):
    start = perf_counter()
    blocked = path.with_suffix('.blocked')
    cached = path.exists() or blocked.exists()
    try:
        yield
    finally:
        if TIMINGS.get() is not None:
            TIMINGS.get().append(dict(
                stage=stage, path=blocked.name if blocked.exists() else path.name,
                cached=cached, elapsed_s=round(perf_counter()-start, 6)))


def http_slot():
    return GATE.get() or nullcontext()
