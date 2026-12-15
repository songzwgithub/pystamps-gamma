"""Bounded outer-task threads, one owner of HDF5 and nested BLAS limits.

This controls estimated algorithm workspace, not process RSS or OS page cache.
Use one pool at a time in a workflow; threadpoolctl changes process-wide limits.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.util import find_spec
import os


@dataclass(frozen=True, slots=True)
class ParallelPlan:
    requested: str
    workers: int
    remaining_bytes: int
    blas_threads: int
    reason: str


def plan_parallel(budget, *, fixed_bytes, per_worker_bytes, min_shared_bytes,
                  max_tasks, backend='auto'):
    if backend not in ('auto', 'serial', 'threads'):
        raise ValueError('parallel_backend must be auto, serial or threads')
    if any(type(x) is not int or x < 0 for x in (fixed_bytes, min_shared_bytes)) or type(per_worker_bytes) is not int or per_worker_bytes < 1 or type(max_tasks) is not int or max_tasks < 1:
        raise ValueError('invalid parallel workspace estimate')
    available=budget.work_bytes-fixed_bytes-min_shared_bytes
    capacity=available//per_worker_bytes
    if capacity < 1:
        raise MemoryError('one kernel worker plus shared arrays exceeds work_mib')
    affinity=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    cap=min(budget.cpu_threads, affinity, capacity, max_tasks)
    controlled=find_spec('threadpoolctl') is not None
    if backend=='threads' and not controlled:
        raise RuntimeError('threads backend requires threadpoolctl; install the parallel extra')
    if backend=='serial': workers=1; reason='explicit_serial'
    elif not controlled: workers=1; reason='threadpoolctl_unavailable'
    else: workers=cap; reason='bounded_by_cpu_memory_and_tasks'
    # One BLAS/OpenMP thread per outer task; no hidden inner thread multiplication.
    # Zero means no limiter available, rather than a claimed actual thread count.
    blas=1 if controlled else 0
    return ParallelPlan(backend,workers,budget.work_bytes-fixed_bytes-workers*per_worker_bytes,blas,reason)


class ParallelTasks:
    """Ordered map; caller owns arrays and writes all HDF5 on the main thread.

    Inputs/results must be bounded by the caller's row block or tile size.
    Exceptions propagate before output publication. No nested process pool.
    """
    def __init__(self, plan):
        self.plan=plan; self._stack=None; self._pool=None

    def __enter__(self):
        if self._stack is not None: raise RuntimeError('parallel context already active')
        stack=ExitStack()
        try:
            if self.plan.blas_threads:
                from threadpoolctl import threadpool_limits
                stack.enter_context(threadpool_limits(limits=self.plan.blas_threads))
            if self.plan.workers>1:
                self._pool=stack.enter_context(ThreadPoolExecutor(max_workers=self.plan.workers,thread_name_prefix='pystamps-kernel'))
            self._stack=stack
            return self
        except BaseException:
            stack.close(); raise

    def __exit__(self, *exc):
        stack=self._stack; self._stack=None; self._pool=None
        return stack.__exit__(*exc)

    def map(self, fn, items):
        if self._stack is None: raise RuntimeError('parallel context not active')
        return map(fn,items) if self._pool is None else self._pool.map(fn,items)

    def metadata(self):
        return dict(parallel_backend=self.plan.requested,parallel_workers=self.plan.workers,
                    parallel_blas_threads=self.plan.blas_threads,parallel_reason=self.plan.reason)
