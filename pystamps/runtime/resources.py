"""Explicit resource budgets for block-oriented algorithms."""
from __future__ import annotations
from dataclasses import dataclass
import os

@dataclass(frozen=True, slots=True)
class ResourceBudget:
    cpu_threads: int
    work_bytes: int

    def __post_init__(self):
        if self.cpu_threads < 1 or self.work_bytes < 1:
            raise ValueError("positive CPU and memory budgets required")

    @classmethod
    def detect(cls, *, cpu_threads: int | None = None,
               work_bytes: int = 256 * 1024**2) -> ResourceBudget:
        # Explicit working-set budget; not a claim about available system RAM.
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        if cpu_threads is not None and cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        return cls(min(n, cpu_threads) if cpu_threads is not None else n, work_bytes)

    def block_rows(self, *, total_rows: int, bytes_per_row: int,
                   concurrent_blocks: int = 1) -> int:
        if total_rows < 0 or bytes_per_row < 1 or concurrent_blocks < 1:
            raise ValueError("invalid block dimensions")
        if total_rows == 0:
            return 0
        rows = self.work_bytes // (bytes_per_row * concurrent_blocks)
        if rows < 1:
            raise MemoryError("one row exceeds the declared working-set budget")
        return min(total_rows, rows)
