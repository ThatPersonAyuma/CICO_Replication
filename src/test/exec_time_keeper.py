# This file contains Global Variables That will be used to callculate Exec Time of the Pipeline
# This is done this way to exclude time needed for open file, preprocessing, etc.
import time
from contextlib import contextmanager

class ExecutionTimer:
    """Menyimpan dan menghitung total durasi eksekusi algoritma."""

    _total_time: float = 0.0

    @classmethod
    def restart(cls) -> None:
        cls._total_time = 0.0

    @classmethod
    def add(cls, duration: float) -> None:
        cls._total_time += duration

    @classmethod
    def get(cls) -> float:
        return cls._total_time

    @classmethod
    @contextmanager
    def measure(cls):
        """Mengukur blok kode dan otomatis menambahkannya ke total waktu."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            cls.add(elapsed)

