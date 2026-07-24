"""
CPU & Memory Optimization Lab
Benchmarks plain Python loops against NumPy vectorization on a set of
representative numerical workloads, and profiles the vectorized version
with cProfile to see where time is actually spent.

Run:
    python3 benchmark.py
"""

import cProfile
import io
import pstats
import time
from functools import wraps

import numpy as np


def timed(func):
    """Decorator that measures wall-clock execution time of `func`."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        return result, elapsed
    return wrapper


# ---------------------------------------------------------------------------
# Workload 1: element-wise operation on a large array (a*a + b)
# ---------------------------------------------------------------------------

@timed
def elementwise_loop(a, b):
    n = len(a)
    result = [0.0] * n
    for i in range(n):
        result[i] = a[i] * a[i] + b[i]
    return result


@timed
def elementwise_numpy(a, b):
    return a * a + b


# ---------------------------------------------------------------------------
# Workload 2: dot product of two vectors
# ---------------------------------------------------------------------------

@timed
def dot_product_loop(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


@timed
def dot_product_numpy(a, b):
    return np.dot(a, b)


# ---------------------------------------------------------------------------
# Workload 3: matrix multiplication (n x n)
# ---------------------------------------------------------------------------

@timed
def matmul_loop(A, B, n):
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


@timed
def matmul_numpy(A, B):
    return A @ B


def run_benchmarks():
    print("=== CPU & Memory Optimization Lab: Python loops vs NumPy vectorization ===\n")

    rng = np.random.default_rng(42)

    # Workload 1
    n1 = 500_000
    a = rng.random(n1)
    b = rng.random(n1)
    _, t_loop = elementwise_loop(a.tolist(), b.tolist())
    _, t_numpy = elementwise_numpy(a, b)
    speedup1 = t_loop / t_numpy
    print(f"[Elementwise a*a+b, n={n1:,}]")
    print(f"  pure Python loop : {t_loop:.4f}s")
    print(f"  NumPy vectorized : {t_numpy:.4f}s")
    print(f"  speedup          : {speedup1:.1f}x\n")

    # Workload 2
    n2 = 1_000_000
    a2 = rng.random(n2)
    b2 = rng.random(n2)
    _, t_loop2 = dot_product_loop(a2.tolist(), b2.tolist())
    _, t_numpy2 = dot_product_numpy(a2, b2)
    speedup2 = t_loop2 / t_numpy2
    print(f"[Dot product, n={n2:,}]")
    print(f"  pure Python loop : {t_loop2:.4f}s")
    print(f"  NumPy vectorized : {t_numpy2:.4f}s")
    print(f"  speedup          : {speedup2:.1f}x\n")

    # Workload 3 (kept small: O(n^3) triple loop gets very slow very fast)
    n3 = 60
    A3 = rng.random((n3, n3))
    B3 = rng.random((n3, n3))
    _, t_loop3 = matmul_loop(A3.tolist(), B3.tolist(), n3)
    _, t_numpy3 = matmul_numpy(A3, B3)
    speedup3 = t_loop3 / t_numpy3
    print(f"[Matrix multiplication, {n3}x{n3}]")
    print(f"  pure Python loop : {t_loop3:.4f}s")
    print(f"  NumPy vectorized : {t_numpy3:.4f}s")
    print(f"  speedup          : {speedup3:.1f}x\n")

    best_speedup = max(speedup1, speedup2, speedup3)
    print(f"Best observed speedup in this run: {best_speedup:.1f}x "
          f"(NumPy relies on contiguous memory buffers and vectorized C/BLAS "
          f"routines instead of per-element Python bytecode interpretation).")
    return a, b


def profile_vectorized_workload(a, b):
    print("\n=== cProfile: where does the vectorized workload spend its time? ===\n")
    profiler = cProfile.Profile()
    profiler.enable()

    for _ in range(200):
        elementwise_numpy.__wrapped__(a, b)
        dot_product_numpy.__wrapped__(a, b)

    profiler.disable()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(10)
    print(stream.getvalue())


if __name__ == "__main__":
    a, b = run_benchmarks()
    profile_vectorized_workload(a, b)
