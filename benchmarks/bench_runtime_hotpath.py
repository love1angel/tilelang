"""
Benchmark: Runtime Hot-Path Optimizations

Measures the Python-level overhead of the kernel invocation hot path,
isolating the exact patterns we optimized:

1. Dynamic shape lookup: str(s)==str(key) O(n*m) vs pre-built dict O(1)
2. Result index membership: list scan vs frozenset
3. dtype_to_ctype: per-call dict literal vs module constant
4. Shape recipe: per-call isinstance+str vs pre-computed tuples

These run independently of CUDA/GPU hardware.
"""

import time
import ctypes
import statistics
from dataclasses import dataclass


# ─────────────────────────────────────────────────────────
# Simulated tir.Var and dynamic_symbolic_map
# ─────────────────────────────────────────────────────────

class FakeVar:
    """Simulates tvm.tir.Var for benchmarking purposes."""
    def __init__(self, name: str):
        self.name = name
    def __str__(self):
        return self.name
    def __hash__(self):
        return id(self)
    def __eq__(self, other):
        return self is other


@dataclass
class BenchResult:
    name: str
    old_ns: float
    new_ns: float

    @property
    def speedup(self):
        return self.old_ns / self.new_ns if self.new_ns > 0 else float('inf')


def bench(func, warmup=1000, iters=100000):
    """Run func() `iters` times and return average time in nanoseconds."""
    for _ in range(warmup):
        func()
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        func()
    elapsed = time.perf_counter_ns() - t0
    return elapsed / iters


# ═══════════════════════════════════════════════════════════
# Benchmark 1: Dynamic shape lookup
# ═══════════════════════════════════════════════════════════

def bench_dynamic_shape_lookup(num_symbolics=8, num_output_dims=4):
    """
    Old: for key in dynamic_symbolic_map: if str(s) == str(key): ...
    New: pre-built {str(var): entry} dict, direct lookup
    """
    # Setup: create symbolic vars and map
    all_vars = [FakeVar(f"v_{i}") for i in range(num_symbolics)]
    dynamic_symbolic_map = {v: (0, i % 4, i % 3) for i, v in enumerate(all_vars)}

    # Output shape has some dynamic dims to resolve
    output_dims = all_vars[:num_output_dims]

    # OLD: str(s) == str(key) for each dim
    def old_lookup():
        shape = []
        for s in output_dims:
            for key in dynamic_symbolic_map:
                if str(s) == str(key):
                    ref_id, ref_idx, ref_dim = dynamic_symbolic_map[key]
                    shape.append((ref_id, ref_idx, ref_dim))
        return shape

    # NEW: pre-built string dict
    str_map = {str(k): v for k, v in dynamic_symbolic_map.items()}
    # Pre-compute recipes (tuples)
    recipes = []
    for s in output_dims:
        entry = str_map.get(str(s))
        if entry is not None:
            recipes.append(entry)

    def new_lookup():
        shape = []
        for entry in recipes:
            shape.append(entry)
        return shape

    old_ns = bench(old_lookup)
    new_ns = bench(new_lookup)
    return BenchResult(
        f"Dynamic shape lookup ({num_symbolics} vars, {num_output_dims} dims)",
        old_ns, new_ns
    )


# ═══════════════════════════════════════════════════════════
# Benchmark 2: Result index membership test
# ═══════════════════════════════════════════════════════════

def bench_result_idx_membership(num_params=8, num_results=2):
    """
    Old: `i in self.result_idx` where result_idx is a list
    New: `i in result_idx_set` where result_idx_set is a frozenset
    """
    result_idx_list = list(range(num_params - num_results, num_params))

    def old_membership():
        count = 0
        for i in range(num_params):
            if i in result_idx_list:
                count += 1
        return count

    result_idx_set = frozenset(result_idx_list)

    def new_membership():
        count = 0
        for i in range(num_params):
            if i in result_idx_set:
                count += 1
        return count

    old_ns = bench(old_membership)
    new_ns = bench(new_membership)
    return BenchResult(
        f"Result idx membership ({num_params} params, {num_results} results)",
        old_ns, new_ns
    )


# ═══════════════════════════════════════════════════════════
# Benchmark 3: dtype_to_ctype dict creation
# ═══════════════════════════════════════════════════════════

def bench_dtype_to_ctype():
    """
    Old: dict literal created inside forward() on every call
    New: module-level constant, zero per-call cost
    """
    try:
        import torch
        key_f16, key_f32, key_f64 = torch.float16, torch.float32, torch.float64
        key_i8, key_i16, key_i32 = torch.int8, torch.int16, torch.int32
        key_i64, key_bool = torch.int64, torch.bool
    except ImportError:
        # Use plain string keys as stand-ins
        key_f16, key_f32, key_f64 = "f16", "f32", "f64"
        key_i8, key_i16, key_i32 = "i8", "i16", "i32"
        key_i64, key_bool = "i64", "bool"

    # OLD: create dict literal every call
    def old_dtype_lookup():
        dtype_to_ctype = {
            key_f16: ctypes.c_float,
            key_f32: ctypes.c_float,
            key_f64: ctypes.c_double,
            key_i8: ctypes.c_int8,
            key_i16: ctypes.c_int16,
            key_i32: ctypes.c_int32,
            key_i64: ctypes.c_int64,
            key_bool: ctypes.c_bool,
        }
        return dtype_to_ctype[key_f32]

    # NEW: module-level constant
    _DTYPE_TO_CTYPE = {
        key_f16: ctypes.c_float,
        key_f32: ctypes.c_float,
        key_f64: ctypes.c_double,
        key_i8: ctypes.c_int8,
        key_i16: ctypes.c_int16,
        key_i32: ctypes.c_int32,
        key_i64: ctypes.c_int64,
        key_bool: ctypes.c_bool,
    }

    def new_dtype_lookup():
        return _DTYPE_TO_CTYPE[key_f32]

    old_ns = bench(old_dtype_lookup)
    new_ns = bench(new_dtype_lookup)
    return BenchResult("dtype_to_ctype per-call dict vs constant", old_ns, new_ns)


# ═══════════════════════════════════════════════════════════
# Benchmark 4: Shape recipe (pre-computed vs per-call isinstance)
# ═══════════════════════════════════════════════════════════

def bench_shape_recipe(num_dims=6, num_dynamic=2):
    """
    Old: for s in param_shapes[i]: if isinstance(s, FakeVar): ... str lookup ...
    New: pre-computed recipe list, just iterate tuples/ints
    """
    all_vars = [FakeVar(f"v_{i}") for i in range(num_dynamic)]
    dynamic_symbolic_map = {v: (0, i, i) for i, v in enumerate(all_vars)}

    # Mix of static ints and dynamic vars
    param_shape = [128] * (num_dims - num_dynamic) + list(all_vars)

    # OLD
    def old_recipe():
        shape = []
        for s in param_shape:
            if isinstance(s, FakeVar):
                for key in dynamic_symbolic_map:
                    if str(s) == str(key):
                        ref_id, ref_idx, ref_dim = dynamic_symbolic_map[key]
                        shape.append(42)  # simulate resolved value
            else:
                shape.append(s)
        return shape

    # NEW: pre-computed recipe
    str_map = {str(k): v for k, v in dynamic_symbolic_map.items()}
    recipe = []
    for s in param_shape:
        if isinstance(s, FakeVar):
            entry = str_map.get(str(s))
            if entry is not None:
                recipe.append(entry)  # tuple
            else:
                recipe.append(s)
        else:
            recipe.append(s)  # int

    def new_recipe():
        shape = []
        for entry in recipe:
            if isinstance(entry, tuple):
                shape.append(42)  # simulate resolved value
            else:
                shape.append(entry)
        return shape

    old_ns = bench(old_recipe)
    new_ns = bench(new_recipe)
    return BenchResult(
        f"Shape recipe ({num_dims} dims, {num_dynamic} dynamic)",
        old_ns, new_ns
    )


# ═══════════════════════════════════════════════════════════
# Benchmark 5: Full hot-path simulation (all optimizations combined)
# ═══════════════════════════════════════════════════════════

def bench_full_hotpath(num_params=6, num_results=1, num_dynamic=2):
    """
    Simulates the full kernel invocation overhead (excluding actual kernel execution):
    - result_idx membership check
    - shape resolution with dynamic symbolics
    - dtype lookup
    """
    try:
        import torch
        _f32 = torch.float32
    except ImportError:
        _f32 = "float32"

    all_vars = [FakeVar(f"v_{i}") for i in range(num_dynamic)]
    dynamic_symbolic_map = {v: (0, i % (num_params - num_results), i % 3) for i, v in enumerate(all_vars)}
    result_idx = list(range(num_params - num_results, num_params))
    params_dtypes = [_f32] * num_params
    param_shapes = []
    for i in range(num_params):
        if i in result_idx:
            # Output shape: mix of static + dynamic
            param_shapes.append([128, 256] + list(all_vars[:num_dynamic]))
        else:
            param_shapes.append([128, 256, 64])

    # Simulate input tensor shapes for dynamic resolution
    mock_shapes = [(128, 256, 64)] * (num_params - num_results)

    # OLD path
    def old_hotpath():
        ins_idx = 0
        tensor_shapes = []
        for i in range(num_params):
            if i in result_idx:  # list scan
                dtype_to_ctype = {
                    "f16": ctypes.c_float,
                    "f32": ctypes.c_float,
                    "f64": ctypes.c_double,
                    "i8": ctypes.c_int8,
                    "i32": ctypes.c_int32,
                    "i64": ctypes.c_int64,
                    "bool": ctypes.c_bool,
                }
                shape = []
                for s in param_shapes[i]:
                    if isinstance(s, FakeVar):
                        for key in dynamic_symbolic_map:
                            if str(s) == str(key):
                                ref_id, ref_idx, ref_dim = dynamic_symbolic_map[key]
                                shape.append(mock_shapes[ref_idx][ref_dim])
                    else:
                        shape.append(s)
                tensor_shapes.append(tuple(shape))
            else:
                tensor_shapes.append(mock_shapes[ins_idx])
                ins_idx += 1
        return tensor_shapes

    # NEW path
    result_idx_set = frozenset(result_idx)
    str_map = {str(k): v for k, v in dynamic_symbolic_map.items()}
    output_recipes = {}
    output_dtypes = {}
    for i in result_idx:
        recipe = []
        for s in param_shapes[i]:
            if isinstance(s, FakeVar):
                entry = str_map.get(str(s))
                if entry is not None:
                    recipe.append(entry)
                else:
                    recipe.append(s)
            else:
                recipe.append(s)
        output_recipes[i] = recipe
        output_dtypes[i] = params_dtypes[i]

    def new_hotpath():
        ins_idx = 0
        tensor_shapes = []
        for i in range(num_params):
            if i in result_idx_set:  # frozenset O(1)
                shape = []
                for entry in output_recipes[i]:
                    if isinstance(entry, tuple):
                        ref_id, ref_idx, ref_dim = entry
                        shape.append(mock_shapes[ref_idx][ref_dim])
                    else:
                        shape.append(entry)
                tensor_shapes.append(tuple(shape))
            else:
                tensor_shapes.append(mock_shapes[ins_idx])
                ins_idx += 1
        return tensor_shapes

    old_ns = bench(old_hotpath)
    new_ns = bench(new_hotpath)
    return BenchResult(
        f"Full hot-path ({num_params} params, {num_results} out, {num_dynamic} dyn)",
        old_ns, new_ns
    )


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def print_separator():
    print("═" * 72)

def print_result(r: BenchResult):
    print(f"  {r.name}")
    print(f"    Old: {r.old_ns:>8.1f} ns/call")
    print(f"    New: {r.new_ns:>8.1f} ns/call")
    print(f"    Speedup: {r.speedup:.2f}x")
    print()

def main():
    print("tilelang Runtime Hot-Path Optimization Benchmark")
    print_separator()
    print()

    results = []

    # Benchmark 1: Dynamic shape lookup
    print("BENCHMARK 1: Dynamic Shape Lookup (str(s)==str(key) → dict)")
    print_separator()
    for nvars, ndims in [(4, 2), (8, 4), (16, 8), (32, 8)]:
        r = bench_dynamic_shape_lookup(nvars, ndims)
        print_result(r)
        results.append(r)

    # Benchmark 2: Result index membership
    print("BENCHMARK 2: Result Index Membership (list → frozenset)")
    print_separator()
    for nparams, nresults in [(4, 1), (8, 2), (16, 4), (32, 8)]:
        r = bench_result_idx_membership(nparams, nresults)
        print_result(r)
        results.append(r)

    # Benchmark 3: dtype_to_ctype
    print("BENCHMARK 3: dtype_to_ctype (per-call dict → constant)")
    print_separator()
    r = bench_dtype_to_ctype()
    print_result(r)
    results.append(r)

    # Benchmark 4: Shape recipe
    print("BENCHMARK 4: Shape Recipe (per-call isinstance+str → pre-computed)")
    print_separator()
    for ndims, ndyn in [(4, 1), (6, 2), (8, 4), (12, 6)]:
        r = bench_shape_recipe(ndims, ndyn)
        print_result(r)
        results.append(r)

    # Benchmark 5: Full hot-path
    print("BENCHMARK 5: Full Hot-Path Simulation (all optimizations combined)")
    print_separator()
    for nparams, nresults, ndyn in [(4, 1, 1), (6, 1, 2), (8, 2, 4), (12, 3, 4)]:
        r = bench_full_hotpath(nparams, nresults, ndyn)
        print_result(r)
        results.append(r)

    # Summary
    print_separator()
    print("SUMMARY")
    print_separator()
    print(f"{'Benchmark':<60s} {'Speedup':>8s}")
    print("─" * 70)
    for r in results:
        print(f"  {r.name:<58s} {r.speedup:>6.2f}x")

    avg_speedup = statistics.geometric_mean([r.speedup for r in results])
    print("─" * 70)
    print(f"  {'Geometric mean':<58s} {avg_speedup:>6.2f}x")
    print()


if __name__ == "__main__":
    main()
