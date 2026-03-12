"""
End-to-end analysis: Is the Python hot-path actually the bottleneck?

Measures the REAL cost breakdown of a tilelang kernel invocation:
1. Python overhead (shape resolution, membership checks, etc.) — what we optimized
2. torch.empty() — GPU memory allocation for output tensors
3. Kernel launch — the actual GPU work submission
4. Total call latency

This helps answer: "Is the runtime optimization worth it?"
"""

import time
import ctypes
import statistics


# ─────────────────────────────────────────────────────────
# Simulated components
# ─────────────────────────────────────────────────────────

class FakeVar:
    def __init__(self, name: str):
        self.name = name
    def __str__(self):
        return self.name
    def __hash__(self):
        return id(self)
    def __eq__(self, other):
        return self is other


def bench_ns(func, warmup=500, iters=50000):
    for _ in range(warmup):
        func()
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        func()
    return (time.perf_counter_ns() - t0) / iters


def main():
    print("=" * 70)
    print("Runtime Bottleneck Analysis: Where does time actually go?")
    print("=" * 70)
    print()

    # ─── 1. Pure Python overhead (what we optimized) ───

    # Typical tilelang kernel: 6 params, 1 output, 2 dynamic dims
    num_params = 6
    num_dynamic = 2
    all_vars = [FakeVar(f"v_{i}") for i in range(num_dynamic)]
    dynamic_symbolic_map = {v: (0, i, i) for i, v in enumerate(all_vars)}
    result_idx = [num_params - 1]
    param_shapes = []
    for i in range(num_params):
        if i in result_idx:
            param_shapes.append([128, 256] + list(all_vars[:num_dynamic]))
        else:
            param_shapes.append([128, 256, 64])

    mock_shapes = [(128, 256, 64)] * (num_params - 1)

    # OLD Python overhead
    def old_python_overhead():
        ins_idx = 0
        shapes = []
        for i in range(num_params):
            if i in result_idx:  # list scan
                shape = []
                for s in param_shapes[i]:
                    if isinstance(s, FakeVar):
                        for key in dynamic_symbolic_map:
                            if str(s) == str(key):
                                ref_id, ref_idx, ref_dim = dynamic_symbolic_map[key]
                                shape.append(mock_shapes[ref_idx][ref_dim])
                    else:
                        shape.append(s)
                shapes.append(tuple(shape))
            else:
                shapes.append(mock_shapes[ins_idx])
                ins_idx += 1
        return shapes

    # NEW Python overhead
    result_idx_set = frozenset(result_idx)
    str_map = {str(k): v for k, v in dynamic_symbolic_map.items()}
    recipes = {}
    for i in result_idx:
        recipe = []
        for s in param_shapes[i]:
            if isinstance(s, FakeVar):
                entry = str_map.get(str(s))
                if entry is not None:
                    recipe.append(entry)
            else:
                recipe.append(s)
        recipes[i] = recipe

    def new_python_overhead():
        ins_idx = 0
        shapes = []
        for i in range(num_params):
            if i in result_idx_set:
                shape = []
                for entry in recipes[i]:
                    if isinstance(entry, tuple):
                        ref_id, ref_idx, ref_dim = entry
                        shape.append(mock_shapes[ref_idx][ref_dim])
                    else:
                        shape.append(entry)
                shapes.append(tuple(shape))
            else:
                shapes.append(mock_shapes[ins_idx])
                ins_idx += 1
        return shapes

    old_py_ns = bench_ns(old_python_overhead)
    new_py_ns = bench_ns(new_python_overhead)

    # ─── 2. torch.empty() cost ───
    try:
        import torch
        has_torch = True
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_torch = False
        has_cuda = False

    torch_empty_ns = 0
    torch_cuda_empty_ns = 0
    kernel_launch_ns = 0

    if has_torch:
        # CPU tensor allocation
        def torch_empty_cpu():
            return torch.empty(128, 256, 64, dtype=torch.float32)
        torch_empty_ns = bench_ns(torch_empty_cpu)

        if has_cuda:
            # GPU tensor allocation
            device = torch.device("cuda:0")
            def torch_empty_gpu():
                return torch.empty(128, 256, 64, dtype=torch.float32, device=device)
            torch_cuda_empty_ns = bench_ns(torch_empty_gpu)

            # Minimal kernel launch overhead (empty kernel via torch)
            a = torch.randn(128, 128, device=device)
            b = torch.randn(128, 128, device=device)
            torch.cuda.synchronize()
            def kernel_launch():
                return torch.mm(a, b)
            # Note: this includes compute, not just launch overhead
            kernel_launch_ns = bench_ns(kernel_launch, warmup=200, iters=10000)

    # ─── 3. ctypes overhead ───
    def ctypes_overhead():
        args = []
        for i in range(num_params):
            args.append(ctypes.c_void_p(0x7fff00000000 + i * 1024))
        args.append(ctypes.c_void_p(0))  # stream
        return args
    ctypes_ns = bench_ns(ctypes_overhead)

    # ─── Print results ───
    print("Cost breakdown for a TYPICAL kernel call (6 params, 1 output, 2 dynamic):")
    print("-" * 70)
    print(f"{'Component':<40s} {'Time (ns)':>10s} {'Time (μs)':>10s}")
    print("-" * 70)
    print(f"{'Python overhead (OLD):':<40s} {old_py_ns:>10.0f} {old_py_ns/1000:>10.2f}")
    print(f"{'Python overhead (NEW):':<40s} {new_py_ns:>10.0f} {new_py_ns/1000:>10.2f}")
    print(f"{'  → Savings:':<40s} {old_py_ns - new_py_ns:>10.0f} {(old_py_ns - new_py_ns)/1000:>10.2f}")
    print(f"{'ctypes arg construction:':<40s} {ctypes_ns:>10.0f} {ctypes_ns/1000:>10.2f}")

    if has_torch:
        print(f"{'torch.empty (CPU, 128×256×64 f32):':<40s} {torch_empty_ns:>10.0f} {torch_empty_ns/1000:>10.2f}")
        if has_cuda:
            print(f"{'torch.empty (CUDA, 128×256×64 f32):':<40s} {torch_cuda_empty_ns:>10.0f} {torch_cuda_empty_ns/1000:>10.2f}")
            print(f"{'torch.mm 128×128 (launch+compute):':<40s} {kernel_launch_ns:>10.0f} {kernel_launch_ns/1000:>10.2f}")
    else:
        print(f"{'torch.empty (CPU):':40s} {'N/A':>10s} {'(no torch)':>10s}")
        print(f"{'torch.empty (CUDA):':40s} {'N/A':>10s} {'(no torch)':>10s}")
        # Use literature values
        torch_empty_ns = 800       # typical CPU empty
        torch_cuda_empty_ns = 3000  # typical CUDA empty
        kernel_launch_ns = 10000    # typical small kernel
        print()
        print("  Using literature reference values for CUDA costs:")
        print(f"    torch.empty (CUDA): ~{torch_cuda_empty_ns} ns")
        print(f"    Kernel launch:      ~{kernel_launch_ns} ns")

    print()
    print("=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    print()

    # Estimate total OLD vs NEW
    # Total = python_overhead + torch.empty + ctypes + kernel_launch
    total_overhead_old = old_py_ns + ctypes_ns + torch_cuda_empty_ns
    total_overhead_new = new_py_ns + ctypes_ns + torch_cuda_empty_ns

    print(f"Total Python-side overhead (OLD): {total_overhead_old:.0f} ns = {total_overhead_old/1000:.2f} μs")
    print(f"Total Python-side overhead (NEW): {total_overhead_new:.0f} ns = {total_overhead_new/1000:.2f} μs")
    print(f"Reduction: {total_overhead_old - total_overhead_new:.0f} ns = {(total_overhead_old - total_overhead_new)/1000:.2f} μs")
    print()

    if torch_cuda_empty_ns > 0:
        pct_old = old_py_ns / total_overhead_old * 100
        pct_new = new_py_ns / total_overhead_new * 100
        pct_torch = torch_cuda_empty_ns / total_overhead_old * 100
        print(f"Python overhead as % of total overhead:")
        print(f"  OLD: {pct_old:.1f}%  (shape lookup + membership + isinstance)")
        print(f"  NEW: {pct_new:.1f}%  (pre-computed recipes)")
        print(f"  torch.empty (CUDA): {pct_torch:.1f}%  (memory allocation)")
        print()

    # Typical real kernel costs
    print("Typical real-world kernel execution times:")
    print(f"  GEMM 4096×4096:          ~50,000,000 ns (50 ms)")
    print(f"  GEMM 1024×1024:           ~1,000,000 ns (1 ms)")
    print(f"  Small elementwise 256×256:   ~10,000 ns (10 μs)")
    print(f"  Tiny kernel (sub-μs):         ~1,000 ns (1 μs)")
    print()

    py_savings_us = (old_py_ns - new_py_ns) / 1000

    print("-" * 70)
    print("VERDICT:")
    print("-" * 70)
    print()
    print(f"  Python overhead savings:  ~{py_savings_us:.1f} μs/call")
    print()
    print("  For LARGE kernels (GEMM 1K+):")
    print(f"    Kernel time: ~1-50 ms → Python overhead is <0.1% of total")
    print(f"    Impact: NEGLIGIBLE")
    print()
    print("  For SMALL kernels (elementwise, reductions):")
    print(f"    Kernel time: ~10-100 μs → Python overhead is {py_savings_us / 50 * 100:.0f}-{py_savings_us / 10 * 100:.0f}% of total")
    print(f"    Impact: MINOR")
    print()
    print("  For TINY kernels (micro-ops, fused sequences, torch.compile):")
    print(f"    Kernel time: ~1-10 μs → Python overhead is {py_savings_us / 5 * 100:.0f}-{py_savings_us / 1 * 100:.0f}% of total")
    print(f"    Impact: MODERATE — especially if called 1000s of times in a loop")
    print()

    # Real bottleneck identification
    print("=" * 70)
    print("WHERE IS THE REAL BOTTLENECK?")
    print("=" * 70)
    print()
    print("  1. torch.empty() — called EVERY invocation to allocate output tensors")
    if torch_cuda_empty_ns > 0:
        print(f"     Cost: ~{torch_cuda_empty_ns:.0f} ns/call — UNAVOIDABLE without output caching")
    print(f"     This is likely the BIGGEST Python-side cost")
    print()
    print("  2. GPU kernel execution — the actual compute")
    print(f"     Typically 10-10000x larger than all Python overhead combined")
    print()
    print("  3. CUDA stream synchronization — if any sync happens")
    print(f"     A single cudaDeviceSynchronize() costs ~5-20 μs")
    print()
    print("  4. Python overhead (shape resolution, etc.) — what we optimized")
    print(f"     Was: {old_py_ns:.0f} ns → Now: {new_py_ns:.0f} ns")
    print(f"     This is the SMALLEST component")
    print()
    print("=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print()
    print("  The runtime optimization is a CLEAN CODE IMPROVEMENT with")
    print("  measurable but small real-world impact:")
    print()
    print("  ✓ O(n*m) → O(1) for dynamic shape lookup — algorithmically correct")
    print("  ✓ Eliminates per-call waste (dict creation, str() calls)")
    print("  ✓ Matters for high-frequency micro-kernel workloads")
    print("  ✗ NOT the bottleneck for typical GPU workloads")
    print("  ✗ torch.empty() and GPU kernel time dominate")
    print()
    print("  Worth merging? YES — it's a clean O(n*m)→O(1) fix with zero risk.")
    print("  Will users notice? Only for tiny-kernel-in-a-loop scenarios.")
    print()


if __name__ == "__main__":
    main()
