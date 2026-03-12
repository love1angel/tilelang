# tilelang C++ Optimization Directions

## Compilation Pipeline Overview

```
compile() → lower() → Phase1(LowerAndLegalize, 18 passes)
                     → Phase2(OptimizeForTarget, 30+ passes)
                     → device_codegen → nvcc subprocess
```

Each pass: `CreatePrimFuncPass(lambda)` — applies lambda to every `PrimFunc` in IRModule **serially**.

## Optimization Directions (Ranked by Impact)

### 1. ⭐ Parallel Pass Execution Across PrimFuncs [HIGHEST IMPACT]
- **Current**: `CreatePrimFuncPass` iterates over all functions in IRModule **serially**
- **Optimization**: When IRModule has N functions, run the pass on all N functions concurrently
- **Impact**: Linear speedup with number of functions (common: 2-8 functions per module)
- **Feasibility**: HIGH — each PrimFunc is independent within a pass
- **Implementation**: Replace serial loop in PrimFuncPass with `std::async` / thread pool
- **Files**: TVM's `CreatePrimFuncPass` infrastructure (3rdparty/tvm/)

### 2. ⭐ Parallel Layout Inference Steps [HIGH IMPACT]
- **Current**: `layout_inference.cc` (1316 lines) — BFS over buffer-operation graph, all serial
- **Optimization**:
  - Step 1 (strict inference): Linear scan, no queue updates → fully parallelizable
  - Step 4 (alias finalization): Per-variable groups are independent → parallelizable
  - BFS step: Partition independent subgraphs → parallel BFS on each partition
- **Impact**: 2-4x speedup on layout inference (heaviest single pass)
- **Feasibility**: HIGH for steps 1 & 4, MEDIUM for BFS partitioning
- **Files**: `src/transform/layout_inference.cc`

### 3. Pass Fusion (Merge Tree Walks) [MEDIUM IMPACT]
- **Current**: Each pass does a full AST tree walk independently
- **Optimization**: Fuse compatible passes into a single tree walk
  - e.g., Simplify + RemoveNoOp + HoistIfThenElse could be one walk
- **Impact**: Reduces tree traversal overhead (cache-friendly)
- **Feasibility**: MEDIUM — requires compatible visitor interfaces
- **Files**: Multiple transform files

### 4. Parallel Storage Rewrite [MEDIUM IMPACT]
- **Current**: `storage_rewrite.cc` (2023 lines) — processes all allocations serially
- **Optimization**: Graph coloring per memory scope can run independently
- **Impact**: Moderate (storage rewrite is heavy but not dominant)
- **Feasibility**: MEDIUM
- **Files**: `src/transform/storage_rewrite.cc`

### 5. Simplify Pass Parallelism [LOW-MEDIUM IMPACT]
- **Current**: `simplify.cc` — called 4+ times, walks entire AST
- **Optimization**: Per-subtree simplification is independent
- **Impact**: Moderate (each invocation is not that heavy)
- **Feasibility**: HIGH — expression simplification is embarrassingly parallel per subtree
- **Files**: `src/transform/simplify.cc`

### 6. Pipeline Overlap: IR Lowering + NVCC [DESIGN-LEVEL]
- **Current**: Python `par_compile()` uses ThreadPoolExecutor for multi-kernel parallelism
- **Optimization**: Overlap IR lowering of kernel N+1 with NVCC compilation of kernel N
- **Impact**: HIGH for multi-kernel workloads (NVCC is 60-80% of time)
- **Feasibility**: MEDIUM — requires restructuring Python JIT pipeline
- **Files**: `tilelang/jit/__init__.py`, `tilelang/engine/lower.py`

## Selected Direction: #1 + #2 Combined

**Rationale**: Direction #1 (parallel across functions) gives the biggest structural speedup
with minimal code change. Direction #2 (parallel layout inference) targets the single heaviest
pass. Combined, they provide both macro-level (cross-function) and micro-level (within-pass)
parallelism.

**Benchmark Plan**:
1. Simulate N functions × M passes pipeline (serial vs parallel)
2. Simulate layout inference BFS (serial vs parallel phase decomposition)
3. Measure wall-clock speedup on Apple M-series (8+ cores)
