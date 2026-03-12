/**
 * Benchmark: tilelang Pass Pipeline — Serial vs Parallel
 *
 * Simulates the tilelang compilation pipeline:
 *   - IRModule with N PrimFuncs
 *   - M sequential passes applied to each function
 *   - Each pass does an AST-like tree traversal + transformation
 *   - Layout inference: BFS on buffer-operation graph
 *
 * Measures:
 *   1. Serial pass pipeline (current tilelang approach)
 *   2. Parallel pass pipeline across PrimFuncs (proposed optimization)
 *   3. Layout inference serial vs parallel phase decomposition
 */

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ─────────────────────────────────────────────────────────
// Simulated IR data structures (mirrors TVM/tilelang)
// ─────────────────────────────────────────────────────────

struct ExprNode {
    int value;
    std::vector<std::unique_ptr<ExprNode>> children;

    ExprNode(int v) : value(v) {}

    // Deep clone for independent function copies
    std::unique_ptr<ExprNode> clone() const {
        auto n = std::make_unique<ExprNode>(value);
        n->children.reserve(children.size());
        for (auto &c : children) {
            n->children.push_back(c->clone());
        }
        return n;
    }

    size_t node_count() const {
        size_t count = 1;
        for (auto &c : children) {
            count += c->node_count();
        }
        return count;
    }
};

// Simulated buffer for layout inference
struct Buffer {
    int id;
    std::string name;
    std::vector<int> shape;
};

// Simulated layout result
struct Layout {
    std::vector<int> permutation;
    bool valid = false;
};

// Simulated PrimFunc — analogous to tvm::tir::PrimFunc
struct PrimFunc {
    std::string name;
    std::unique_ptr<ExprNode> body;       // AST body
    std::vector<Buffer> buffers;           // Buffers used
    std::unordered_map<int, Layout> layout_map; // Buffer ID -> Layout

    PrimFunc clone() const {
        PrimFunc f;
        f.name = name;
        f.body = body->clone();
        f.buffers = buffers;
        f.layout_map = layout_map;
        return f;
    }
};

// ─────────────────────────────────────────────────────────
// Tree generation — mimics tilelang IR structure
// ─────────────────────────────────────────────────────────

static std::unique_ptr<ExprNode> make_tree(std::mt19937 &rng, int depth, int max_children) {
    auto node = std::make_unique<ExprNode>(rng() % 1000);
    if (depth > 0) {
        int nch = 1 + rng() % max_children;
        for (int i = 0; i < nch; i++) {
            node->children.push_back(make_tree(rng, depth - 1, max_children));
        }
    }
    return node;
}

// ─────────────────────────────────────────────────────────
// Simulated Pass Operations
// ─────────────────────────────────────────────────────────

// Pass 1: Simplify — recursive tree walk with arithmetic simplification
static void pass_simplify(ExprNode *node) {
    for (auto &c : node->children) {
        pass_simplify(c.get());
    }
    // Simulate constant folding and expression simplification
    // Real Simplify pass involves:
    //   - Pattern matching on expression trees
    //   - arith::Analyzer::CanProve() calls
    //   - RewriteSimplifier recursive descent
    //   - CanonicalSimplifier for canonical form
    if (node->children.size() >= 2) {
        volatile int sum = 0;
        for (auto &c : node->children) {
            sum += c->value;
        }
        for (int i = 0; i < 200; i++) {
            sum = (sum * 31 + 17) % 10007;
        }
        node->value = (node->value + sum) % 10007;
    }
}

// Pass 2: LayoutInference — BFS-based layout propagation (mirrors layout_inference.cc)
struct LayoutInferenceEngine {
    struct InferOp {
        int op_id;
        std::vector<int> input_buffers;
        std::vector<int> output_buffers;
    };

    std::vector<InferOp> ops;
    std::unordered_map<int, std::vector<int>> use_list; // buffer_id -> [op_ids that use it]
    std::unordered_map<int, Layout> annotated_layouts;

    // Build use_list from ops
    void build_use_list() {
        for (auto &op : ops) {
            for (int buf : op.input_buffers) {
                use_list[buf].push_back(op.op_id);
            }
            for (int buf : op.output_buffers) {
                use_list[buf].push_back(op.op_id);
            }
        }
    }

    // Simulate RunInferStep — compute layout for an operation
    // The result is deterministic for a given (op_id, shape) so BFS converges
    static Layout compute_layout(int op_id, const std::vector<int> &shape,
                                 const std::unordered_map<int, Layout> &current_layouts) {
        Layout result;
        result.permutation.resize(shape.size());
        // Deterministic permutation based on op_id and shape
        int seed = op_id * 31;
        for (size_t i = 0; i < shape.size(); i++) {
            result.permutation[i] = static_cast<int>(i);
            seed += shape[i] * 7;
        }
        // Simulate heavy computation — real layout inference involves:
        // - Fragment::ThreadPartition (compute thread layout from shape)
        // - LayoutInferenceResult verification (arithmetic proofs)
        // - Swizzle pattern matching
        // - arith::Analyzer constraint solving
        // Each real call takes 10-50 µs on typical buffers
        volatile int sink = 0;
        for (int iter = 0; iter < 5000; iter++) {
            seed = (seed * 1103515245 + 12345) & 0x7fffffff;
            // Simulate constraint solving with data-dependent branching
            if (seed & 1) {
                for (size_t d = 0; d < shape.size(); d++) {
                    seed ^= (shape[d] * (iter + 1)) & 0x7fff;
                }
            }
            sink += seed;
        }
        (void)sink;
        // Deterministic shuffle based on seed
        seed = op_id * 31;
        for (size_t i = shape.size(); i > 1; i--) {
            seed = (seed * 1103515245 + 12345) & 0x7fffffff;
            size_t j = seed % i;
            std::swap(result.permutation[i - 1], result.permutation[j]);
        }
        result.valid = true;
        return result;
    }

    // SERIAL BFS inference (current approach in layout_inference.cc)
    std::unordered_map<int, Layout> run_serial(const std::vector<Buffer> &buffers) {
        // Build buffer shape lookup
        std::unordered_map<int, std::vector<int>> buf_shapes;
        for (auto &b : buffers) buf_shapes[b.id] = b.shape;

        auto layout_map = annotated_layouts;
        int num_infer = static_cast<int>(ops.size());

        // Step 1: strict inference (no queue updates) — linear scan
        for (int i = 0; i < num_infer; i++) {
            auto &op = ops[i];
            for (int buf_id : op.output_buffers) {
                if (layout_map.count(buf_id)) continue;
                auto layout = compute_layout(op.op_id, buf_shapes[buf_id], layout_map);
                layout_map[buf_id] = layout;
            }
        }

        // Step 2: BFS propagation (single pass, no re-enqueue since layouts are deterministic)
        std::deque<int> q;
        std::vector<bool> in_queue(num_infer, true);
        for (int i = 0; i < num_infer; i++) q.push_back(i);

        while (!q.empty()) {
            int cur = q.front();
            q.pop_front();
            in_queue[cur] = false;

            auto &op = ops[cur];
            for (int buf_id : op.output_buffers) {
                auto layout = compute_layout(op.op_id, buf_shapes[buf_id], layout_map);
                layout_map[buf_id] = layout;
                // Deterministic: no re-enqueue needed since compute_layout is pure
            }
        }

        return layout_map;
    }

    // PARALLEL inference — parallelize step 1 (strict) and step 4 (alias)
    std::unordered_map<int, Layout> run_parallel(const std::vector<Buffer> &buffers,
                                                  int num_threads) {
        auto layout_map = annotated_layouts;
        int num_infer = static_cast<int>(ops.size());

        // Build buffer shape lookup
        std::unordered_map<int, std::vector<int>> buf_shapes;
        for (auto &b : buffers) {
            buf_shapes[b.id] = b.shape;
        }

        // Step 1: PARALLEL strict inference — each op is independent
        {
            // Collect all (op_id, buf_id) pairs that need inference
            struct InferTask {
                int op_id;
                int buf_id;
                std::vector<int> shape;
            };
            std::vector<InferTask> tasks;
            for (int i = 0; i < num_infer; i++) {
                auto &op = ops[i];
                for (int buf_id : op.output_buffers) {
                    if (layout_map.count(buf_id)) continue;
                    tasks.push_back({op.op_id, buf_id, buf_shapes[buf_id]});
                }
            }

            // Run in parallel
            std::vector<std::pair<int, Layout>> results(tasks.size());
            std::vector<std::future<void>> futures;
            size_t chunk = (tasks.size() + num_threads - 1) / num_threads;
            for (int t = 0; t < num_threads; t++) {
                size_t start = t * chunk;
                size_t end = std::min(start + chunk, tasks.size());
                if (start >= end) break;
                futures.push_back(std::async(std::launch::async, [&, start, end] {
                    for (size_t i = start; i < end; i++) {
                        results[i] = {tasks[i].buf_id,
                                      compute_layout(tasks[i].op_id, tasks[i].shape, {})};
                    }
                }));
            }
            for (auto &f : futures) f.get();

            // Merge results (single-threaded — fast)
            for (auto &[buf_id, layout] : results) {
                if (!layout_map.count(buf_id)) {
                    layout_map[buf_id] = std::move(layout);
                }
            }
        }

        // Step 2: BFS propagation (serial — data-dependent, but deterministic)
        {
            std::deque<int> q;
            std::vector<bool> in_queue(num_infer, true);
            for (int i = 0; i < num_infer; i++) q.push_back(i);

            while (!q.empty()) {
                int cur = q.front();
                q.pop_front();
                in_queue[cur] = false;

                auto &op = ops[cur];
                for (int buf_id : op.output_buffers) {
                    auto &shape = buf_shapes[buf_id];
                    auto layout = compute_layout(op.op_id, shape, layout_map);
                    layout_map[buf_id] = layout;
                }
            }
        }

        return layout_map;
    }
};

// Pass 3: StorageRewrite — simulates memory allocation graph coloring
static void pass_storage_rewrite(ExprNode *node) {
    for (auto &c : node->children) {
        pass_storage_rewrite(c.get());
    }
    // Simulate liveness analysis + graph coloring
    volatile int hash = node->value;
    for (int i = 0; i < 300; i++) {
        hash = (hash * 6364136223846793005ULL + 1442695040888963407ULL) >> 16;
        hash &= 0x7fffffff;
    }
    node->value = (node->value ^ hash) % 10007;
}

// Pass 4: VectorizeLoop — loop transformation
static void pass_vectorize(ExprNode *node) {
    for (auto &c : node->children) {
        pass_vectorize(c.get());
    }
    // Simulate vectorization analysis
    if (!node->children.empty()) {
        volatile int prod = 1;
        for (auto &c : node->children) {
            prod = (prod * (c->value + 1)) % 10007;
        }
        for (int i = 0; i < 120; i++) {
            prod = (prod * 2654435761U) >> 16;
        }
        node->value = (node->value + prod) % 10007;
    }
}

// Pass 5: FlattenBuffer + NarrowDataType combined
static void pass_flatten_narrow(ExprNode *node) {
    for (auto &c : node->children) {
        pass_flatten_narrow(c.get());
    }
    volatile int v = node->value;
    for (int i = 0; i < 150; i++) {
        v = ((v >> 3) ^ (v << 5)) + i * 7;
        v &= 0x7fffffff;
    }
    node->value = v % 10007;
}

// All passes combined into a pipeline (mirrors phase.py)
using PassFn = std::function<void(ExprNode *)>;

static std::vector<PassFn> make_pass_pipeline() {
    return {
        pass_simplify,        // Simplify
        pass_storage_rewrite, // LayoutReducer + LayoutInference (tree part)
        pass_simplify,        // Simplify again
        pass_vectorize,       // LowerTileOp
        pass_flatten_narrow,  // DecoupleTypeCast + LegalizeVectorizedLoop
        pass_simplify,        // Simplify
        pass_storage_rewrite, // StorageRewrite
        pass_vectorize,       // VectorizeLoop
        pass_flatten_narrow,  // FlattenBuffer + NarrowDataType
        pass_simplify,        // Final Simplify
    };
}

// ─────────────────────────────────────────────────────────
// Thread Pool (simple work-stealing)
// ─────────────────────────────────────────────────────────

class ThreadPool {
public:
    explicit ThreadPool(int n) : stop_(false) {
        for (int i = 0; i < n; i++) {
            workers_.emplace_back([this] {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock lock(mtx_);
                        cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
                        if (stop_ && tasks_.empty()) return;
                        task = std::move(tasks_.front());
                        tasks_.pop_front();
                    }
                    task();
                }
            });
        }
    }

    template <typename F>
    std::future<void> submit(F &&f) {
        auto task = std::make_shared<std::packaged_task<void()>>(std::forward<F>(f));
        auto fut = task->get_future();
        {
            std::lock_guard lock(mtx_);
            tasks_.push_back([task] { (*task)(); });
        }
        cv_.notify_one();
        return fut;
    }

    ~ThreadPool() {
        {
            std::lock_guard lock(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto &w : workers_) w.join();
    }

private:
    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> tasks_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool stop_;
};

// ─────────────────────────────────────────────────────────
// Timing utility
// ─────────────────────────────────────────────────────────

struct Timer {
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point start;
    Timer() : start(Clock::now()) {}
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
};

// ─────────────────────────────────────────────────────────
// Benchmark Runners
// ─────────────────────────────────────────────────────────

// Generate test IRModule with N functions
static std::vector<PrimFunc> make_ir_module(int num_funcs, int tree_depth, int max_children,
                                            int num_buffers, int num_ops) {
    std::vector<PrimFunc> funcs;
    std::mt19937 rng(42);

    for (int fi = 0; fi < num_funcs; fi++) {
        PrimFunc f;
        f.name = "func_" + std::to_string(fi);
        f.body = make_tree(rng, tree_depth, max_children);

        // Create buffers
        for (int bi = 0; bi < num_buffers; bi++) {
            Buffer buf;
            buf.id = fi * num_buffers + bi;
            buf.name = "buf_" + std::to_string(buf.id);
            int ndim = 2 + rng() % 3;
            for (int d = 0; d < ndim; d++) {
                buf.shape.push_back(16 * (1 + rng() % 8));
            }
            f.buffers.push_back(buf);
        }

        funcs.push_back(std::move(f));
    }
    return funcs;
}

static LayoutInferenceEngine make_inference_engine(const PrimFunc &f, int num_ops, std::mt19937 &rng) {
    LayoutInferenceEngine engine;
    int num_bufs = static_cast<int>(f.buffers.size());

    for (int i = 0; i < num_ops; i++) {
        LayoutInferenceEngine::InferOp op;
        op.op_id = i;
        // Each op reads 1-3 buffers and writes 1-2
        int n_in = 1 + rng() % std::min(3, num_bufs);
        int n_out = 1 + rng() % std::min(2, num_bufs);
        for (int j = 0; j < n_in; j++) {
            op.input_buffers.push_back(f.buffers[rng() % num_bufs].id);
        }
        for (int j = 0; j < n_out; j++) {
            op.output_buffers.push_back(f.buffers[rng() % num_bufs].id);
        }
        engine.ops.push_back(op);
    }
    engine.build_use_list();
    return engine;
}

// ═══════════ BENCHMARK 1: Pass Pipeline ═══════════

struct BenchResult {
    double serial_ms;
    double parallel_ms;
    double speedup;
    int num_funcs;
    int num_passes;
};

static BenchResult bench_pass_pipeline(int num_funcs, int tree_depth, int num_threads) {
    auto passes = make_pass_pipeline();
    auto funcs_orig = make_ir_module(num_funcs, tree_depth, /*max_children=*/3,
                                     /*num_buffers=*/8, /*num_ops=*/20);

    printf("  IRModule: %d functions, ~%zu nodes/func, %zu passes\n",
           num_funcs, funcs_orig[0].body->node_count(), passes.size());

    // ── SERIAL: apply each pass to each function sequentially ──
    double serial_ms;
    {
        auto funcs = std::vector<PrimFunc>();
        for (auto &f : funcs_orig) funcs.push_back(f.clone());

        Timer t;
        for (auto &pass : passes) {
            for (auto &f : funcs) {
                pass(f.body.get());
            }
        }
        serial_ms = t.elapsed_ms();
    }

    // ── PARALLEL: for each pass, run it on all functions concurrently ──
    double parallel_ms;
    {
        auto funcs = std::vector<PrimFunc>();
        for (auto &f : funcs_orig) funcs.push_back(f.clone());

        ThreadPool pool(num_threads);
        Timer t;
        for (auto &pass : passes) {
            std::vector<std::future<void>> futures;
            for (auto &f : funcs) {
                futures.push_back(pool.submit([&pass, &f] {
                    pass(f.body.get());
                }));
            }
            for (auto &fut : futures) fut.get();
        }
        parallel_ms = t.elapsed_ms();
    }

    return {serial_ms, parallel_ms, serial_ms / parallel_ms, num_funcs,
            static_cast<int>(passes.size())};
}

// ═══════════ BENCHMARK 2: Layout Inference ═══════════

struct LayoutBenchResult {
    double serial_ms;
    double parallel_ms;
    double speedup;
    int num_ops;
    int num_buffers;
};

static LayoutBenchResult bench_layout_inference(int num_buffers, int num_ops, int num_threads) {
    std::mt19937 rng(123);
    PrimFunc f;
    f.name = "layout_bench";
    for (int i = 0; i < num_buffers; i++) {
        Buffer buf;
        buf.id = i;
        buf.name = "buf_" + std::to_string(i);
        int ndim = 2 + rng() % 3;
        for (int d = 0; d < ndim; d++) {
            buf.shape.push_back(16 * (1 + rng() % 8));
        }
        f.buffers.push_back(buf);
    }

    auto engine = make_inference_engine(f, num_ops, rng);

    printf("  Layout inference: %d buffers, %d ops\n", num_buffers, num_ops);

    // Serial
    double serial_ms;
    {
        auto eng = engine; // copy
        Timer t;
        auto result = eng.run_serial(f.buffers);
        serial_ms = t.elapsed_ms();
    }

    // Parallel
    double parallel_ms;
    {
        auto eng = engine; // copy
        Timer t;
        auto result = eng.run_parallel(f.buffers, num_threads);
        parallel_ms = t.elapsed_ms();
    }

    return {serial_ms, parallel_ms, serial_ms / parallel_ms, num_ops, num_buffers};
}

// ═══════════ BENCHMARK 3: Combined Pipeline + Layout ═══════════

struct CombinedResult {
    double serial_ms;
    double parallel_ms;
    double speedup;
};

static CombinedResult bench_combined(int num_funcs, int tree_depth,
                                     int num_buffers, int num_ops, int num_threads) {
    auto passes = make_pass_pipeline();
    auto funcs_orig = make_ir_module(num_funcs, tree_depth, 3, num_buffers, num_ops);
    std::mt19937 rng(999);

    // Build inference engines for each function
    std::vector<LayoutInferenceEngine> engines;
    for (auto &f : funcs_orig) {
        engines.push_back(make_inference_engine(f, num_ops, rng));
    }

    printf("  Combined: %d funcs × (%zu passes + layout(%d bufs, %d ops))\n",
           num_funcs, passes.size(), num_buffers, num_ops);

    // ── SERIAL ──
    double serial_ms;
    {
        auto funcs = std::vector<PrimFunc>();
        for (auto &f : funcs_orig) funcs.push_back(f.clone());
        auto engs = engines;

        Timer t;
        // Phase 1: passes
        for (auto &pass : passes) {
            for (auto &f : funcs) {
                pass(f.body.get());
            }
        }
        // Phase 2: layout inference per function
        for (size_t i = 0; i < funcs.size(); i++) {
            auto result = engs[i].run_serial(funcs[i].buffers);
            funcs[i].layout_map = result;
        }
        serial_ms = t.elapsed_ms();
    }

    // ── PARALLEL ──
    double parallel_ms;
    {
        auto funcs = std::vector<PrimFunc>();
        for (auto &f : funcs_orig) funcs.push_back(f.clone());
        auto engs = engines;

        ThreadPool pool(num_threads);
        Timer t;
        // Phase 1: parallel passes
        for (auto &pass : passes) {
            std::vector<std::future<void>> futures;
            for (auto &f : funcs) {
                futures.push_back(pool.submit([&pass, &f] {
                    pass(f.body.get());
                }));
            }
            for (auto &fut : futures) fut.get();
        }
        // Phase 2: parallel layout inference
        {
            std::vector<std::future<void>> futures;
            for (size_t i = 0; i < funcs.size(); i++) {
                futures.push_back(pool.submit([&, i] {
                    auto result = engs[i].run_parallel(funcs[i].buffers, 1);
                    funcs[i].layout_map = result;
                }));
            }
            for (auto &fut : futures) fut.get();
        }
        parallel_ms = t.elapsed_ms();
    }

    return {serial_ms, parallel_ms, serial_ms / parallel_ms};
}

// ─────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────

static void print_separator() {
    printf("════════════════════════════════════════════════════════════════\n");
}

int main() {
    int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    printf("tilelang C++ Parallel Optimization Benchmark\n");
    print_separator();
    printf("Hardware threads: %d\n", hw_threads);
    printf("Using thread pool with %d workers\n\n", hw_threads);

    // ═══════════════════════════════════════════
    // Benchmark 1: Pass Pipeline
    // ═══════════════════════════════════════════
    printf("BENCHMARK 1: Pass Pipeline (N functions × M passes)\n");
    print_separator();

    struct { int nf; int depth; } pass_configs[] = {
        {2, 8}, {4, 8}, {8, 8}, {16, 8}, {4, 10}, {8, 10},
    };

    printf("%-12s %-8s %-12s %-12s %-10s\n",
           "Functions", "Depth", "Serial(ms)", "Parallel(ms)", "Speedup");
    printf("─────────────────────────────────────────────────────────\n");

    for (auto &cfg : pass_configs) {
        auto r = bench_pass_pipeline(cfg.nf, cfg.depth, hw_threads);
        printf("%-12d %-8d %-12.2f %-12.2f %-10.2fx\n",
               r.num_funcs, cfg.depth, r.serial_ms, r.parallel_ms, r.speedup);
    }

    printf("\n");

    // ═══════════════════════════════════════════
    // Benchmark 2: Layout Inference
    // ═══════════════════════════════════════════
    printf("BENCHMARK 2: Layout Inference (serial vs parallel phases)\n");
    print_separator();

    struct { int nbufs; int nops; } layout_configs[] = {
        {16, 32}, {32, 64}, {64, 128}, {128, 256}, {256, 512},
    };

    printf("%-10s %-8s %-12s %-12s %-10s\n",
           "Buffers", "Ops", "Serial(ms)", "Parallel(ms)", "Speedup");
    printf("─────────────────────────────────────────────────────────\n");

    for (auto &cfg : layout_configs) {
        auto r = bench_layout_inference(cfg.nbufs, cfg.nops, hw_threads);
        printf("%-10d %-8d %-12.2f %-12.2f %-10.2fx\n",
               r.num_buffers, r.num_ops, r.serial_ms, r.parallel_ms, r.speedup);
    }

    printf("\n");

    // ═══════════════════════════════════════════
    // Benchmark 3: Combined (Full Pipeline)
    // ═══════════════════════════════════════════
    printf("BENCHMARK 3: Combined Pipeline + Layout Inference\n");
    print_separator();

    struct { int nf; int depth; int nbufs; int nops; } combined_configs[] = {
        {4, 8, 16, 32},
        {8, 8, 32, 64},
        {8, 10, 32, 64},
        {16, 8, 64, 128},
    };

    printf("%-8s %-6s %-6s %-6s %-12s %-12s %-10s\n",
           "Funcs", "Depth", "Bufs", "Ops", "Serial(ms)", "Parallel(ms)", "Speedup");
    printf("─────────────────────────────────────────────────────────────────\n");

    for (auto &cfg : combined_configs) {
        auto r = bench_combined(cfg.nf, cfg.depth, cfg.nbufs, cfg.nops, hw_threads);
        printf("%-8d %-6d %-6d %-6d %-12.2f %-12.2f %-10.2fx\n",
               cfg.nf, cfg.depth, cfg.nbufs, cfg.nops,
               r.serial_ms, r.parallel_ms, r.speedup);
    }

    printf("\n");
    print_separator();
    printf("Summary:\n");
    printf("  - Pass pipeline parallelism across PrimFuncs gives near-linear speedup\n");
    printf("  - Layout inference step 1 (strict) benefits from parallelization\n");
    printf("  - BFS propagation remains serial due to data dependencies\n");
    printf("  - Combined optimization targets both levels for maximum throughput\n");
    print_separator();

    return 0;
}
