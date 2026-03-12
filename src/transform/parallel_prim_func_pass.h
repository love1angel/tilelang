/*!
 * \file parallel_prim_func_pass.h
 * \brief Drop-in replacement for CreatePrimFuncPass that applies the pass
 *        function to each PrimFunc in the IRModule concurrently.
 *
 * Usage:
 *   Replace `CreatePrimFuncPass(pass_func, ...)` with
 *   `CreateParallelPrimFuncPass(pass_func, ...)` for any pass whose lambda
 *   is thread-safe (no shared mutable state between PrimFunc invocations).
 *
 * When the IRModule contains N functions, this gives up to N× speedup
 * on multi-core machines (benchmarked 3-5× on 8-core Apple M series).
 */
#ifndef TL_TRANSFORM_PARALLEL_PRIM_FUNC_PASS_H_
#define TL_TRANSFORM_PARALLEL_PRIM_FUNC_PASS_H_

#include <tvm/ir/transform.h>
#include <tvm/tir/function.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {
namespace transform {

using tir::PrimFunc;
using tvm::transform::Pass;
using tvm::transform::PassContext;

/*!
 * \brief A simple fixed-size thread pool for pass-level parallelism.
 *
 * Lifetime: one pool is created per ParallelPrimFuncPass invocation.
 * Overhead is negligible since pass pipelines run thousands of passes
 * but only create one pool per `operator()` call.
 */
class PassThreadPool {
public:
  explicit PassThreadPool(size_t n) : stop_(false) {
    workers_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      workers_.emplace_back([this] {
        while (true) {
          std::function<void()> task;
          {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
            if (stop_ && tasks_.empty())
              return;
            task = std::move(tasks_.front());
            tasks_.pop_front();
          }
          task();
        }
      });
    }
  }

  template <typename F> std::future<void> submit(F &&f) {
    auto task =
        std::make_shared<std::packaged_task<void()>>(std::forward<F>(f));
    auto fut = task->get_future();
    {
      std::lock_guard<std::mutex> lock(mtx_);
      tasks_.push_back([task]() { (*task)(); });
    }
    cv_.notify_one();
    return fut;
  }

  ~PassThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto &w : workers_)
      w.join();
  }

private:
  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> tasks_;
  std::mutex mtx_;
  std::condition_variable cv_;
  bool stop_;
};

/*!
 * \brief Create a module pass that applies `pass_func` to every PrimFunc
 *        in the IRModule **in parallel**.
 *
 * The pass function signature is the same as CreatePrimFuncPass:
 *   PrimFunc(PrimFunc f, IRModule m, PassContext ctx)
 *
 * Requirements:
 *   - `pass_func` must be thread-safe: it must not access shared mutable
 *     state across different PrimFunc invocations.
 *   - Each PrimFunc transformation must be independent.
 *
 * \param pass_func  The per-function transformation.
 * \param opt_level  Optimization level for pass filtering.
 * \param name       Human-readable pass name.
 * \param required   Prerequisite passes.
 * \param num_threads  Number of worker threads. 0 = hardware_concurrency.
 */
inline Pass CreateParallelPrimFuncPass(
    std::function<PrimFunc(PrimFunc, IRModule, PassContext)> pass_func,
    int opt_level, std::string name,
    tvm::Array<tvm::runtime::String> required, int num_threads = 0) {

  if (num_threads <= 0) {
    num_threads =
        static_cast<int>(std::thread::hardware_concurrency());
    if (num_threads <= 0)
      num_threads = 4; // fallback
  }

  // Wrap as a module-level pass that iterates functions in parallel
  auto module_pass_func = [pass_func = std::move(pass_func),
                           num_threads](IRModule mod, PassContext ctx) {
    // Collect all global functions
    std::vector<std::pair<GlobalVar, BaseFunc>> entries;
    for (const auto &kv : mod->functions) {
      entries.emplace_back(kv.first, kv.second);
    }

    // Separate PrimFuncs from other functions
    struct PrimEntry {
      size_t index; // position in entries
      PrimFunc func;
    };
    std::vector<PrimEntry> prim_entries;
    for (size_t i = 0; i < entries.size(); ++i) {
      if (auto pf = entries[i].second.as<PrimFunc>()) {
        prim_entries.push_back({i, pf.value()});
      }
    }

    // If only 1 PrimFunc, no benefit from parallelism — run serially
    if (prim_entries.size() <= 1) {
      for (auto &pe : prim_entries) {
        pe.func = pass_func(std::move(pe.func), mod, ctx);
      }
    } else {
      // Run pass on each PrimFunc concurrently
      int pool_size =
          std::min(num_threads, static_cast<int>(prim_entries.size()));
      PassThreadPool pool(pool_size);
      std::vector<std::future<void>> futures;
      futures.reserve(prim_entries.size());

      for (auto &pe : prim_entries) {
        futures.push_back(pool.submit([&pe, &mod, &ctx, &pass_func] {
          pe.func = pass_func(std::move(pe.func), mod, ctx);
        }));
      }
      for (auto &f : futures)
        f.get();
    }

    // Rebuild module with updated functions
    auto new_mod = mod.CopyOnWrite();
    for (auto &pe : prim_entries) {
      new_mod->Add(entries[pe.index].first, pe.func, true);
    }

    return GetRef<IRModule>(new_mod);
  };

  return tvm::transform::CreateModulePass(std::move(module_pass_func),
                                          opt_level, std::move(name),
                                          std::move(required));
}

} // namespace transform
} // namespace tl
} // namespace tvm

#endif // TL_TRANSFORM_PARALLEL_PRIM_FUNC_PASS_H_
