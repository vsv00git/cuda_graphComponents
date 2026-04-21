#include "mc_bfs_cuda.cuh"
#include "mc_bfs_openmp.hpp"
#include "reliability_common.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifdef _OPENMP
#include <omp.h>
#else
inline int omp_get_max_threads() { return 1; }
inline int omp_get_thread_num() { return 0; }
inline int omp_get_num_threads() { return 1; }
inline void omp_set_num_threads(int) {}
#endif

#define CUDA_CHECK(call)                                                             \
    do {                                                                             \
        cudaError_t error__ = (call);                                                \
        if (error__ != cudaSuccess) {                                                \
            throw std::runtime_error(std::string("CUDA error: ") +                   \
                                     cudaGetErrorString(error__) +                   \
                                     " (" + __FILE__ + ":" + std::to_string(__LINE__) + ")"); \
        }                                                                            \
    } while (false)

#ifndef RELIABILITY_DEFAULT_INPUT_FILE
#define RELIABILITY_DEFAULT_INPUT_FILE ""
#endif

namespace {

using reliability::FlowNetwork;
using reliability::FlowResult;
using reliability::Graph;
using reliability::Scenario;
using reliability::StudyOptions;
using reliability::TimedResult;

struct RuntimeOptions {
    StudyOptions study;
    int omp_threads = 0;
};

std::string help_text() {
    return
        "Usage: reliability_parallel.exe [options]\n"
        "  --samples <int>    Monte Carlo samples per graph (default: 32)\n"
        "  --repeats <int>    Timing repeats per graph (default: 3)\n"
        "  --omp-threads <n>  Set OpenMP thread count (default: runtime default)\n"
        "  --p <double>       Edge survival probability (default: 0.90)\n"
        "  --seed <uint64>    RNG seed (default: 12345)\n"
        "  --input-file <p>   Append a real graph from text (CSR or edge-list)\n"
        "  --quick            Run a compact 3-graph suite\n"
        "  --help             Print this message\n";
}

RuntimeOptions parse_options(int argc, char** argv) {
    RuntimeOptions runtime;
    StudyOptions& options = runtime.study;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string& name) -> const char* {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + name);
            }
            return argv[++i];
        };

        if (arg == "--samples") {
            options.samples = std::stoi(require_value(arg));
        } else if (arg == "--repeats") {
            options.repeats = std::stoi(require_value(arg));
        } else if (arg == "--omp-threads") {
            runtime.omp_threads = std::stoi(require_value(arg));
        } else if (arg == "--p") {
            options.edge_probability = std::stod(require_value(arg));
        } else if (arg == "--seed") {
            options.seed = static_cast<std::uint64_t>(std::stoull(require_value(arg)));
        } else if (arg == "--input-file") {
            options.input_file = require_value(arg);
        } else if (arg == "--quick") {
            options.quick = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << help_text();
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }

    if (options.samples <= 0) {
        throw std::invalid_argument("--samples must be positive");
    }
    if (options.repeats <= 0) {
        throw std::invalid_argument("--repeats must be positive");
    }
    if (runtime.omp_threads < 0) {
        throw std::invalid_argument("--omp-threads must be >= 0");
    }
    if (options.input_file.empty()) {
        options.input_file = RELIABILITY_DEFAULT_INPUT_FILE;
    }
    if (!(options.edge_probability > 0.0 && options.edge_probability <= 1.0)) {
        throw std::invalid_argument("--p must be in (0, 1]");
    }
    return runtime;
}

int active_openmp_threads() {
    int active = 1;
#pragma omp parallel
    {
#pragma omp single
        active = omp_get_num_threads();
    }
    return std::max(1, active);
}

template <typename ConnectivityFn>
double monte_carlo_reliability_openmp_samples(const std::vector<Graph>& samples, ConnectivityFn&& fn) {
    int connected_count = 0;
#pragma omp parallel for reduction(+ : connected_count) schedule(static)
    for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
        if (fn(samples[static_cast<std::size_t>(i)])) {
            ++connected_count;
        }
    }
    return static_cast<double>(connected_count) / static_cast<double>(samples.size());
}

template <typename ConnectivityFn>
TimedResult<double> benchmark_cuda_monte_carlo_breakdown(int repeats,
                                                         const std::vector<Graph>& samples,
                                                         ConnectivityFn&& fn,
                                                         reliability::Stats* compute_stats,
                                                         reliability::Stats* overhead_stats) {
    std::vector<double> total_samples_ms;
    std::vector<double> compute_samples_ms;
    std::vector<double> overhead_samples_ms;
    total_samples_ms.reserve(static_cast<std::size_t>(repeats));
    compute_samples_ms.reserve(static_cast<std::size_t>(repeats));
    overhead_samples_ms.reserve(static_cast<std::size_t>(repeats));

    std::optional<double> first_value;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto total_start = std::chrono::high_resolution_clock::now();
        int connected_count = 0;
        double compute_ms = 0.0;
        for (const Graph& sample : samples) {
            const auto compute_start = std::chrono::high_resolution_clock::now();
            if (fn(sample)) {
                ++connected_count;
            }
            const auto compute_stop = std::chrono::high_resolution_clock::now();
            compute_ms += std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                              compute_stop - compute_start)
                              .count();
        }
        const auto total_stop = std::chrono::high_resolution_clock::now();
        const double total_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                    total_stop - total_start)
                                    .count();
        const double overhead_ms = std::max(0.0, total_ms - compute_ms);
        total_samples_ms.push_back(total_ms);
        compute_samples_ms.push_back(compute_ms);
        overhead_samples_ms.push_back(overhead_ms);

        if (!first_value.has_value()) {
            first_value = static_cast<double>(connected_count) / static_cast<double>(samples.size());
        }
    }

    *compute_stats = reliability::compute_stats(compute_samples_ms);
    *overhead_stats = reliability::compute_stats(overhead_samples_ms);
    return TimedResult<double>{reliability::compute_stats(total_samples_ms), first_value.value()};
}

template <typename EstimatorFn>
TimedResult<double> benchmark_cuda_estimator_breakdown(int repeats,
                                                       EstimatorFn&& estimator,
                                                       reliability::Stats* compute_stats,
                                                       reliability::Stats* overhead_stats) {
    std::vector<double> total_samples_ms;
    std::vector<double> compute_samples_ms;
    std::vector<double> overhead_samples_ms;
    total_samples_ms.reserve(static_cast<std::size_t>(repeats));
    compute_samples_ms.reserve(static_cast<std::size_t>(repeats));
    overhead_samples_ms.reserve(static_cast<std::size_t>(repeats));

    std::optional<double> first_value;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto total_start = std::chrono::high_resolution_clock::now();
        const auto compute_start = std::chrono::high_resolution_clock::now();
        const double estimate = estimator();
        const auto compute_stop = std::chrono::high_resolution_clock::now();
        const double compute_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                      compute_stop - compute_start)
                                      .count();
        const auto total_stop = std::chrono::high_resolution_clock::now();
        const double total_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                                    total_stop - total_start)
                                    .count();
        const double overhead_ms = std::max(0.0, total_ms - compute_ms);
        total_samples_ms.push_back(total_ms);
        compute_samples_ms.push_back(compute_ms);
        overhead_samples_ms.push_back(overhead_ms);
        if (!first_value.has_value()) {
            first_value = estimate;
        }
    }

    *compute_stats = reliability::compute_stats(compute_samples_ms);
    *overhead_stats = reliability::compute_stats(overhead_samples_ms);
    return TimedResult<double>{reliability::compute_stats(total_samples_ms), first_value.value()};
}

inline TimedResult<double> benchmark_cuda_mc_bfs_breakdown(int repeats,
                                                           const Graph& graph,
                                                           int samples,
                                                           double edge_probability,
                                                           std::uint64_t seed,
                                                           reliability::Stats* compute_stats,
                                                           reliability::Stats* overhead_stats) {
    return benchmark_cuda_estimator_breakdown(
        repeats,
        [&]() {
            return mc_bfs::estimate_cuda(graph, samples, edge_probability, seed);
        },
        compute_stats,
        overhead_stats);
}

int find_root_atomic(const std::vector<std::atomic<int>>& parent, int vertex) {
    int p = parent[static_cast<std::size_t>(vertex)].load(std::memory_order_acquire);
    while (true) {
        const int gp = parent[static_cast<std::size_t>(p)].load(std::memory_order_acquire);
        if (p == gp) {
            return p;
        }
        p = gp;
    }
}

bool bfs_openmp_connected(const Graph& graph) {
    if (graph.vertex_count == 0) {
        return true;
    }

    std::vector<std::atomic<int>> dist(graph.vertex_count);
    for (int v = 0; v < graph.vertex_count; ++v) {
        dist[static_cast<std::size_t>(v)].store(-1, std::memory_order_relaxed);
    }
    dist[0].store(0, std::memory_order_relaxed);

    std::vector<int> frontier(1, 0);
    int level = 0;

    while (!frontier.empty()) {
        // TODO(perf): Reuse local_next/next buffers across levels to avoid
        // repeated allocations inside the hot BFS loop.
        const int thread_count = std::max(1, omp_get_max_threads());
        std::vector<std::vector<int>> local_next(static_cast<std::size_t>(thread_count));

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            std::vector<int>& out = local_next[static_cast<std::size_t>(tid)];
            out.clear();

#pragma omp for schedule(dynamic, 128)
            for (int i = 0; i < static_cast<int>(frontier.size()); ++i) {
                const int u = frontier[static_cast<std::size_t>(i)];
                for (int edge = graph.offsets[u]; edge < graph.offsets[u + 1]; ++edge) {
                    const int v = graph.adjacency[edge];
                    // Why this works: compare_exchange gives first-writer-wins,
                    // so each vertex is enqueued at most once.
                    int expected = -1;
                    if (dist[static_cast<std::size_t>(v)].compare_exchange_strong(
                            expected, level + 1, std::memory_order_acq_rel)) {
                        out.push_back(v);
                    }
                }
            }
        }

        std::vector<int> next;
        for (auto& bucket : local_next) {
            next.insert(next.end(), bucket.begin(), bucket.end());
        }
        frontier.swap(next);
        ++level;
    }

    for (int v = 0; v < graph.vertex_count; ++v) {
        if (dist[static_cast<std::size_t>(v)].load(std::memory_order_relaxed) == -1) {
            return false;
        }
    }
    return true;
}

bool union_find_openmp_connected(const Graph& graph) {
    if (graph.vertex_count <= 1) {
        return true;
    }

    std::vector<std::atomic<int>> parent(graph.vertex_count);
    for (int v = 0; v < graph.vertex_count; ++v) {
        parent[static_cast<std::size_t>(v)].store(v, std::memory_order_relaxed);
    }

#pragma omp parallel for schedule(static)
    for (int edge = 0; edge < static_cast<int>(graph.edge_u.size()); ++edge) {
        const int u = graph.edge_u[static_cast<std::size_t>(edge)];
        const int v = graph.edge_v[static_cast<std::size_t>(edge)];

        while (true) {
            const int ru = find_root_atomic(parent, u);
            const int rv = find_root_atomic(parent, v);
            if (ru == rv) {
                break;
            }

            const int high = std::max(ru, rv);
            const int low = std::min(ru, rv);
            // Why this works: CAS links one root under another atomically and
            // preserves an acyclic parent forest.
            int expected = high;
            if (parent[static_cast<std::size_t>(high)].compare_exchange_weak(
                    expected, low, std::memory_order_acq_rel)) {
                break;
            }
            // TODO(perf): Add bounded retries or cached root refresh to reduce
            // CAS contention on dense graphs.
        }
    }

    const int root0 = find_root_atomic(parent, 0);
#pragma omp parallel for schedule(static)
    for (int v = 0; v < graph.vertex_count; ++v) {
        parent[static_cast<std::size_t>(v)].store(find_root_atomic(parent, v), std::memory_order_release);
    }

    for (int v = 1; v < graph.vertex_count; ++v) {
        if (parent[static_cast<std::size_t>(v)].load(std::memory_order_relaxed) != root0) {
            return false;
        }
    }
    return true;
}

bool shiloach_vishkin_openmp_connected(const Graph& graph) {
    if (graph.vertex_count <= 1) {
        return true;
    }

    std::vector<std::atomic<int>> parent(graph.vertex_count);
    for (int v = 0; v < graph.vertex_count; ++v) {
        parent[static_cast<std::size_t>(v)].store(v, std::memory_order_relaxed);
    }

    bool changed = true;
    int iteration = 0;
    const int max_iterations =
        std::max(8, 4 * static_cast<int>(std::log2(static_cast<double>(graph.vertex_count) + 1.0)));

    while (changed && iteration < max_iterations) {
        int changed_flag = 0;
        // Why this works: hook + pointer jumping monotonically shortens parent
        // chains until component representatives stabilize.

#pragma omp parallel for reduction(| : changed_flag) schedule(static)
        for (int edge = 0; edge < static_cast<int>(graph.edge_u.size()); ++edge) {
            const int u = graph.edge_u[static_cast<std::size_t>(edge)];
            const int v = graph.edge_v[static_cast<std::size_t>(edge)];
            while (true) {
                const int ru = find_root_atomic(parent, u);
                const int rv = find_root_atomic(parent, v);
                if (ru == rv) {
                    break;
                }
                const int high = std::max(ru, rv);
                const int low = std::min(ru, rv);
                int current = parent[static_cast<std::size_t>(high)].load(std::memory_order_acquire);
                if (current <= low) {
                    break;
                }
                if (parent[static_cast<std::size_t>(high)].compare_exchange_weak(
                        current, low, std::memory_order_acq_rel)) {
                    changed_flag = 1;
                    break;
                }
            }
        }

#pragma omp parallel for reduction(| : changed_flag) schedule(static)
        for (int v = 0; v < graph.vertex_count; ++v) {
            while (true) {
                int current = parent[static_cast<std::size_t>(v)].load(std::memory_order_acquire);
                const int grandparent = parent[static_cast<std::size_t>(current)].load(std::memory_order_acquire);
                if (current == grandparent) {
                    break;
                }
                if (parent[static_cast<std::size_t>(v)].compare_exchange_weak(
                        current, grandparent, std::memory_order_acq_rel)) {
                    changed_flag = 1;
                }
            }
        }

        changed = (changed_flag != 0);
        ++iteration;
    }

    const int root0 = find_root_atomic(parent, 0);
#pragma omp parallel for schedule(static)
    for (int v = 0; v < graph.vertex_count; ++v) {
        parent[static_cast<std::size_t>(v)].store(find_root_atomic(parent, v), std::memory_order_release);
    }

    for (int v = 1; v < graph.vertex_count; ++v) {
        if (parent[static_cast<std::size_t>(v)].load(std::memory_order_relaxed) != root0) {
            return false;
        }
    }
    return true;
}

FlowResult solve_edmonds_karp_openmp(const Graph& graph, int source, int sink) {
    FlowNetwork network = reliability::build_edge_connectivity_network(graph, source, sink);
    int max_flow = 0;

    while (true) {
        // TODO(perf): Reuse parent/frontier buffers between augmenting-path
        // searches instead of re-allocating each iteration.
        std::vector<std::atomic<int>> parent_edge(static_cast<std::size_t>(network.vertex_count));
        for (int v = 0; v < network.vertex_count; ++v) {
            parent_edge[static_cast<std::size_t>(v)].store(-1, std::memory_order_relaxed);
        }
        parent_edge[static_cast<std::size_t>(network.source)].store(-2, std::memory_order_relaxed);

        std::vector<int> frontier(1, network.source);

        while (!frontier.empty() &&
               parent_edge[static_cast<std::size_t>(network.sink)].load(std::memory_order_acquire) == -1) {
            const int thread_count = std::max(1, omp_get_max_threads());
            std::vector<std::vector<int>> local_next(static_cast<std::size_t>(thread_count));

#pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                std::vector<int>& out = local_next[static_cast<std::size_t>(tid)];
                out.clear();

#pragma omp for schedule(dynamic, 64)
                for (int i = 0; i < static_cast<int>(frontier.size()); ++i) {
                    const int u = frontier[static_cast<std::size_t>(i)];
                    for (int edge_index : network.adjacency[static_cast<std::size_t>(u)]) {
                        if (reliability::residual_capacity(network, edge_index) <= 0) {
                            continue;
                        }
                        const int v = network.edges[static_cast<std::size_t>(edge_index)].to;
                        int expected = -1;
                        if (parent_edge[static_cast<std::size_t>(v)].compare_exchange_strong(
                                expected, edge_index, std::memory_order_acq_rel)) {
                            out.push_back(v);
                        }
                    }
                }
            }

            std::vector<int> next;
            for (auto& bucket : local_next) {
                next.insert(next.end(), bucket.begin(), bucket.end());
            }
            frontier.swap(next);
        }

        if (parent_edge[static_cast<std::size_t>(network.sink)].load(std::memory_order_acquire) == -1) {
            break;
        }

        std::vector<int> parent_vector(static_cast<std::size_t>(network.vertex_count), -1);
        for (int v = 0; v < network.vertex_count; ++v) {
            parent_vector[static_cast<std::size_t>(v)] =
                parent_edge[static_cast<std::size_t>(v)].load(std::memory_order_relaxed);
        }

        max_flow += reliability::augment_from_parents(network, parent_vector);
    }

    return FlowResult{max_flow, reliability::decompose_path_lengths(network)};
}

template <typename Solver>
double all_terminal_lower_bound_parallel_targets(const Graph& graph, double edge_probability, Solver&& solver) {
    if (graph.vertex_count <= 1) {
        return 1.0;
    }

    double bound_product = 1.0;
#pragma omp parallel for reduction(* : bound_product) schedule(dynamic, 1)
    for (int sink = 1; sink < graph.vertex_count; ++sink) {
        const FlowResult result = solver(graph, 0, sink);
        const double terminal_bound = reliability::terminal_path_lower_bound(result.path_lengths, edge_probability);
        bound_product *= terminal_bound;
        // TODO(perf): Add chunked reduction with early-zero short-circuit to
        // skip unnecessary sink computations.
    }

    return std::clamp(bound_product, 0.0, 1.0);
}

__device__ __forceinline__ int device_find_root(const int* parent, int v) {
    int p = parent[v];
    while (p != parent[p]) {
        p = parent[p];
    }
    return p;
}

__global__ void bfs_expand_kernel(const int* offsets,
                                  const int* adjacency,
                                  const int* frontier,
                                  int frontier_size,
                                  int* next_frontier,
                                  int* next_size,
                                  int* dist,
                                  int level) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = global_thread >> 5;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    if (total_warps <= 0) {
        return;
    }

    // One warp expands one frontier vertex, improving load balancing for
    // skewed degree distributions and reducing idle SM/L1/L2 slices.
    for (int frontier_idx = warp; frontier_idx < frontier_size; frontier_idx += total_warps) {
        const int u = frontier[frontier_idx];
        const int begin = offsets[u];
        const int end = offsets[u + 1];
        for (int edge = begin + lane; edge < end; edge += 32) {
            const int v = adjacency[edge];
            if (atomicCAS(dist + v, -1, level + 1) == -1) {
                const int position = atomicAdd(next_size, 1);
                next_frontier[position] = v;
            }
        }
    }
}

struct DeviceGraph {
    explicit DeviceGraph(const Graph& host_graph)
        : vertex_count(host_graph.vertex_count),
          edge_count(static_cast<int>(host_graph.edge_u.size())),
          d_offsets(nullptr),
          d_adjacency(nullptr),
          d_edge_u(nullptr),
          d_edge_v(nullptr) {
        CUDA_CHECK(cudaMalloc(&d_offsets, host_graph.offsets.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_adjacency, host_graph.adjacency.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_edge_u, host_graph.edge_u.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_edge_v, host_graph.edge_v.size() * sizeof(int)));

        CUDA_CHECK(cudaMemcpy(d_offsets,
                              host_graph.offsets.data(),
                              host_graph.offsets.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_adjacency,
                              host_graph.adjacency.data(),
                              host_graph.adjacency.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_u,
                              host_graph.edge_u.data(),
                              host_graph.edge_u.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_v,
                              host_graph.edge_v.data(),
                              host_graph.edge_v.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
    }

    DeviceGraph(const DeviceGraph&) = delete;
    DeviceGraph& operator=(const DeviceGraph&) = delete;

    ~DeviceGraph() {
        if (d_offsets != nullptr) {
            cudaFree(d_offsets);
        }
        if (d_adjacency != nullptr) {
            cudaFree(d_adjacency);
        }
        if (d_edge_u != nullptr) {
            cudaFree(d_edge_u);
        }
        if (d_edge_v != nullptr) {
            cudaFree(d_edge_v);
        }
    }

    int vertex_count = 0;
    int edge_count = 0;
    int* d_offsets;
    int* d_adjacency;
    int* d_edge_u;
    int* d_edge_v;
};

inline int current_cuda_sm_count() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 1;
    }
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device) != cudaSuccess) {
        return 1;
    }
    return std::max(1, props.multiProcessorCount);
}

struct DeviceSampleEdgeBatch {
    explicit DeviceSampleEdgeBatch(const std::vector<Graph>& samples)
        : sample_count(static_cast<int>(samples.size())),
          vertex_count(samples.empty() ? 0 : samples.front().vertex_count),
          total_edge_count(0),
          max_edge_count(0),
          d_sample_offsets(nullptr),
          d_edge_u(nullptr),
          d_edge_v(nullptr) {
        std::vector<int> sample_offsets(static_cast<std::size_t>(sample_count) + 1, 0);
        std::vector<int> flat_edge_u;
        std::vector<int> flat_edge_v;

        for (int sample = 0; sample < sample_count; ++sample) {
            const Graph& graph = samples[static_cast<std::size_t>(sample)];
            if (graph.vertex_count != vertex_count) {
                throw std::invalid_argument("All sampled graphs must have the same vertex count");
            }
            const int edge_count = static_cast<int>(graph.edge_u.size());
            total_edge_count += edge_count;
            max_edge_count = std::max(max_edge_count, edge_count);
            sample_offsets[static_cast<std::size_t>(sample) + 1] = total_edge_count;
            flat_edge_u.insert(flat_edge_u.end(), graph.edge_u.begin(), graph.edge_u.end());
            flat_edge_v.insert(flat_edge_v.end(), graph.edge_v.begin(), graph.edge_v.end());
        }

        CUDA_CHECK(cudaMalloc(&d_sample_offsets, sample_offsets.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_sample_offsets,
                              sample_offsets.data(),
                              sample_offsets.size() * sizeof(int),
                              cudaMemcpyHostToDevice));

        if (total_edge_count > 0) {
            CUDA_CHECK(cudaMalloc(&d_edge_u, flat_edge_u.size() * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_edge_v, flat_edge_v.size() * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_edge_u,
                                  flat_edge_u.data(),
                                  flat_edge_u.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_edge_v,
                                  flat_edge_v.data(),
                                  flat_edge_v.size() * sizeof(int),
                                  cudaMemcpyHostToDevice));
        }
    }

    DeviceSampleEdgeBatch(const DeviceSampleEdgeBatch&) = delete;
    DeviceSampleEdgeBatch& operator=(const DeviceSampleEdgeBatch&) = delete;

    ~DeviceSampleEdgeBatch() {
        if (d_sample_offsets != nullptr) {
            cudaFree(d_sample_offsets);
        }
        if (d_edge_u != nullptr) {
            cudaFree(d_edge_u);
        }
        if (d_edge_v != nullptr) {
            cudaFree(d_edge_v);
        }
    }

    int sample_count = 0;
    int vertex_count = 0;
    int total_edge_count = 0;
    int max_edge_count = 0;
    int* d_sample_offsets;
    int* d_edge_u;
    int* d_edge_v;
};

struct ComponentBatchWorkspace {
    ComponentBatchWorkspace(int sample_count, int vertex_count)
        : sample_count(sample_count),
          vertex_count(vertex_count),
          d_parent(nullptr),
          d_changed(nullptr),
          d_changed_count(nullptr),
          d_connected_count(nullptr) {
        CUDA_CHECK(cudaMalloc(&d_parent, static_cast<std::size_t>(sample_count) *
                                             static_cast<std::size_t>(vertex_count) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_changed, sample_count * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_changed_count, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_connected_count, sizeof(int)));
    }

    ComponentBatchWorkspace(const ComponentBatchWorkspace&) = delete;
    ComponentBatchWorkspace& operator=(const ComponentBatchWorkspace&) = delete;

    ~ComponentBatchWorkspace() {
        if (d_parent != nullptr) {
            cudaFree(d_parent);
        }
        if (d_changed != nullptr) {
            cudaFree(d_changed);
        }
        if (d_changed_count != nullptr) {
            cudaFree(d_changed_count);
        }
        if (d_connected_count != nullptr) {
            cudaFree(d_connected_count);
        }
    }

    int sample_count = 0;
    int vertex_count = 0;
    int* d_parent;
    int* d_changed;
    int* d_changed_count;
    int* d_connected_count;
};

struct ComponentBatchLaunchConfig {
    int vertex_blocks = 1;
    int sample_blocks = 1;
    int edge_blocks_per_trial = 1;
};

inline ComponentBatchLaunchConfig make_component_batch_launch_config(const DeviceSampleEdgeBatch& batch) {
    const int sm_count = current_cuda_sm_count();
    const int block_size = 256;
    return ComponentBatchLaunchConfig{
        std::max(1, std::max(sm_count, (batch.vertex_count + block_size - 1) / block_size)),
        std::max(1, (batch.sample_count + block_size - 1) / block_size),
        std::max(1, std::max(sm_count * 2, (batch.max_edge_count + block_size - 1) / block_size))};
}

__global__ void init_parent_batch_kernel(int vertex_count, int sample_count, int* parent) {
    const int sample = blockIdx.y;
    if (sample >= sample_count) {
        return;
    }

    const int base = sample * vertex_count;
    const int stride = gridDim.x * blockDim.x;
    for (int vertex = blockIdx.x * blockDim.x + threadIdx.x; vertex < vertex_count; vertex += stride) {
        parent[base + vertex] = vertex;
    }
}

__global__ void union_edges_batch_kernel(const int* sample_offsets,
                                         const int* edge_u,
                                         const int* edge_v,
                                         int sample_count,
                                         int vertex_count,
                                         int* parent) {
    const int sample = blockIdx.y;
    if (sample >= sample_count) {
        return;
    }

    int* sample_parent = parent + sample * vertex_count;
    const int begin = sample_offsets[sample];
    const int end = sample_offsets[sample + 1];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = begin + tid; idx < end; idx += stride) {
        const int u = edge_u[idx];
        const int v = edge_v[idx];
        while (true) {
            const int ru = device_find_root(sample_parent, u);
            const int rv = device_find_root(sample_parent, v);
            if (ru == rv) {
                break;
            }

            const int high = max(ru, rv);
            const int low = min(ru, rv);
            const int previous = atomicCAS(sample_parent + high, high, low);
            if (previous == high || previous == low) {
                break;
            }
        }
    }
}

__global__ void sv_hook_batch_kernel(const int* sample_offsets,
                                     const int* edge_u,
                                     const int* edge_v,
                                     int sample_count,
                                     int vertex_count,
                                     int* parent,
                                     int* changed) {
    const int sample = blockIdx.y;
    if (sample >= sample_count) {
        return;
    }

    int* sample_parent = parent + sample * vertex_count;
    const int begin = sample_offsets[sample];
    const int end = sample_offsets[sample + 1];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = begin + tid; idx < end; idx += stride) {
        const int u = edge_u[idx];
        const int v = edge_v[idx];
        const int ru = device_find_root(sample_parent, u);
        const int rv = device_find_root(sample_parent, v);
        if (ru == rv) {
            continue;
        }

        const int high = max(ru, rv);
        const int low = min(ru, rv);
        const int previous = atomicMin(sample_parent + high, low);
        if (previous > low) {
            atomicExch(changed + sample, 1);
        }
    }
}

__global__ void compress_paths_batch_kernel(int vertex_count, int sample_count, int* parent, int* changed) {
    const int sample = blockIdx.y;
    if (sample >= sample_count) {
        return;
    }

    int* sample_parent = parent + sample * vertex_count;
    const int stride = gridDim.x * blockDim.x;
    for (int vertex = blockIdx.x * blockDim.x + threadIdx.x; vertex < vertex_count; vertex += stride) {
        int root = vertex;
        while (root != sample_parent[root]) {
            root = sample_parent[root];
        }
        if (sample_parent[vertex] != root) {
            sample_parent[vertex] = root;
            if (changed != nullptr) {
                atomicExch(changed + sample, 1);
            }
        }
    }
}

__global__ void count_changed_batch_kernel(int sample_count, const int* changed, int* changed_count) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= sample_count) {
        return;
    }
    if (changed[sample] != 0) {
        atomicAdd(changed_count, 1);
    }
}

__global__ void count_connected_batch_kernel(int vertex_count,
                                             int sample_count,
                                             const int* parent,
                                             int* connected_count) {
    const int sample = blockIdx.x;
    if (sample >= sample_count) {
        return;
    }

    __shared__ int mismatch;
    if (threadIdx.x == 0) {
        mismatch = 0;
    }
    __syncthreads();

    const int* sample_parent = parent + sample * vertex_count;
    const int root = sample_parent[0];
    for (int vertex = threadIdx.x + 1; vertex < vertex_count; vertex += blockDim.x) {
        if (sample_parent[vertex] != root) {
            atomicExch(&mismatch, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && mismatch == 0) {
        atomicAdd(connected_count, 1);
    }
}

inline double run_union_find_cuda_batch(const DeviceSampleEdgeBatch& batch,
                                        ComponentBatchWorkspace& workspace,
                                        const ComponentBatchLaunchConfig& launch) {
    if (batch.sample_count == 0) {
        return 1.0;
    }

    const dim3 vertex_grid(launch.vertex_blocks, batch.sample_count);
    init_parent_batch_kernel<<<vertex_grid, 256>>>(batch.vertex_count, batch.sample_count, workspace.d_parent);
    CUDA_CHECK(cudaGetLastError());

    if (batch.total_edge_count > 0) {
        union_edges_batch_kernel<<<dim3(launch.edge_blocks_per_trial, batch.sample_count), 256>>>(
            batch.d_sample_offsets,
            batch.d_edge_u,
            batch.d_edge_v,
            batch.sample_count,
            batch.vertex_count,
            workspace.d_parent);
        CUDA_CHECK(cudaGetLastError());
    }

    compress_paths_batch_kernel<<<vertex_grid, 256>>>(
        batch.vertex_count,
        batch.sample_count,
        workspace.d_parent,
        nullptr);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemset(workspace.d_connected_count, 0, sizeof(int)));
    count_connected_batch_kernel<<<batch.sample_count, 256>>>(
        batch.vertex_count,
        batch.sample_count,
        workspace.d_parent,
        workspace.d_connected_count);
    CUDA_CHECK(cudaGetLastError());

    int connected_count = 0;
    CUDA_CHECK(cudaMemcpy(&connected_count,
                          workspace.d_connected_count,
                          sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    return static_cast<double>(connected_count) / static_cast<double>(batch.sample_count);
}

inline double run_shiloach_vishkin_cuda_batch(const DeviceSampleEdgeBatch& batch,
                                              ComponentBatchWorkspace& workspace,
                                              const ComponentBatchLaunchConfig& launch) {
    if (batch.sample_count == 0) {
        return 1.0;
    }

    const dim3 vertex_grid(launch.vertex_blocks, batch.sample_count);
    init_parent_batch_kernel<<<vertex_grid, 256>>>(batch.vertex_count, batch.sample_count, workspace.d_parent);
    CUDA_CHECK(cudaGetLastError());

    const int max_iterations =
        std::max(8, 4 * static_cast<int>(std::log2(static_cast<double>(batch.vertex_count) + 1.0)));
    int changed_count = batch.sample_count;
    int iteration = 0;

    while (changed_count > 0 && iteration < max_iterations) {
        CUDA_CHECK(cudaMemset(workspace.d_changed, 0, batch.sample_count * sizeof(int)));
        if (batch.total_edge_count > 0) {
            sv_hook_batch_kernel<<<dim3(launch.edge_blocks_per_trial, batch.sample_count), 256>>>(
                batch.d_sample_offsets,
                batch.d_edge_u,
                batch.d_edge_v,
                batch.sample_count,
                batch.vertex_count,
                workspace.d_parent,
                workspace.d_changed);
            CUDA_CHECK(cudaGetLastError());
        }

        compress_paths_batch_kernel<<<vertex_grid, 256>>>(
            batch.vertex_count,
            batch.sample_count,
            workspace.d_parent,
            workspace.d_changed);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemset(workspace.d_changed_count, 0, sizeof(int)));
        count_changed_batch_kernel<<<launch.sample_blocks, 256>>>(
            batch.sample_count,
            workspace.d_changed,
            workspace.d_changed_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&changed_count,
                              workspace.d_changed_count,
                              sizeof(int),
                              cudaMemcpyDeviceToHost));
        ++iteration;
    }

    CUDA_CHECK(cudaMemset(workspace.d_connected_count, 0, sizeof(int)));
    count_connected_batch_kernel<<<batch.sample_count, 256>>>(
        batch.vertex_count,
        batch.sample_count,
        workspace.d_parent,
        workspace.d_connected_count);
    CUDA_CHECK(cudaGetLastError());

    int connected_count = 0;
    CUDA_CHECK(cudaMemcpy(&connected_count,
                          workspace.d_connected_count,
                          sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    return static_cast<double>(connected_count) / static_cast<double>(batch.sample_count);
}

std::vector<int> bfs_cuda(const Graph& graph) {
    DeviceGraph device_graph(graph);
    int* d_dist = nullptr;
    int* d_frontier = nullptr;
    int* d_next_frontier = nullptr;
    int* d_next_size = nullptr;

    CUDA_CHECK(cudaMalloc(&d_dist, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_frontier, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next_frontier, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next_size, sizeof(int)));

    CUDA_CHECK(cudaMemset(d_dist, 0xFF, graph.vertex_count * sizeof(int)));
    const int source = 0;
    const int zero = 0;
    CUDA_CHECK(cudaMemcpy(d_frontier, &source, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dist + source, &zero, sizeof(int), cudaMemcpyHostToDevice));

    int frontier_size = 1;
    int level = 0;
    const int block_size = 256;

    while (frontier_size > 0) {
        CUDA_CHECK(cudaMemset(d_next_size, 0, sizeof(int)));
        const int blocks = (frontier_size + block_size - 1) / block_size;
        bfs_expand_kernel<<<blocks, block_size>>>(device_graph.d_offsets,
                                                  device_graph.d_adjacency,
                                                  d_frontier,
                                                  frontier_size,
                                                  d_next_frontier,
                                                  d_next_size,
                                                  d_dist,
                                                  level);
        CUDA_CHECK(cudaGetLastError());
        // TODO(perf): Copying frontier_size to host each level forces frequent
        // synchronization; move level control to device if possible.
        CUDA_CHECK(cudaMemcpy(&frontier_size, d_next_size, sizeof(int), cudaMemcpyDeviceToHost));
        std::swap(d_frontier, d_next_frontier);
        ++level;
    }

    std::vector<int> dist(graph.vertex_count);
    CUDA_CHECK(cudaMemcpy(dist.data(), d_dist, dist.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_dist));
    CUDA_CHECK(cudaFree(d_frontier));
    CUDA_CHECK(cudaFree(d_next_frontier));
    CUDA_CHECK(cudaFree(d_next_size));
    return dist;
}

bool all_vertices_reachable(const std::vector<int>& dist) {
    for (int value : dist) {
        if (value < 0) {
            return false;
        }
    }
    return true;
}

struct ExactRow {
    std::string backend;
    double estimate = 0.0;
    reliability::Stats stats;
    double speedup_vs_serial = 0.0;
    bool has_breakdown = false;
    reliability::Stats compute_stats;
    reliability::Stats overhead_stats;
};

struct BoundRow {
    std::string method;
    double value = 0.0;
    reliability::Stats stats;
    double speedup_vs_seq = 0.0;
};

int cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count;
}

void print_header(const StudyOptions& options, const std::vector<Scenario>& scenarios, bool cuda_enabled) {
    std::cout << "Parallel reliability study\n";
    std::cout << "  scenarios : " << scenarios.size() << "\n";
    std::cout << "  samples   : " << options.samples << "\n";
    std::cout << "  repeats   : " << options.repeats << "\n";
    std::cout << "  p         : " << std::fixed << std::setprecision(3) << options.edge_probability << "\n";
    std::cout << "  OpenMP    : max_threads=" << omp_get_max_threads()
              << ", active_threads=" << active_openmp_threads() << "\n";
    std::cout << "  CUDA      : " << (cuda_enabled ? "enabled" : "not available") << "\n\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const RuntimeOptions runtime = parse_options(argc, argv);
        const StudyOptions options = runtime.study;
        if (runtime.omp_threads > 0) {
            omp_set_num_threads(runtime.omp_threads);
        }
        const std::vector<Scenario> scenarios = reliability::build_scenarios(options);
        const bool cuda_enabled = cuda_device_count() > 0;
        if (cuda_enabled) {
            CUDA_CHECK(cudaSetDevice(0));
        }

        print_header(options, scenarios, cuda_enabled);

        for (std::size_t index = 0; index < scenarios.size(); ++index) {
            const Scenario& scenario = scenarios[index];
            const std::uint64_t scenario_seed =
                options.seed + static_cast<std::uint64_t>(index * 1009 + 17);
            const std::vector<Graph> samples = reliability::precompute_samples(
                scenario.graph,
                options.samples,
                options.edge_probability,
                scenario_seed);

            const TimedResult<double> serial_exact = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::monte_carlo_reliability(samples, [](const Graph& sample) {
                    return reliability::is_connected_serial_bfs(sample);
                });
            });

            std::vector<ExactRow> exact_rows;
            exact_rows.push_back(ExactRow{"Serial BFS", serial_exact.value, serial_exact.stats, 1.0});

            const TimedResult<double> omp_bfs = reliability::benchmark_value(options.repeats, [&]() {
                return monte_carlo_reliability_openmp_samples(samples, [](const Graph& sample) {
                    return bfs_openmp_connected(sample);
                });
            });
            exact_rows.push_back(ExactRow{
                "OpenMP BFS", omp_bfs.value, omp_bfs.stats, serial_exact.stats.avg_ms / omp_bfs.stats.avg_ms});

            const TimedResult<double> omp_union = reliability::benchmark_value(options.repeats, [&]() {
                return monte_carlo_reliability_openmp_samples(samples, [](const Graph& sample) {
                    return union_find_openmp_connected(sample);
                });
            });
            exact_rows.push_back(ExactRow{
                "OpenMP Union-Find", omp_union.value, omp_union.stats, serial_exact.stats.avg_ms / omp_union.stats.avg_ms});

            const TimedResult<double> omp_sv = reliability::benchmark_value(options.repeats, [&]() {
                return monte_carlo_reliability_openmp_samples(samples, [](const Graph& sample) {
                    return shiloach_vishkin_openmp_connected(sample);
                });
            });
            exact_rows.push_back(ExactRow{
                "OpenMP Shiloach-Vishkin", omp_sv.value, omp_sv.stats, serial_exact.stats.avg_ms / omp_sv.stats.avg_ms});

            const TimedResult<double> serial_mc_bfs = reliability::benchmark_value(options.repeats, [&]() {
                return mc_bfs::estimate_serial(
                    scenario.graph,
                    options.samples,
                    options.edge_probability,
                    scenario_seed);
            });
            exact_rows.push_back(ExactRow{"Serial MC BFS", serial_mc_bfs.value, serial_mc_bfs.stats, 1.0});

            const TimedResult<double> omp_mc_bfs = reliability::benchmark_value(options.repeats, [&]() {
                return mc_bfs::estimate_openmp(
                    scenario.graph,
                    options.samples,
                    options.edge_probability,
                    scenario_seed);
            });
            exact_rows.push_back(ExactRow{
                "OpenMP MC BFS",
                omp_mc_bfs.value,
                omp_mc_bfs.stats,
                serial_mc_bfs.stats.avg_ms / omp_mc_bfs.stats.avg_ms});

            if (cuda_enabled) {
                DeviceSampleEdgeBatch component_sample_batch(samples);
                const ComponentBatchLaunchConfig component_launch =
                    make_component_batch_launch_config(component_sample_batch);
                ComponentBatchWorkspace union_batch_workspace(
                    component_sample_batch.sample_count,
                    component_sample_batch.vertex_count);
                ComponentBatchWorkspace sv_batch_workspace(
                    component_sample_batch.sample_count,
                    component_sample_batch.vertex_count);

                reliability::Stats cuda_bfs_compute;
                reliability::Stats cuda_bfs_overhead;
                const TimedResult<double> cuda_bfs = benchmark_cuda_monte_carlo_breakdown(
                    options.repeats,
                    samples,
                    [](const Graph& sample) {
                        return all_vertices_reachable(bfs_cuda(sample));
                    },
                    &cuda_bfs_compute,
                    &cuda_bfs_overhead);
                // exact_rows.push_back(ExactRow{"CUDA BFS",cuda_bfs.value, cuda_bfs.stats,serial_exact.stats.avg_ms / cuda_bfs.stats.avg_ms, true,cuda_bfs_compute,cuda_bfs_overhead });

                reliability::Stats cuda_union_compute;
                reliability::Stats cuda_union_overhead;
                const TimedResult<double> cuda_union = benchmark_cuda_estimator_breakdown(
                    options.repeats,
                    [&]() {
                        return run_union_find_cuda_batch(
                            component_sample_batch,
                            union_batch_workspace,
                            component_launch);
                    },
                    &cuda_union_compute,
                    &cuda_union_overhead);
                exact_rows.push_back(ExactRow{
                    "CUDA Union-Find",
                    cuda_union.value,
                    cuda_union.stats,
                    serial_exact.stats.avg_ms / cuda_union.stats.avg_ms,
                    true,
                    //cuda_union_compute,
                    //cuda_union_overhead
                    });

                reliability::Stats cuda_sv_compute;
                reliability::Stats cuda_sv_overhead;
                const TimedResult<double> cuda_sv = benchmark_cuda_estimator_breakdown(
                    options.repeats,
                    [&]() {
                        return run_shiloach_vishkin_cuda_batch(
                            component_sample_batch,
                            sv_batch_workspace,
                            component_launch);
                    },
                    &cuda_sv_compute,
                    &cuda_sv_overhead);
                exact_rows.push_back(ExactRow{
                    "CUDA Shiloach-Vishkin",
                    cuda_sv.value,
                    cuda_sv.stats,
                    serial_exact.stats.avg_ms / cuda_sv.stats.avg_ms,
                    true,
                    //cuda_sv_compute,
                    //cuda_sv_overhead
                    });

                reliability::Stats cuda_mc_compute;
                reliability::Stats cuda_mc_overhead;
                const TimedResult<double> cuda_mc_bfs = benchmark_cuda_mc_bfs_breakdown(
                    options.repeats,
                    scenario.graph,
                    options.samples,
                    options.edge_probability,
                    scenario_seed,
                    &cuda_mc_compute,
                    &cuda_mc_overhead);
                    exact_rows.push_back(ExactRow{ "CUDA MC BFS", cuda_mc_bfs.value, cuda_mc_bfs.stats,  serial_mc_bfs.stats.avg_ms / cuda_mc_bfs.stats.avg_ms,    true, cuda_mc_compute, cuda_mc_overhead});
            }
            /*
            const TimedResult<double> ek_seq = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::all_terminal_lower_bound_sequential(
                    scenario.graph,
                    options.edge_probability,
                    [](const Graph& graph, int source, int sink) {
                        return reliability::solve_edmonds_karp_sequential(graph, source, sink);
                    });
            });

            const TimedResult<double> ek_omp = reliability::benchmark_value(options.repeats, [&]() {
                return all_terminal_lower_bound_parallel_targets(
                    scenario.graph,
                    options.edge_probability,
                    [](const Graph& graph, int source, int sink) {
                        return solve_edmonds_karp_openmp(graph, source, sink);
                    });
            });

            const TimedResult<double> pr_seq = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::all_terminal_lower_bound_sequential(
                    scenario.graph,
                    options.edge_probability,
                    [](const Graph& graph, int source, int sink) {
                        return reliability::solve_push_relabel_sequential(graph, source, sink);
                    });
            });

            const TimedResult<double> pr_omp = reliability::benchmark_value(options.repeats, [&]() {
                return all_terminal_lower_bound_parallel_targets(
                    scenario.graph,
                    options.edge_probability,
                    [](const Graph& graph, int source, int sink) {
                        return reliability::solve_push_relabel_sequential(graph, source, sink);
                    });
            });

            const TimedResult<int> min_cut = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::stoer_wagner_min_cut(scenario.graph);
            });
            const double upper_bound = reliability::upper_bound_from_min_cut(min_cut.value, options.edge_probability);

            const std::vector<BoundRow> bound_rows = {
                BoundRow{"Edmonds-Karp seq", ek_seq.value, ek_seq.stats, 1.0},
                BoundRow{"Edmonds-Karp OpenMP", ek_omp.value, ek_omp.stats, ek_seq.stats.avg_ms / ek_omp.stats.avg_ms},
                BoundRow{"Push-Relabel seq", pr_seq.value, pr_seq.stats, 1.0},
                BoundRow{"Push-Relabel OpenMP", pr_omp.value, pr_omp.stats, pr_seq.stats.avg_ms / pr_omp.stats.avg_ms},
            }; 
            */
            std::cout << scenario.family << " / " << scenario.label
                      << "  (n=" << scenario.graph.vertex_count
                      << ", m=" << scenario.graph.edge_u.size() << ")\n";

            std::cout << "  Monte Carlo exact reliability\n";
            for (const ExactRow& row : exact_rows) {
                std::cout << "    " << std::left << std::setw(24) << row.backend
                          << " estimate=" << std::fixed << std::setprecision(6) << row.estimate
                          << "  avg_ms=" << std::setprecision(3) << row.stats.avg_ms
                          << "  speedup=" << row.speedup_vs_serial << "x";
                if (row.has_breakdown) {
                    std::cout << "  compute_ms=" << row.compute_stats.avg_ms
                              << "  overhead_ms=" << row.overhead_stats.avg_ms;
                    if (row.stats.avg_ms > 0.0) {
                        const double overhead_pct =
                            100.0 * row.overhead_stats.avg_ms / row.stats.avg_ms;
                        std::cout << "  overhead_pct=" << std::fixed << std::setprecision(1)
                                  << overhead_pct;
                    }
                }
                std::cout << "\n";
            }
            /*
            std::cout << "  Bounds\n";
            for (const BoundRow& row : bound_rows) {
                std::cout << "    " << std::left << std::setw(24) << row.method
                          << " value=" << std::fixed << std::setprecision(6) << row.value
                          << "  avg_ms=" << std::setprecision(3) << row.stats.avg_ms
                          << "  speedup=" << row.speedup_vs_seq << "x\n";
            }

            std::cout << "    " << std::left << std::setw(24) << "Stoer-Wagner upper"
                      << " value=" << std::fixed << std::setprecision(6) << upper_bound
                      << "  avg_ms=" << std::setprecision(3) << min_cut.stats.avg_ms
                      << "  min_cut=" << min_cut.value << "\n\n";
            */
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
