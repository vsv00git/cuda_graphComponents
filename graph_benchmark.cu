#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#ifdef _OPENMP
#include <omp.h>
#else
inline int omp_get_max_threads() { return 1; }
inline int omp_get_thread_num() { return 0; }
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

struct Graph {
    int vertex_count = 0;
    std::vector<int> offsets;
    std::vector<int> adjacency;
    std::vector<int> edge_u;
    std::vector<int> edge_v;
};

struct Options {
    int vertices = 100000;
    int average_degree = 8;
    int groups = 8;
    int bfs_source = 0;
    int warmup_runs = 1;
    int timed_runs = 5;
    std::uint64_t seed = 42;
};

struct Stats {
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

struct Row {
    std::string algorithm;
    std::string backend;
    Stats stats;
    double approx_medg_per_s = 0.0;
    bool valid = false;
};

template <typename T>
struct TimedRun {
    Stats stats;
    T result;
};

std::string help_text() {
    std::ostringstream out;
    out << "Usage: graph_benchmark.exe [options]\n"
        << "  --vertices <int>        Number of vertices (default: 100000)\n"
        << "  --degree <int>          Target average degree per vertex (default: 8)\n"
        << "  --groups <int>          Number of disconnected graph groups (default: 8)\n"
        << "  --source <int>          BFS source vertex (default: 0)\n"
        << "  --warmup <int>          Warmup runs per benchmark (default: 1)\n"
        << "  --runs <int>            Timed runs per benchmark (default: 5)\n"
        << "  --seed <uint64>         RNG seed (default: 42)\n"
        << "  --help                  Print this message\n";
    return out.str();
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string& name) -> const char* {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + name);
            }
            return argv[++i];
        };

        if (arg == "--vertices") {
            options.vertices = std::stoi(require_value(arg));
        } else if (arg == "--degree") {
            options.average_degree = std::stoi(require_value(arg));
        } else if (arg == "--groups") {
            options.groups = std::stoi(require_value(arg));
        } else if (arg == "--source") {
            options.bfs_source = std::stoi(require_value(arg));
        } else if (arg == "--warmup") {
            options.warmup_runs = std::stoi(require_value(arg));
        } else if (arg == "--runs") {
            options.timed_runs = std::stoi(require_value(arg));
        } else if (arg == "--seed") {
            options.seed = static_cast<std::uint64_t>(std::stoull(require_value(arg)));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << help_text();
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }

    if (options.vertices <= 0) {
        throw std::invalid_argument("--vertices must be positive");
    }
    if (options.average_degree <= 0) {
        throw std::invalid_argument("--degree must be positive");
    }
    if (options.groups <= 0 || options.groups > options.vertices) {
        throw std::invalid_argument("--groups must be in [1, vertices]");
    }
    if (options.bfs_source < 0 || options.bfs_source >= options.vertices) {
        throw std::invalid_argument("--source must be in [0, vertices)");
    }
    if (options.warmup_runs < 0 || options.timed_runs <= 0) {
        throw std::invalid_argument("--warmup must be >= 0 and --runs must be > 0");
    }
    return options;
}

std::uint64_t edge_key(int a, int b) {
    const std::uint32_t lo = static_cast<std::uint32_t>(std::min(a, b));
    const std::uint32_t hi = static_cast<std::uint32_t>(std::max(a, b));
    return (static_cast<std::uint64_t>(lo) << 32) | hi;
}

Graph generate_block_graph(int vertices, int average_degree, int groups, std::uint64_t seed) {
    Graph graph;
    graph.vertex_count = vertices;

    std::vector<int> group_start(groups + 1, 0);
    for (int g = 0; g < groups; ++g) {
        group_start[g] = static_cast<int>((static_cast<long long>(g) * vertices) / groups);
    }
    group_start[groups] = vertices;

    const std::size_t target_edges =
        std::max<std::size_t>(vertices > groups ? vertices - groups : 0,
                              static_cast<std::size_t>(vertices) * static_cast<std::size_t>(average_degree) / 2ULL);

    graph.edge_u.reserve(target_edges);
    graph.edge_v.reserve(target_edges);

    std::unordered_set<std::uint64_t> seen;
    seen.reserve(target_edges * 2ULL + 1ULL);

    auto add_edge = [&](int u, int v) {
        if (u == v) {
            return;
        }
        const std::uint64_t key = edge_key(u, v);
        if (seen.insert(key).second) {
            graph.edge_u.push_back(std::min(u, v));
            graph.edge_v.push_back(std::max(u, v));
        }
    };

    for (int g = 0; g < groups; ++g) {
        const int begin = group_start[g];
        const int end = group_start[g + 1];
        for (int v = begin; v + 1 < end; ++v) {
            add_edge(v, v + 1);
        }
    }

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> group_dist(0, groups - 1);

    while (graph.edge_u.size() < target_edges) {
        const int group = group_dist(rng);
        const int begin = group_start[group];
        const int end = group_start[group + 1];
        if (end - begin <= 1) {
            continue;
        }
        std::uniform_int_distribution<int> vertex_dist(begin, end - 1);
        add_edge(vertex_dist(rng), vertex_dist(rng));
    }

    std::vector<int> degree(vertices, 0);
    for (std::size_t i = 0; i < graph.edge_u.size(); ++i) {
        ++degree[graph.edge_u[i]];
        ++degree[graph.edge_v[i]];
    }

    graph.offsets.resize(vertices + 1, 0);
    for (int v = 0; v < vertices; ++v) {
        graph.offsets[v + 1] = graph.offsets[v] + degree[v];
    }

    graph.adjacency.resize(graph.offsets.back());
    std::vector<int> cursor = graph.offsets;
    for (std::size_t i = 0; i < graph.edge_u.size(); ++i) {
        const int u = graph.edge_u[i];
        const int v = graph.edge_v[i];
        graph.adjacency[cursor[u]++] = v;
        graph.adjacency[cursor[v]++] = u;
    }

    return graph;
}

std::vector<int> bfs_serial(const Graph& graph, int source) {
    std::vector<int> dist(graph.vertex_count, -1);
    std::vector<int> frontier(1, source);
    dist[source] = 0;

    int level = 0;
    while (!frontier.empty()) {
        std::vector<int> next;
        for (int u : frontier) {
            for (int edge = graph.offsets[u]; edge < graph.offsets[u + 1]; ++edge) {
                const int v = graph.adjacency[edge];
                if (dist[v] == -1) {
                    dist[v] = level + 1;
                    next.push_back(v);
                }
            }
        }
        frontier.swap(next);
        ++level;
    }
    return dist;
}

struct SequentialDsu {
    explicit SequentialDsu(int n) : parent(n), rank(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void unite(int a, int b) {
        int ra = find(a);
        int rb = find(b);
        if (ra == rb) {
            return;
        }
        if (rank[ra] < rank[rb]) {
            std::swap(ra, rb);
        }
        parent[rb] = ra;
        if (rank[ra] == rank[rb]) {
            ++rank[ra];
        }
    }

    std::vector<int> parent;
    std::vector<int> rank;
};

std::vector<int> connected_components_serial(const Graph& graph) {
    SequentialDsu dsu(graph.vertex_count);
    for (std::size_t i = 0; i < graph.edge_u.size(); ++i) {
        dsu.unite(graph.edge_u[i], graph.edge_v[i]);
    }

    std::vector<int> labels(graph.vertex_count);
    for (int v = 0; v < graph.vertex_count; ++v) {
        labels[v] = dsu.find(v);
    }
    return labels;
}

int find_root_atomic(const std::vector<std::atomic<int>>& parent, int vertex) {
    int p = parent[vertex].load(std::memory_order_acquire);
    while (true) {
        const int gp = parent[p].load(std::memory_order_acquire);
        if (p == gp) {
            return p;
        }
        p = gp;
    }
}

std::vector<int> bfs_openmp(const Graph& graph, int source) {
    std::vector<std::atomic<int>> dist(graph.vertex_count);
    for (int v = 0; v < graph.vertex_count; ++v) {
        dist[v].store(-1, std::memory_order_relaxed);
    }
    dist[source].store(0, std::memory_order_relaxed);

    std::vector<int> frontier(1, source);
    int level = 0;

    while (!frontier.empty()) {
        const int thread_count = std::max(1, omp_get_max_threads());
        std::vector<std::vector<int>> local_next(static_cast<std::size_t>(thread_count));

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            std::vector<int>& out = local_next[static_cast<std::size_t>(tid)];
            out.clear();

#pragma omp for schedule(dynamic, 512)
            for (int i = 0; i < static_cast<int>(frontier.size()); ++i) {
                const int u = frontier[static_cast<std::size_t>(i)];
                for (int edge = graph.offsets[u]; edge < graph.offsets[u + 1]; ++edge) {
                    const int v = graph.adjacency[edge];
                    int expected = -1;
                    if (dist[v].compare_exchange_strong(expected, level + 1, std::memory_order_acq_rel)) {
                        out.push_back(v);
                    }
                }
            }
        }

        std::size_t next_size = 0;
        for (const auto& bucket : local_next) {
            next_size += bucket.size();
        }

        std::vector<int> next;
        next.reserve(next_size);
        for (auto& bucket : local_next) {
            next.insert(next.end(), bucket.begin(), bucket.end());
        }

        frontier.swap(next);
        ++level;
    }

    std::vector<int> result(graph.vertex_count);
#pragma omp parallel for
    for (int v = 0; v < graph.vertex_count; ++v) {
        result[v] = dist[v].load(std::memory_order_relaxed);
    }
    return result;
}

std::vector<int> union_find_openmp(const Graph& graph) {
    std::vector<std::atomic<int>> parent(graph.vertex_count);
    for (int v = 0; v < graph.vertex_count; ++v) {
        parent[v].store(v, std::memory_order_relaxed);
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
            int expected = high;
            if (parent[high].compare_exchange_weak(expected, low, std::memory_order_acq_rel)) {
                break;
            }
        }
    }

    std::vector<int> labels(graph.vertex_count);
#pragma omp parallel for schedule(static)
    for (int v = 0; v < graph.vertex_count; ++v) {
        const int root = find_root_atomic(parent, v);
        parent[v].store(root, std::memory_order_release);
        labels[v] = root;
    }

    return labels;
}

std::vector<int> shiloach_vishkin_openmp(const Graph& graph) {
    std::vector<std::atomic<int>> parent(graph.vertex_count);
    for (int v = 0; v < graph.vertex_count; ++v) {
        parent[v].store(v, std::memory_order_relaxed);
    }

    bool changed = true;
    int iteration = 0;
    const int max_iterations =
        std::max(8, 4 * static_cast<int>(std::log2(static_cast<double>(graph.vertex_count) + 1.0)));

    while (changed && iteration < max_iterations) {
        int changed_flag = 0;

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
                int current = parent[high].load(std::memory_order_acquire);
                if (current <= low) {
                    break;
                }
                if (parent[high].compare_exchange_weak(current, low, std::memory_order_acq_rel)) {
                    changed_flag = 1;
                    break;
                }
            }
        }

#pragma omp parallel for reduction(| : changed_flag) schedule(static)
        for (int v = 0; v < graph.vertex_count; ++v) {
            while (true) {
                int current = parent[v].load(std::memory_order_acquire);
                const int grandparent = parent[current].load(std::memory_order_acquire);
                if (current == grandparent) {
                    break;
                }
                if (parent[v].compare_exchange_weak(current, grandparent, std::memory_order_acq_rel)) {
                    changed_flag = 1;
                }
            }
        }

        changed = (changed_flag != 0);
        ++iteration;
    }

    std::vector<int> labels(graph.vertex_count);
#pragma omp parallel for schedule(static)
    for (int v = 0; v < graph.vertex_count; ++v) {
        const int root = find_root_atomic(parent, v);
        parent[v].store(root, std::memory_order_release);
        labels[v] = root;
    }

    return labels;
}

__global__ void init_parent_kernel(int n, int* parent) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        parent[idx] = idx;
    }
}

__device__ __forceinline__ int device_find_root(const int* parent, int v) {
    int p = parent[v];
    while (p != parent[p]) {
        p = parent[p];
    }
    return p;
}

__global__ void union_edges_kernel(int edge_count, const int* edge_u, const int* edge_v, int* parent) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = tid; idx < edge_count; idx += stride) {
        const int u = edge_u[idx];
        const int v = edge_v[idx];

        while (true) {
            const int ru = device_find_root(parent, u);
            const int rv = device_find_root(parent, v);
            if (ru == rv) {
                break;
            }

            const int high = max(ru, rv);
            const int low = min(ru, rv);
            const int previous = atomicCAS(parent + high, high, low);
            if (previous == high || previous == low) {
                break;
            }
        }
    }
}

__global__ void sv_hook_kernel(int edge_count, const int* edge_u, const int* edge_v, int* parent, int* changed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = tid; idx < edge_count; idx += stride) {
        const int u = edge_u[idx];
        const int v = edge_v[idx];
        const int ru = device_find_root(parent, u);
        const int rv = device_find_root(parent, v);
        if (ru == rv) {
            continue;
        }

        const int high = max(ru, rv);
        const int low = min(ru, rv);
        const int previous = atomicMin(parent + high, low);
        if (previous > low) {
            atomicExch(changed, 1);
        }
    }
}

__global__ void compress_paths_kernel(int n, int* parent, int* changed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int root = idx;
    while (root != parent[root]) {
        root = parent[root];
    }
    if (parent[idx] != root) {
        parent[idx] = root;
        if (changed != nullptr) {
            atomicExch(changed, 1);
        }
    }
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
          directed_edge_count(static_cast<int>(host_graph.adjacency.size())),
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

    DeviceGraph(DeviceGraph&& other) noexcept
        : vertex_count(other.vertex_count),
          edge_count(other.edge_count),
          directed_edge_count(other.directed_edge_count),
          d_offsets(other.d_offsets),
          d_adjacency(other.d_adjacency),
          d_edge_u(other.d_edge_u),
          d_edge_v(other.d_edge_v) {
        other.d_offsets = nullptr;
        other.d_adjacency = nullptr;
        other.d_edge_u = nullptr;
        other.d_edge_v = nullptr;
    }

    DeviceGraph& operator=(DeviceGraph&& other) noexcept {
        if (this != &other) {
            release();
            vertex_count = other.vertex_count;
            edge_count = other.edge_count;
            directed_edge_count = other.directed_edge_count;
            d_offsets = other.d_offsets;
            d_adjacency = other.d_adjacency;
            d_edge_u = other.d_edge_u;
            d_edge_v = other.d_edge_v;
            other.d_offsets = nullptr;
            other.d_adjacency = nullptr;
            other.d_edge_u = nullptr;
            other.d_edge_v = nullptr;
        }
        return *this;
    }

    ~DeviceGraph() {
        release();
    }

    void release() {
        if (d_offsets != nullptr) {
            cudaFree(d_offsets);
            d_offsets = nullptr;
        }
        if (d_adjacency != nullptr) {
            cudaFree(d_adjacency);
            d_adjacency = nullptr;
        }
        if (d_edge_u != nullptr) {
            cudaFree(d_edge_u);
            d_edge_u = nullptr;
        }
        if (d_edge_v != nullptr) {
            cudaFree(d_edge_v);
            d_edge_v = nullptr;
        }
    }

    int vertex_count = 0;
    int edge_count = 0;
    int directed_edge_count = 0;
    int* d_offsets;
    int* d_adjacency;
    int* d_edge_u;
    int* d_edge_v;
};

std::vector<int> union_find_cuda(const DeviceGraph& graph) {
    int* d_parent = nullptr;
    CUDA_CHECK(cudaMalloc(&d_parent, graph.vertex_count * sizeof(int)));

    const int block_size = 256;
    const int vertex_blocks = (graph.vertex_count + block_size - 1) / block_size;
    const int edge_blocks = (graph.edge_count + block_size - 1) / block_size;

    init_parent_kernel<<<vertex_blocks, block_size>>>(graph.vertex_count, d_parent);
    CUDA_CHECK(cudaGetLastError());

    union_edges_kernel<<<edge_blocks, block_size>>>(graph.edge_count, graph.d_edge_u, graph.d_edge_v, d_parent);
    CUDA_CHECK(cudaGetLastError());

    compress_paths_kernel<<<vertex_blocks, block_size>>>(graph.vertex_count, d_parent, nullptr);
    CUDA_CHECK(cudaGetLastError());

    std::vector<int> labels(graph.vertex_count);
    CUDA_CHECK(cudaMemcpy(labels.data(), d_parent, labels.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_parent));
    return labels;
}

std::vector<int> shiloach_vishkin_cuda(const DeviceGraph& graph) {
    int* d_parent = nullptr;
    int* d_changed = nullptr;
    CUDA_CHECK(cudaMalloc(&d_parent, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));

    const int block_size = 256;
    const int vertex_blocks = (graph.vertex_count + block_size - 1) / block_size;
    const int edge_blocks = (graph.edge_count + block_size - 1) / block_size;

    init_parent_kernel<<<vertex_blocks, block_size>>>(graph.vertex_count, d_parent);
    CUDA_CHECK(cudaGetLastError());

    int changed = 1;
    int iteration = 0;
    const int max_iterations =
        std::max(8, 4 * static_cast<int>(std::log2(static_cast<double>(graph.vertex_count) + 1.0)));

    while (changed && iteration < max_iterations) {
        changed = 0;
        CUDA_CHECK(cudaMemcpy(d_changed, &changed, sizeof(int), cudaMemcpyHostToDevice));

        sv_hook_kernel<<<edge_blocks, block_size>>>(graph.edge_count, graph.d_edge_u, graph.d_edge_v, d_parent, d_changed);
        CUDA_CHECK(cudaGetLastError());

        compress_paths_kernel<<<vertex_blocks, block_size>>>(graph.vertex_count, d_parent, d_changed);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        ++iteration;
    }

    std::vector<int> labels(graph.vertex_count);
    CUDA_CHECK(cudaMemcpy(labels.data(), d_parent, labels.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_parent));
    CUDA_CHECK(cudaFree(d_changed));
    return labels;
}

std::vector<int> bfs_cuda(const DeviceGraph& graph, int source) {
    int* d_dist = nullptr;
    int* d_frontier = nullptr;
    int* d_next_frontier = nullptr;
    int* d_next_size = nullptr;

    CUDA_CHECK(cudaMalloc(&d_dist, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_frontier, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next_frontier, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next_size, sizeof(int)));

    CUDA_CHECK(cudaMemset(d_dist, 0xFF, graph.vertex_count * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_frontier, &source, sizeof(int), cudaMemcpyHostToDevice));

    const int zero = 0;
    CUDA_CHECK(cudaMemcpy(d_dist + source, &zero, sizeof(int), cudaMemcpyHostToDevice));

    int frontier_size = 1;
    int level = 0;
    const int block_size = 256;

    while (frontier_size > 0) {
        CUDA_CHECK(cudaMemset(d_next_size, 0, sizeof(int)));
        const int blocks = (frontier_size + block_size - 1) / block_size;
        bfs_expand_kernel<<<blocks, block_size>>>(graph.d_offsets,
                                                  graph.d_adjacency,
                                                  d_frontier,
                                                  frontier_size,
                                                  d_next_frontier,
                                                  d_next_size,
                                                  d_dist,
                                                  level);
        CUDA_CHECK(cudaGetLastError());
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

std::vector<int> canonicalize_labels(std::vector<int> labels) {
    std::unordered_map<int, int> mapping;
    mapping.reserve(labels.size());
    int next = 0;
    for (int& label : labels) {
        auto it = mapping.find(label);
        if (it == mapping.end()) {
            it = mapping.emplace(label, next++).first;
        }
        label = it->second;
    }
    return labels;
}

bool same_partition(const std::vector<int>& lhs, const std::vector<int>& rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    return canonicalize_labels(lhs) == canonicalize_labels(rhs);
}

Stats compute_stats(const std::vector<double>& samples_ms) {
    Stats stats;
    stats.min_ms = *std::min_element(samples_ms.begin(), samples_ms.end());
    stats.max_ms = *std::max_element(samples_ms.begin(), samples_ms.end());
    stats.avg_ms =
        std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) / static_cast<double>(samples_ms.size());
    return stats;
}

template <typename Fn>
auto benchmark(Fn&& fn, int warmup_runs, int timed_runs) -> TimedRun<decltype(fn())> {
    using Result = decltype(fn());

    for (int i = 0; i < warmup_runs; ++i) {
        (void)fn();
    }

    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(timed_runs));
    std::optional<Result> first_result;

    for (int i = 0; i < timed_runs; ++i) {
        const auto start = std::chrono::high_resolution_clock::now();
        Result current = fn();
        const auto stop = std::chrono::high_resolution_clock::now();
        const double elapsed_ms =
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(stop - start).count();
        samples_ms.push_back(elapsed_ms);
        if (!first_result.has_value()) {
            first_result.emplace(std::move(current));
        }
    }

    return TimedRun<Result>{compute_stats(samples_ms), std::move(first_result.value())};
}

double approximate_medg_per_s(std::size_t edge_count, double avg_ms) {
    if (avg_ms <= 0.0) {
        return 0.0;
    }
    return static_cast<double>(edge_count) / (avg_ms * 1000.0);
}

void print_summary(const Graph& graph, const Options& options, const std::vector<Row>& rows) {
    std::cout << "\nGraph benchmark summary\n";
    std::cout << "  vertices          : " << graph.vertex_count << "\n";
    std::cout << "  undirected edges  : " << graph.edge_u.size() << "\n";
    std::cout << "  directed edges    : " << graph.adjacency.size() << "\n";
    std::cout << "  disconnected sets : " << options.groups << "\n";
    std::cout << "  warmup/timed runs : " << options.warmup_runs << "/" << options.timed_runs << "\n";
    std::cout << "  bfs source        : " << options.bfs_source << "\n\n";

    std::cout << std::left << std::setw(24) << "Algorithm"
              << std::setw(12) << "Backend"
              << std::setw(12) << "Avg ms"
              << std::setw(12) << "Min ms"
              << std::setw(12) << "Max ms"
              << std::setw(16) << "Approx MEdge/s"
              << std::setw(8) << "Valid"
              << "\n";

    std::cout << std::string(96, '-') << "\n";

    for (const Row& row : rows) {
        std::cout << std::left << std::setw(24) << row.algorithm
                  << std::setw(12) << row.backend
                  << std::setw(12) << std::fixed << std::setprecision(3) << row.stats.avg_ms
                  << std::setw(12) << row.stats.min_ms
                  << std::setw(12) << row.stats.max_ms
                  << std::setw(16) << row.approx_medg_per_s
                  << std::setw(8) << (row.valid ? "yes" : "no")
                  << "\n";
    }

    std::cout << "\nApprox MEdge/s uses input graph edges only, so multi-iteration methods like "
                 "Shiloach-Vishkin are best compared mainly by elapsed time.\n";
}

inline int count_connected_components(const std::vector<int>& labels) {
    int num_components = 0;
    // �������� �� ���� ��������
    for (size_t i = 0; i < labels.size(); ++i) {
        // ���� ������� ��������� ���� �� ���� � ��� ������ ����������
        if (labels[i] == static_cast<int>(i)) {
            num_components++;
        }
    }
    return num_components;
}

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);

        std::cout << "Generating graph..." << std::endl;
        const Graph graph = generate_block_graph(options.vertices,
                                                 options.average_degree,
                                                 options.groups,
                                                 options.seed);

        std::cout << "Building validation references..." << std::endl;
        const std::vector<int> bfs_reference = bfs_serial(graph, options.bfs_source);
        const std::vector<int> cc_reference = connected_components_serial(graph);

        // �������� ����: ������� � �����
        int total_components = count_connected_components(cc_reference);
        std::cout << "���������� ��������� ��������� � �����: " << total_components << "\n";

        CUDA_CHECK(cudaSetDevice(0));
        DeviceGraph device_graph(graph);

        std::vector<Row> rows;

        const auto bfs_omp = benchmark([&]() { return bfs_openmp(graph, options.bfs_source); },
                                       options.warmup_runs,
                                       options.timed_runs);
        rows.push_back(Row{"BFS", "OpenMP", bfs_omp.stats,
                           approximate_medg_per_s(graph.adjacency.size(), bfs_omp.stats.avg_ms),
                           bfs_omp.result == bfs_reference});

        const auto bfs_gpu = benchmark([&]() { return bfs_cuda(device_graph, options.bfs_source); },
                                       options.warmup_runs,
                                       options.timed_runs);
        rows.push_back(Row{"BFS", "CUDA", bfs_gpu.stats,
                           approximate_medg_per_s(graph.adjacency.size(), bfs_gpu.stats.avg_ms),
                           bfs_gpu.result == bfs_reference});

        const auto sv_omp = benchmark([&]() { return shiloach_vishkin_openmp(graph); },
                                      options.warmup_runs,
                                      options.timed_runs);
        rows.push_back(Row{"Shiloach-Vishkin", "OpenMP", sv_omp.stats,
                           approximate_medg_per_s(graph.edge_u.size(), sv_omp.stats.avg_ms),
                           same_partition(sv_omp.result, cc_reference)});

        const auto sv_gpu = benchmark([&]() { return shiloach_vishkin_cuda(device_graph); },
                                      options.warmup_runs,
                                      options.timed_runs);
        rows.push_back(Row{"Shiloach-Vishkin", "CUDA", sv_gpu.stats,
                           approximate_medg_per_s(graph.edge_u.size(), sv_gpu.stats.avg_ms),
                           same_partition(sv_gpu.result, cc_reference)});

        const auto uf_omp = benchmark([&]() { return union_find_openmp(graph); },
                                      options.warmup_runs,
                                      options.timed_runs);
        rows.push_back(Row{"Union-Find", "OpenMP", uf_omp.stats,
                           approximate_medg_per_s(graph.edge_u.size(), uf_omp.stats.avg_ms),
                           same_partition(uf_omp.result, cc_reference)});

        const auto uf_gpu = benchmark([&]() { return union_find_cuda(device_graph); },
                                      options.warmup_runs,
                                      options.timed_runs);
        rows.push_back(Row{"Union-Find", "CUDA", uf_gpu.stats,
                           approximate_medg_per_s(graph.edge_u.size(), uf_gpu.stats.avg_ms),
                           same_partition(uf_gpu.result, cc_reference)});

        print_summary(graph, options, rows);
        int omp_components = count_connected_components(uf_omp.result);
        std::cout << "OpenMP ����� ���������: " << omp_components << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }
}
