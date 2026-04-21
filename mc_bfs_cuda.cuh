#pragma once

#include "mc_bfs_common.hpp"
#include "reliability_common.hpp"

#include <algorithm>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace mc_bfs {

#define MC_BFS_CUDA_CHECK(call)                                                      \
    do {                                                                             \
        cudaError_t error__ = (call);                                                \
        if (error__ != cudaSuccess) {                                                \
            throw std::runtime_error(std::string("CUDA error: ") +                   \
                                     cudaGetErrorString(error__) +                   \
                                     " (" + __FILE__ + ":" + std::to_string(__LINE__) + ")"); \
        }                                                                            \
    } while (false)

constexpr int kCudaBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kCudaBlockSize / kWarpSize;
constexpr int kTargetBlocksPerSm = 2;
constexpr int kMaxBatchTrials = 4096;

inline int ceil_div(int value, int divisor) {
    return (value + divisor - 1) / divisor;
}

inline int current_sm_count() {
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

inline int recommended_batch_samples(const reliability::Graph& graph, int total_samples) {
    if (total_samples <= 1 || graph.vertex_count <= 1) {
        return std::max(1, total_samples);
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return std::max(1, std::min(total_samples, kMaxBatchTrials));
    }

    const std::size_t per_trial_bytes =
        static_cast<std::size_t>(3 * graph.vertex_count + 3) * sizeof(int);
    if (per_trial_bytes == 0) {
        return 1;
    }

    const std::size_t budget_bytes = free_bytes / 2;
    std::size_t capacity = budget_bytes / per_trial_bytes;
    capacity = std::max<std::size_t>(1, capacity);
    capacity = std::min<std::size_t>(capacity, static_cast<std::size_t>(total_samples));
    capacity = std::min<std::size_t>(capacity, static_cast<std::size_t>(kMaxBatchTrials));
    return static_cast<int>(capacity);
}

struct LaunchConfig {
    int sm_count = 1;
    int target_blocks = 1;
    int blocks_per_trial = 1;
};

inline LaunchConfig make_launch_config(const reliability::Graph& graph) {
    const int sm_count = current_sm_count();
    const int target_blocks = std::max(1, sm_count * kTargetBlocksPerSm);
    const int graph_blocks = std::max(1, ceil_div(graph.vertex_count, kWarpsPerBlock));
    const int blocks_per_trial = std::min(4 * target_blocks, std::max(target_blocks, graph_blocks));
    return LaunchConfig{sm_count, target_blocks, blocks_per_trial};
}

__global__ void init_batch_state_kernel(int batch_samples,
                                        int vertex_count,
                                        int* visited,
                                        int* frontier,
                                        int* frontier_size,
                                        int* next_size,
                                        int* visited_count) {
    const int trial = blockIdx.x * blockDim.x + threadIdx.x;
    if (trial >= batch_samples) {
        return;
    }

    const int base = trial * vertex_count;
    visited[base] = 1;
    frontier[base] = 0;
    frontier_size[trial] = 1;
    next_size[trial] = 0;
    visited_count[trial] = 1;
}

__global__ void mc_bfs_expand_batched_kernel(const int* offsets,
                                             const int* adjacency,
                                             const int* adjacency_edge,
                                             const int* frontier,
                                             const int* frontier_size,
                                             int* next_frontier,
                                             int* next_size,
                                             int* visited,
                                             int* visited_count,
                                             int vertex_count,
                                             int batch_samples,
                                             double edge_probability,
                                             std::uint64_t seed,
                                             int trial_offset,
                                             int sparse_frontier_threshold) {
    const int trial = blockIdx.y;
    if (trial >= batch_samples) {
        return;
    }

    const int frontier_count = frontier_size[trial];
    if (frontier_count <= 0) {
        return;
    }

    const std::uint64_t local_seed = seed;
    const int local_trial_id = trial_offset + trial;
    const double local_probability = edge_probability;
    const int base = trial * vertex_count;

    if (frontier_count <= sparse_frontier_threshold) {
        const int blocks_per_vertex = (gridDim.x + frontier_count - 1) / frontier_count;
        const int frontier_idx = blockIdx.x % frontier_count;
        const int replica = blockIdx.x / frontier_count;
        const int u = frontier[base + frontier_idx];
        const int begin = offsets[u];
        const int end = offsets[u + 1];
        const int stride = blocks_per_vertex * blockDim.x;

        for (int edge = begin + replica * blockDim.x + threadIdx.x; edge < end; edge += stride) {
            const int edge_id = adjacency_edge[edge];
            if (edge_id < 0 || !edge_survives(local_seed, local_trial_id, edge_id, local_probability)) {
                continue;
            }
            const int v = adjacency[edge];
            if (atomicCAS(visited + base + v, 0, 1) == 0) {
                const int position = atomicAdd(next_size + trial, 1);
                next_frontier[base + position] = v;
                atomicAdd(visited_count + trial, 1);
            }
        }
        return;
    }

    const int trial_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = trial_thread / kWarpSize;
    const int total_warps = (gridDim.x * blockDim.x) / kWarpSize;
    if (total_warps <= 0) {
        return;
    }

    for (int frontier_idx = warp; frontier_idx < frontier_count; frontier_idx += total_warps) {
        const int u = frontier[base + frontier_idx];
        const int begin = offsets[u];
        const int end = offsets[u + 1];
        for (int edge = begin + lane; edge < end; edge += kWarpSize) {
            const int edge_id = adjacency_edge[edge];
            if (edge_id < 0 || !edge_survives(local_seed, local_trial_id, edge_id, local_probability)) {
                continue;
            }
            const int v = adjacency[edge];
            if (atomicCAS(visited + base + v, 0, 1) == 0) {
                const int position = atomicAdd(next_size + trial, 1);
                next_frontier[base + position] = v;
                atomicAdd(visited_count + trial, 1);
            }
        }
    }
}

__global__ void finalize_batch_level_kernel(int batch_samples,
                                            int* frontier_size,
                                            int* next_size,
                                            int* active_trials) {
    const int trial = blockIdx.x * blockDim.x + threadIdx.x;
    if (trial >= batch_samples) {
        return;
    }

    const int next = next_size[trial];
    frontier_size[trial] = next;
    next_size[trial] = 0;
    if (next > 0) {
        atomicAdd(active_trials, 1);
    }
}

__global__ void count_connected_trials_kernel(const int* visited_count,
                                              int batch_samples,
                                              int vertex_count,
                                              int* connected_count) {
    const int trial = blockIdx.x * blockDim.x + threadIdx.x;
    if (trial >= batch_samples) {
        return;
    }

    if (visited_count[trial] == vertex_count) {
        atomicAdd(connected_count, 1);
    }
}

struct DeviceGraph {
    explicit DeviceGraph(const reliability::Graph& graph)
        : vertex_count(graph.vertex_count),
          d_offsets(nullptr),
          d_adjacency(nullptr),
          d_adjacency_edge(nullptr) {
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_offsets, graph.offsets.size() * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_adjacency, graph.adjacency.size() * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_adjacency_edge, graph.adjacency_edge.size() * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMemcpy(d_offsets,
                                     graph.offsets.data(),
                                     graph.offsets.size() * sizeof(int),
                                     cudaMemcpyHostToDevice));
        MC_BFS_CUDA_CHECK(cudaMemcpy(d_adjacency,
                                     graph.adjacency.data(),
                                     graph.adjacency.size() * sizeof(int),
                                     cudaMemcpyHostToDevice));
        MC_BFS_CUDA_CHECK(cudaMemcpy(d_adjacency_edge,
                                     graph.adjacency_edge.data(),
                                     graph.adjacency_edge.size() * sizeof(int),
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
        if (d_adjacency_edge != nullptr) {
            cudaFree(d_adjacency_edge);
        }
    }

    int vertex_count = 0;
    int* d_offsets;
    int* d_adjacency;
    int* d_adjacency_edge;
};

struct BatchWorkspace {
    BatchWorkspace(int vertex_count, int capacity_samples)
        : vertex_count(vertex_count),
          capacity_samples(capacity_samples),
          d_visited(nullptr),
          d_frontier(nullptr),
          d_next_frontier(nullptr),
          d_frontier_size(nullptr),
          d_next_size(nullptr),
          d_visited_count(nullptr),
          d_active_trials(nullptr),
          d_connected_count(nullptr) {
        const std::size_t vertex_entries =
            static_cast<std::size_t>(vertex_count) * static_cast<std::size_t>(capacity_samples);
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_visited, vertex_entries * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_frontier, vertex_entries * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_next_frontier, vertex_entries * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_frontier_size, capacity_samples * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_next_size, capacity_samples * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_visited_count, capacity_samples * sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_active_trials, sizeof(int)));
        MC_BFS_CUDA_CHECK(cudaMalloc(&d_connected_count, sizeof(int)));
    }

    BatchWorkspace(const BatchWorkspace&) = delete;
    BatchWorkspace& operator=(const BatchWorkspace&) = delete;

    ~BatchWorkspace() {
        if (d_visited != nullptr) {
            cudaFree(d_visited);
        }
        if (d_frontier != nullptr) {
            cudaFree(d_frontier);
        }
        if (d_next_frontier != nullptr) {
            cudaFree(d_next_frontier);
        }
        if (d_frontier_size != nullptr) {
            cudaFree(d_frontier_size);
        }
        if (d_next_size != nullptr) {
            cudaFree(d_next_size);
        }
        if (d_visited_count != nullptr) {
            cudaFree(d_visited_count);
        }
        if (d_active_trials != nullptr) {
            cudaFree(d_active_trials);
        }
        if (d_connected_count != nullptr) {
            cudaFree(d_connected_count);
        }
    }

    int vertex_count = 0;
    int capacity_samples = 0;
    int* d_visited;
    int* d_frontier;
    int* d_next_frontier;
    int* d_frontier_size;
    int* d_next_size;
    int* d_visited_count;
    int* d_active_trials;
    int* d_connected_count;
};

inline int run_trial_batch_cuda(const DeviceGraph& device_graph,
                                BatchWorkspace& workspace,
                                const LaunchConfig& launch_config,
                                int batch_samples,
                                int trial_offset,
                                double edge_probability,
                                std::uint64_t seed) {
    if (batch_samples <= 0) {
        return 0;
    }

    const std::size_t vertex_entries =
        static_cast<std::size_t>(device_graph.vertex_count) * static_cast<std::size_t>(batch_samples);
    MC_BFS_CUDA_CHECK(cudaMemset(workspace.d_visited, 0, vertex_entries * sizeof(int)));

    const int state_blocks = ceil_div(batch_samples, kCudaBlockSize);
    init_batch_state_kernel<<<state_blocks, kCudaBlockSize>>>(
        batch_samples,
        device_graph.vertex_count,
        workspace.d_visited,
        workspace.d_frontier,
        workspace.d_frontier_size,
        workspace.d_next_size,
        workspace.d_visited_count);
    MC_BFS_CUDA_CHECK(cudaGetLastError());

    int active_trials = batch_samples;
    int level = 0;

    while (active_trials > 0) {
        MC_BFS_CUDA_CHECK(cudaMemset(workspace.d_active_trials, 0, sizeof(int)));
        mc_bfs_expand_batched_kernel<<<dim3(launch_config.blocks_per_trial, batch_samples), kCudaBlockSize>>>(
            device_graph.d_offsets,
            device_graph.d_adjacency,
            device_graph.d_adjacency_edge,
            workspace.d_frontier,
            workspace.d_frontier_size,
            workspace.d_next_frontier,
            workspace.d_next_size,
            workspace.d_visited,
            workspace.d_visited_count,
            device_graph.vertex_count,
            batch_samples,
            edge_probability,
            seed,
            trial_offset,
            launch_config.sm_count);
        MC_BFS_CUDA_CHECK(cudaGetLastError());

        finalize_batch_level_kernel<<<state_blocks, kCudaBlockSize>>>(
            batch_samples,
            workspace.d_frontier_size,
            workspace.d_next_size,
            workspace.d_active_trials);
        MC_BFS_CUDA_CHECK(cudaGetLastError());

        MC_BFS_CUDA_CHECK(cudaMemcpy(&active_trials,
                                     workspace.d_active_trials,
                                     sizeof(int),
                                     cudaMemcpyDeviceToHost));
        std::swap(workspace.d_frontier, workspace.d_next_frontier);
        ++level;
    }

    MC_BFS_CUDA_CHECK(cudaMemset(workspace.d_connected_count, 0, sizeof(int)));
    count_connected_trials_kernel<<<state_blocks, kCudaBlockSize>>>(
        workspace.d_visited_count,
        batch_samples,
        device_graph.vertex_count,
        workspace.d_connected_count);
    MC_BFS_CUDA_CHECK(cudaGetLastError());

    int connected_count = 0;
    MC_BFS_CUDA_CHECK(cudaMemcpy(&connected_count,
                                 workspace.d_connected_count,
                                 sizeof(int),
                                 cudaMemcpyDeviceToHost));
    MC_BFS_CUDA_CHECK(cudaDeviceSynchronize());
    return connected_count;
}

inline bool trial_cuda(const reliability::Graph& graph,
                       double edge_probability,
                       std::uint64_t seed,
                       int trial_id) {
    if (graph.vertex_count <= 1) {
        return true;
    }

    DeviceGraph device_graph(graph);
    BatchWorkspace workspace(graph.vertex_count, 1);
    const LaunchConfig launch_config = make_launch_config(graph);
    return run_trial_batch_cuda(
               device_graph,
               workspace,
               launch_config,
               1,
               trial_id,
               edge_probability,
               seed) == 1;
}

inline double estimate_cuda(const reliability::Graph& graph,
                            int samples,
                            double edge_probability,
                            std::uint64_t seed) {
    if (samples <= 0) {
        throw std::invalid_argument("samples must be positive");
    }
    if (graph.vertex_count <= 1) {
        return 1.0;
    }

    DeviceGraph device_graph(graph);
    const LaunchConfig launch_config = make_launch_config(graph);
    const int batch_capacity = recommended_batch_samples(graph, samples);
    BatchWorkspace workspace(graph.vertex_count, batch_capacity);

    int connected_count = 0;
    for (int trial_offset = 0; trial_offset < samples; trial_offset += batch_capacity) {
        const int batch_samples = std::min(batch_capacity, samples - trial_offset);
        connected_count += run_trial_batch_cuda(
            device_graph,
            workspace,
            launch_config,
            batch_samples,
            trial_offset,
            edge_probability,
            seed);
    }

    return static_cast<double>(connected_count) / static_cast<double>(samples);
}

#undef MC_BFS_CUDA_CHECK

}  // namespace mc_bfs
