#pragma once

#include "mc_bfs_common.hpp"
#include "reliability_common.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mc_bfs {

inline int openmp_max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

inline int openmp_thread_num() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline bool trial_serial(const reliability::Graph& graph,
                         double edge_probability,
                         std::uint64_t seed,
                         int trial_id) {
    if (graph.vertex_count <= 1) {
        return true;
    }

    std::vector<char> visited(static_cast<std::size_t>(graph.vertex_count), 0);
    std::vector<int> frontier(1, 0);
    visited[0] = 1;

    while (!frontier.empty()) {
        std::vector<int> next;
        for (int u : frontier) {
            for (int edge = graph.offsets[u]; edge < graph.offsets[u + 1]; ++edge) {
                const int v = graph.adjacency[edge];
                const int edge_id = graph.adjacency_edge[edge];
                if (visited[static_cast<std::size_t>(v)]) {
                    continue;
                }
                if (edge_id < 0 || !edge_survives(seed, trial_id, edge_id, edge_probability)) {
                    continue;
                }
                visited[static_cast<std::size_t>(v)] = 1;
                next.push_back(v);
            }
        }
        frontier.swap(next);
    }

    for (char seen : visited) {
        if (!seen) {
            return false;
        }
    }
    return true;
}

inline bool trial_openmp(const reliability::Graph& graph,
                         double edge_probability,
                         std::uint64_t seed,
                         int trial_id) {
    if (graph.vertex_count <= 1) {
        return true;
    }

    std::vector<std::atomic<int>> visited(static_cast<std::size_t>(graph.vertex_count));
    for (int v = 0; v < graph.vertex_count; ++v) {
        visited[static_cast<std::size_t>(v)].store(0, std::memory_order_relaxed);
    }
    visited[0].store(1, std::memory_order_relaxed);

    std::vector<int> frontier(1, 0);

    while (!frontier.empty()) {
        // TODO(perf): Reuse level buffers instead of re-creating local_next for
        // each frontier expansion step.
        const int thread_count = std::max(1, openmp_max_threads());
        std::vector<std::vector<int>> local_next(static_cast<std::size_t>(thread_count));

#pragma omp parallel
        {
            const int tid = openmp_thread_num();
            std::vector<int>& out = local_next[static_cast<std::size_t>(tid)];
            out.clear();

#pragma omp for schedule(dynamic, 128)
            for (int i = 0; i < static_cast<int>(frontier.size()); ++i) {
                const int u = frontier[static_cast<std::size_t>(i)];
                for (int edge = graph.offsets[u]; edge < graph.offsets[u + 1]; ++edge) {
                    const int v = graph.adjacency[edge];
                    const int edge_id = graph.adjacency_edge[edge];
                    if (edge_id < 0 || !edge_survives(seed, trial_id, edge_id, edge_probability)) {
                        continue;
                    }
                    // Why this works: atomic claim on visited[v] guarantees a
                    // unique discoverer even with parallel frontier processing.
                    int expected = 0;
                    if (visited[static_cast<std::size_t>(v)].compare_exchange_strong(
                            expected, 1, std::memory_order_acq_rel)) {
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

    for (int v = 0; v < graph.vertex_count; ++v) {
        if (visited[static_cast<std::size_t>(v)].load(std::memory_order_relaxed) == 0) {
            return false;
        }
    }
    return true;
}

inline double estimate_serial(const reliability::Graph& graph,
                              int samples,
                              double edge_probability,
                              std::uint64_t seed) {
    int connected_count = 0;
    for (int trial = 0; trial < samples; ++trial) {
        if (trial_serial(graph, edge_probability, seed, trial)) {
            ++connected_count;
        }
    }
    return static_cast<double>(connected_count) / static_cast<double>(samples);
}

inline double estimate_openmp(const reliability::Graph& graph,
                              int samples,
                              double edge_probability,
                              std::uint64_t seed) {
    int connected_count = 0;
#pragma omp parallel for reduction(+ : connected_count) schedule(static)
    for (int trial = 0; trial < samples; ++trial) {
        if (trial_openmp(graph, edge_probability, seed, trial)) {
            ++connected_count;
        }
    }
    return static_cast<double>(connected_count) / static_cast<double>(samples);
}

}  // namespace mc_bfs
