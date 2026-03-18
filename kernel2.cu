#include <iostream>
#include <vector>
#include <queue>
#include <stack>
#include <unordered_map>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <string>
#include <omp.h>
#include <random>
#include <cuda.h>
#include <cuda_runtime.h>
#include "device_launch_parameters.h"
using namespace std;

// CSR-структура графа: offsets[i] -- индекс начала списка смежности i в edges
typedef vector<int> VI;
struct CSRGraph {
    vector<int> offsets; // size n+1
    vector<int> edges;   // size 2*m
    int n, m;
};

// Генерация случайного неориентированного связного графа
CSRGraph generate_random_graph(int n, int m) {
    vector<vector<int>> adj(n);
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<> d(0, n - 1);

    /*Делаем граф связным
    for (int i = 1; i < n; ++i) {
        int j = d(gen) % i;
        adj[i].push_back(j);
        adj[j].push_back(i);
    }
    */

    // Добавляем дополнительные ребра
    while (m > n - 1) {
        int u = d(gen), v = d(gen);
        if (u != v && find(adj[u].begin(), adj[u].end(), v) == adj[u].end()) {
            adj[u].push_back(v);
            adj[v].push_back(u);
            --m;
        }
    }
    // Преобразуем в CSR
    CSRGraph g;
    g.n = n;
    g.m = 0;
    g.offsets.push_back(0);
    for (auto& v : adj) {
        g.edges.insert(g.edges.end(), v.begin(), v.end());
        g.offsets.push_back(g.edges.size());
        g.m += v.size();
    }
    return g;
}

void shiloach_vishkin_omp(const CSRGraph& g, vector<int>& labels) {
    int n = g.n;
    labels.resize(n);
#pragma omp parallel for
    for (int i = 0; i < n; ++i) labels[i] = i;

    bool changed = true;
    while (changed) {
        changed = false;
#pragma omp parallel for
        for (int u = 0; u < n; ++u) { // пробегаем по всем вершинам
            for (int k = g.offsets[u]; k < g.offsets[u + 1]; ++k) {
                int v = g.edges[k];
                if (labels[v] < labels[u]) {
                    int old = labels[u];
                    labels[u] = labels[v];
                    if (old != labels[u]) changed = true;
                }
            }
        }
    }
}

__global__ void sv_kernel(int n, int* d_offsets, int* d_edges, int* d_labels, int* d_changed) {

    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    int label_u = d_labels[u];
    for (int k = d_offsets[u]; k < d_offsets[u + 1]; ++k) {
        int v = d_edges[k];
        int label_v = d_labels[v];
        if (label_v < label_u) {
            if (atomicMin(&d_labels[u], label_v) > label_v)
                *d_changed = 1;
        }
    }
}
void shiloach_vishkin_cuda(const CSRGraph& g, vector<int>& labels) {
    int n = g.n, m = g.edges.size();
    labels.resize(n);
    int* d_offsets, * d_edges, * d_labels, * d_changed;
    cudaMalloc(&d_offsets, sizeof(int) * (n + 1));
    cudaMalloc(&d_edges, sizeof(int) * m);
    cudaMalloc(&d_labels, sizeof(int) * n);
    cudaMalloc(&d_changed, sizeof(int));
    cudaMemcpy(d_offsets, g.offsets.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_edges, g.edges.data(), sizeof(int) * m, cudaMemcpyHostToDevice);

    vector<int> host_labels(n);
    for (int i = 0; i < n; ++i) host_labels[i] = i;
    cudaMemcpy(d_labels, host_labels.data(), sizeof(int) * n, cudaMemcpyHostToDevice);

    int changed, block = 256, grid = (n + block - 1) / block;
    do {
        changed = 0;
        cudaMemcpy(d_changed, &changed, sizeof(int), cudaMemcpyHostToDevice);
        sv_kernel << <grid, block >> > (n, d_offsets, d_edges, d_labels, d_changed);
        cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost);
    } while (changed);

    cudaMemcpy(labels.data(), d_labels, sizeof(int) * n, cudaMemcpyDeviceToHost);
    cudaFree(d_offsets); cudaFree(d_edges); cudaFree(d_labels); cudaFree(d_changed);
}

vector<int> bfs_omp(const CSRGraph& g, int start) {
    vector<int> dist(g.n, -1);
    dist[start] = 0;
    queue<int> q;
    q.push(start);
#pragma omp parallel
    {
        queue<int> local_q;
#pragma omp single //исполняется одним потоком однажды 
        local_q.push(start);
        while (!local_q.empty()) {
            int u;
#pragma omp critical //исполняется каждым потоком, их время исполнения не пересекается
            {
                u = local_q.front();
                local_q.pop();
            }
#pragma omp for nowait
            for (int k = g.offsets[u]; k < g.offsets[u + 1]; ++k) {
                int v = g.edges[k];
                if (dist[v] == -1) {
                    dist[v] = dist[u] + 1;
#pragma omp critical
                    local_q.push(v);
                }
            }
        }
    }
    return dist;
}

__global__ void bfs_kernel(int n, int* d_offsets, int* d_edges, int* d_frontier, int* d_next, int* d_dist, int curr_level, int* d_done) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n || d_frontier[u] == 0) return;
    for (int k = d_offsets[u]; k < d_offsets[u + 1]; ++k) {
        int v = d_edges[k];
        if (atomicCAS(&d_dist[v], -1, curr_level + 1) == -1)
            d_next[v] = 1, * d_done = 0;
    }
}
vector<int> bfs_cuda(const CSRGraph& g, int start) {
    int n = g.n, m = g.edges.size();
    vector<int> dist(n, -1), frontier(n, 0), next(n, 0);
    dist[start] = 0; frontier[start] = 1;

    int* d_offsets, * d_edges, * d_dist, * d_frontier, * d_next, * d_done;
    cudaMalloc(&d_offsets, sizeof(int) * (n + 1));
    cudaMalloc(&d_edges, sizeof(int) * m);
    cudaMalloc(&d_dist, sizeof(int) * n);
    cudaMalloc(&d_frontier, sizeof(int) * n);
    cudaMalloc(&d_next, sizeof(int) * n);
    cudaMalloc(&d_done, sizeof(int));
    cudaMemcpy(d_offsets, g.offsets.data(), sizeof(int) * (n + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_edges, g.edges.data(), sizeof(int) * m, cudaMemcpyHostToDevice);

    cudaMemcpy(d_dist, dist.data(), sizeof(int) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_frontier, frontier.data(), sizeof(int) * n, cudaMemcpyHostToDevice);

    int block = 256, grid = (n + block - 1) / block, level = 0, done = 0;
    do {
        done = 1;
        cudaMemcpy(d_done, &done, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemset(d_next, 0, sizeof(int) * n);
        bfs_kernel << <grid, block >> > (n, d_offsets, d_edges, d_frontier, d_next, d_dist, level, d_done);
        cudaMemcpy(&done, d_done, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(d_frontier, d_next, sizeof(int) * n, cudaMemcpyDeviceToDevice);
        level++;
    } while (!done);

    cudaMemcpy(dist.data(), d_dist, sizeof(int) * n, cudaMemcpyDeviceToHost);
    cudaFree(d_offsets); cudaFree(d_edges); cudaFree(d_dist); cudaFree(d_frontier); cudaFree(d_next); cudaFree(d_done);
    return dist;
}

void dfs_omp(const CSRGraph& g, int u, vector<bool>& visited) {
#pragma omp critical
    visited[u] = true;
#pragma omp parallel for
    for (int k = g.offsets[u]; k < g.offsets[u + 1]; ++k) {
        int v = g.edges[k];
        if (!visited[v])
            dfs_omp(g, v, visited);
    }
}


void export_to_dot(const CSRGraph& g, const string& filename) {
    ofstream ofs(filename);
    ofs << "graph G {\n";
    for (int u = 0; u < g.n; ++u) {
        for (int k = g.offsets[u]; k < g.offsets[u + 1]; ++k) {
            int v = g.edges[k];
            if (u < v) {
                ofs << "  " << u << " -- " << v << ";\n";
            }
        }
    }
    ofs << "}\n";
    ofs.close();
}

vector<VI> components_from_labels(const VI& labels) {
    unordered_map<int, VI> comps;
    for (int i = 0; i < (int)labels.size(); ++i) {
        comps[labels[i]].push_back(i);
    }
    vector<VI> result;
    result.reserve(comps.size());
    for (auto& kv : comps) result.push_back(kv.second);
    return result;
}

vector<VI> components_bfs(const CSRGraph& g) {
    int n = g.n;
    vector<bool> visited(n, false);
    vector<VI> comps;

    for (int start = 0; start < n; ++start) {
        if (visited[start]) continue;
        VI comp;
        queue<int> q;
        visited[start] = true;
        q.push(start);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            comp.push_back(u);
            for (int k = g.offsets[u]; k < g.offsets[u + 1]; ++k) {
                int v = g.edges[k];
                if (!visited[v]) {
                    visited[v] = true;
                    q.push(v);
                }
            }
        }
        comps.push_back(comp);
    }
    return comps;
}

void dfs_visit(const CSRGraph& g, int u, vector<bool>& vis, VI& comp) {
    vis[u] = true;
    comp.push_back(u);
    for (int k = g.offsets[u]; k < g.offsets[u + 1]; ++k) {
        int v = g.edges[k];
        if (!vis[v]) dfs_visit(g, v, vis, comp);
    }
}
vector<VI> components_dfs(const CSRGraph& g) {
    int n = g.n;
    vector<bool> visited(n, false);
    vector<VI> comps;
    for (int i = 0; i < n; ++i) {
        if (!visited[i]) {
            VI comp;
            dfs_visit(g, i, visited, comp);
            comps.push_back(comp);
        }
    }
    return comps;
}

int main() {
    using Clock = chrono::high_resolution_clock;
    const int n = 1 << 13;  
    const int m = n * 4;
    CSRGraph g = generate_random_graph(n, m);

    
    string dotfile = "graph.dot";
    export_to_dot(g, dotfile);

    VI labels_cpu, labels_gpu;
    auto t1 = Clock::now();
    shiloach_vishkin_omp(g, labels_cpu);
    auto t2 = Clock::now();
    double time_cpu_sv = chrono::duration<double>(t2 - t1).count();

    t1 = Clock::now();
    shiloach_vishkin_cuda(g, labels_gpu);
    t2 = Clock::now();
    double time_gpu_sv = chrono::duration<double>(t2 - t1).count();

    auto comps_sv = components_from_labels(labels_cpu);

    auto t3 = Clock::now();
    auto comps_bfs_res = bfs_omp(g, 0);
    auto t4 = Clock::now();
    double time_cpu_bfs = chrono::duration<double>(t4 - t3).count();

    auto t7 = Clock::now();
    auto comps_bfsg_res = bfs_cuda(g, 0);
    auto t8 = Clock::now();
    double time_gpu_bfs = chrono::duration<double>(t8 - t7).count();

    auto t5 = Clock::now();
    auto comps_dfs_res = components_dfs(g);
    auto t6 = Clock::now();
    double time_cpu_dfs = chrono::duration<double>(t6 - t5).count();




    cout << left << setw(30) << "Algorithm"
        << setw(15) << "CPU, sec"
        << setw(15) << "GPU, sec"
        << setw(15) << "#Components"
        << "\n";
    cout << string(75, '-') << "\n";

    cout << setw(30) << "Shiloach–Vishkin"
        << setw(15) << time_cpu_sv
        << setw(15) << time_gpu_sv
        << setw(15) << comps_sv.size()
        << "\n";

    cout << setw(30) << "BFS-based"
        << setw(15) << time_cpu_bfs
        << setw(15) << time_gpu_bfs
        << setw(15) << "-"
        << "\n";

    cout << setw(30) << "DFS-based"
        << setw(15) << time_cpu_dfs
        << setw(15) << "-"
        << setw(15) << comps_dfs_res.size()
        << "\n";

    return 0;
}
