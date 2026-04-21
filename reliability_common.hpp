#pragma once

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reliability {

struct Graph {
    int vertex_count = 0;
    std::vector<int> offsets;
    std::vector<int> adjacency;
    std::vector<int> adjacency_edge;
    std::vector<int> edge_u;
    std::vector<int> edge_v;
};

struct Scenario {
    std::string family;
    std::string label;
    Graph graph;
};

struct StudyOptions {
    int samples = 32;
    int repeats = 3;
    double edge_probability = 0.90;
    std::uint64_t seed = 12345;
    bool quick = false;
    std::string input_file;
};

struct Stats {
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

template <typename T>
struct TimedResult {
    Stats stats;
    T value;
};

struct FlowResult {
    int max_flow = 0;
    std::vector<int> path_lengths;
};

inline std::uint64_t edge_key(int a, int b) {
    const std::uint32_t lo = static_cast<std::uint32_t>(std::min(a, b));
    const std::uint32_t hi = static_cast<std::uint32_t>(std::max(a, b));
    return (static_cast<std::uint64_t>(lo) << 32) | hi;
}

inline std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

inline bool sampled_edge_survives(std::uint64_t seed,
                                  int trial_id,
                                  int edge_id,
                                  double edge_probability) {
    std::uint64_t mixed = seed;
    mixed ^= 0xD6E8FEB86659FD93ULL * static_cast<std::uint64_t>(trial_id + 1);
    mixed ^= 0xE7037ED1A0B428DBULL * static_cast<std::uint64_t>(edge_id + 1);
    const std::uint64_t value = splitmix64(mixed);
    const double unit = static_cast<double>(value >> 11) * (1.0 / 9007199254740992.0);
    return unit <= edge_probability;
}

inline Graph make_graph_from_edges(int vertices, const std::vector<std::pair<int, int>>& edges) {
    Graph graph;
    graph.vertex_count = vertices;
    graph.edge_u.reserve(edges.size());
    graph.edge_v.reserve(edges.size());

    std::vector<int> degree(vertices, 0);
    for (const auto& edge : edges) {
        const int u = edge.first;
        const int v = edge.second;
        graph.edge_u.push_back(std::min(u, v));
        graph.edge_v.push_back(std::max(u, v));
        ++degree[u];
        ++degree[v];
    }

    graph.offsets.resize(vertices + 1, 0);
    for (int v = 0; v < vertices; ++v) {
        graph.offsets[v + 1] = graph.offsets[v] + degree[v];
    }

    graph.adjacency.resize(graph.offsets.back());
    graph.adjacency_edge.resize(graph.offsets.back(), -1);
    std::vector<int> cursor = graph.offsets;
    for (std::size_t edge_index = 0; edge_index < edges.size(); ++edge_index) {
        const auto& edge = edges[edge_index];
        const int forward = cursor[edge.first]++;
        graph.adjacency[forward] = edge.second;
        graph.adjacency_edge[forward] = static_cast<int>(edge_index);

        const int reverse = cursor[edge.second]++;
        graph.adjacency[reverse] = edge.first;
        graph.adjacency_edge[reverse] = static_cast<int>(edge_index);
    }

    return graph;
}

inline Graph generate_random_graph(int vertices, int average_degree, std::uint64_t seed) {
    const std::size_t target_edges =
        std::max<std::size_t>(vertices > 1 ? vertices - 1 : 0,
                              static_cast<std::size_t>(vertices) * static_cast<std::size_t>(average_degree) / 2ULL);

    std::unordered_set<std::uint64_t> seen;
    seen.reserve(target_edges * 2ULL + 1ULL);
    std::vector<std::pair<int, int>> edges;
    edges.reserve(target_edges);

    auto add_edge = [&](int u, int v) {
        if (u == v) {
            return;
        }
        const std::uint64_t key = edge_key(u, v);
        if (seen.insert(key).second) {
            edges.emplace_back(std::min(u, v), std::max(u, v));
        }
    };

    for (int v = 0; v + 1 < vertices; ++v) {
        add_edge(v, v + 1);
    }

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> dist(0, vertices - 1);
    while (edges.size() < target_edges) {
        add_edge(dist(rng), dist(rng));
    }

    return make_graph_from_edges(vertices, edges);
}

inline Graph generate_lattice_graph(int rows, int cols) {
    const int vertices = rows * cols;
    std::vector<std::pair<int, int>> edges;
    edges.reserve(rows * std::max(0, cols - 1) + cols * std::max(0, rows - 1));

    auto id = [&](int r, int c) { return r * cols + c; };
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r + 1 < rows) {
                edges.emplace_back(id(r, c), id(r + 1, c));
            }
            if (c + 1 < cols) {
                edges.emplace_back(id(r, c), id(r, c + 1));
            }
        }
    }

    return make_graph_from_edges(vertices, edges);
}

inline Graph generate_rmat_graph(int scale, int edges_per_vertex, std::uint64_t seed) {
    const int vertices = 1 << scale;
    const std::size_t target_edges =
        std::max<std::size_t>(vertices > 1 ? vertices - 1 : 0,
                              static_cast<std::size_t>(vertices) * static_cast<std::size_t>(edges_per_vertex));

    constexpr double a = 0.57;
    constexpr double b = 0.19;
    constexpr double c = 0.19;
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(target_edges * 2ULL + 1ULL);
    std::vector<std::pair<int, int>> edges;
    edges.reserve(target_edges);

    auto add_edge = [&](int u, int v) {
        if (u == v) {
            return;
        }
        const std::uint64_t key = edge_key(u, v);
        if (seen.insert(key).second) {
            edges.emplace_back(std::min(u, v), std::max(u, v));
        }
    };

    for (int v = 0; v + 1 < vertices; ++v) {
        add_edge(v, v + 1);
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    while (edges.size() < target_edges) {
        int u = 0;
        int v = 0;
        int step = vertices / 2;
        while (step > 0) {
            const double r = unit_dist(rng);
            if (r < a) {
            } else if (r < a + b) {
                v += step;
            } else if (r < a + b + c) {
                u += step;
            } else {
                u += step;
                v += step;
            }
            step /= 2;
        }
        add_edge(u, v);
    }

    return make_graph_from_edges(vertices, edges);
}

inline std::string trim_copy(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    std::string out = text.substr(first, last - first + 1);
    if (out.size() >= 3 && static_cast<unsigned char>(out[0]) == 0xEF &&
        static_cast<unsigned char>(out[1]) == 0xBB && static_cast<unsigned char>(out[2]) == 0xBF) {
        out = out.substr(3);
        const std::size_t f2 = out.find_first_not_of(" \t\r\n");
        if (f2 == std::string::npos) {
            return "";
        }
        const std::size_t l2 = out.find_last_not_of(" \t\r\n");
        out = out.substr(f2, l2 - f2 + 1);
    }
    return out;
}

inline bool line_is_only_int(const std::string& line, int& value) {
    std::stringstream ss(line);
    long long v = 0;
    if (!(ss >> v)) {
        return false;
    }
    char extra = '\0';
    if (ss >> extra) {
        return false;
    }
    value = static_cast<int>(v);
    return true;
}

inline bool line_is_two_ints(const std::string& line, int& a, int& b) {
    std::stringstream ss(line);
    if (!(ss >> a >> b)) {
        return false;
    }
    char extra = '\0';
    if (ss >> extra) {
        return false;
    }
    return true;
}

inline std::vector<int> parse_csv_int_line(const std::string& line) {
    std::vector<int> values;
    std::stringstream stream(line);
    std::string token;
    while (std::getline(stream, token, ',')) {
        token = trim_copy(token);
        if (!token.empty()) {
            values.push_back(std::stoi(token));
        }
    }
    return values;
}

inline std::string basename_from_path(const std::string& path) {
    const std::size_t slash = path.find_last_of("\\/");
    if (slash == std::string::npos) {
        return path;
    }
    return path.substr(slash + 1);
}

inline std::optional<int> parse_int_after_label(const std::string& line, const std::string& label) {
    const std::size_t pos = line.find(label);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    std::size_t i = pos + label.size();
    while (i < line.size() && !std::isdigit(static_cast<unsigned char>(line[i]))) {
        ++i;
    }
    if (i >= line.size()) {
        return std::nullopt;
    }
    std::size_t j = i;
    while (j < line.size() && std::isdigit(static_cast<unsigned char>(line[j]))) {
        ++j;
    }
    return std::stoi(line.substr(i, j - i));
}

inline Graph read_csr_text_graph(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Failed to open graph file: " + path);
    }

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) {
        line = trim_copy(line);
        if (!line.empty()) {
            lines.push_back(line);
        }
    }

    if (lines.size() < 4) {
        throw std::runtime_error("Expected at least 4 non-empty lines in graph file: " + path);
    }

    int vertex_count = 0;
    int expected_undirected_edges = 0;
    if (!line_is_only_int(lines[0], vertex_count)) {
        throw std::runtime_error("Invalid vertex count line in graph file: " + path);
    }
    if (!line_is_only_int(lines[1], expected_undirected_edges)) {
        throw std::runtime_error("Invalid edge count line in graph file: " + path);
    }
    std::vector<int> offsets = parse_csv_int_line(lines[2]);
    std::vector<int> adjacency = parse_csv_int_line(lines[3]);

    if (vertex_count <= 0) {
        throw std::runtime_error("Vertex count must be positive in graph file: " + path);
    }
    if (static_cast<int>(offsets.size()) != vertex_count + 1) {
        throw std::runtime_error("CSR offsets size does not match vertex count in graph file: " + path);
    }
    if (offsets.front() != 0) {
        throw std::runtime_error("CSR offsets must start at 0 in graph file: " + path);
    }
    if (offsets.back() != static_cast<int>(adjacency.size())) {
        throw std::runtime_error("CSR offsets/adacency length mismatch in graph file: " + path);
    }

    if (!adjacency.empty()) {
        const auto [min_it, max_it] = std::minmax_element(adjacency.begin(), adjacency.end());
        const bool one_based = (*min_it >= 1 && *max_it <= vertex_count);
        const bool zero_based = (*min_it >= 0 && *max_it < vertex_count);
        if (!one_based && !zero_based) {
            throw std::runtime_error("Adjacency indices are out of range in graph file: " + path);
        }
        if (one_based) {
            for (int& value : adjacency) {
                --value;
            }
        }
    }

    Graph graph;
    graph.vertex_count = vertex_count;
    graph.offsets = std::move(offsets);
    graph.adjacency = std::move(adjacency);
    graph.adjacency_edge.resize(graph.adjacency.size(), -1);

    std::unordered_map<std::uint64_t, int> edge_ids;
    edge_ids.reserve(graph.adjacency.size());
    for (int u = 0; u < graph.vertex_count; ++u) {
        for (int edge = graph.offsets[u]; edge < graph.offsets[u + 1]; ++edge) {
            const int v = graph.adjacency[edge];
            if (u == v) {
                continue;
            }
            const std::uint64_t key = edge_key(u, v);
            const auto [it, inserted] =
                edge_ids.emplace(key, static_cast<int>(graph.edge_u.size()));
            if (inserted) {
                graph.edge_u.push_back(std::min(u, v));
                graph.edge_v.push_back(std::max(u, v));
            }
            graph.adjacency_edge[edge] = it->second;
        }
    }

    if (expected_undirected_edges > 0 &&
        static_cast<int>(graph.edge_u.size()) != expected_undirected_edges) {
        throw std::runtime_error("Undirected edge count does not match header in graph file: " + path);
    }

    return graph;
}

inline Graph read_edge_list_text_graph(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Failed to open graph file: " + path);
    }

    int declared_nodes = -1;
    int declared_edges = -1;
    std::vector<std::pair<int, int>> raw_edges;
    std::string line;
    while (std::getline(input, line)) {
        line = trim_copy(line);
        if (line.empty()) {
            continue;
        }
        if (!line.empty() && line[0] == '#') {
            const std::optional<int> nodes = parse_int_after_label(line, "Nodes:");
            const std::optional<int> edges = parse_int_after_label(line, "Edges:");
            if (nodes.has_value()) {
                declared_nodes = nodes.value();
            }
            if (edges.has_value()) {
                declared_edges = edges.value();
            }
            continue;
        }

        std::stringstream stream(line);
        int from = -1;
        int to = -1;
        if (!(stream >> from >> to)) {
            continue;
        }
        raw_edges.emplace_back(from, to);
    }

    if (raw_edges.empty()) {
        throw std::runtime_error("No edges found in edge-list graph file: " + path);
    }

    int min_id = std::numeric_limits<int>::max();
    int max_id = std::numeric_limits<int>::min();
    for (const auto& edge : raw_edges) {
        min_id = std::min(min_id, std::min(edge.first, edge.second));
        max_id = std::max(max_id, std::max(edge.first, edge.second));
    }

    std::vector<std::pair<int, int>> normalized;
    normalized.reserve(raw_edges.size());
    int vertex_count = 0;
    if (declared_nodes > 0 && min_id >= 1 && max_id <= declared_nodes) {
        vertex_count = declared_nodes;
        for (const auto& edge : raw_edges) {
            normalized.emplace_back(edge.first - 1, edge.second - 1);
        }
    } else if (declared_nodes > 0 && min_id >= 0 && max_id < declared_nodes) {
        vertex_count = declared_nodes;
        normalized = raw_edges;
    } else {
        vertex_count = max_id + 1;
        normalized = raw_edges;
    }

    std::unordered_set<std::uint64_t> seen;
    seen.reserve(normalized.size() * 2ULL + 1ULL);
    std::vector<std::pair<int, int>> unique_edges;
    unique_edges.reserve(normalized.size());
    for (const auto& edge : normalized) {
        const int u = edge.first;
        const int v = edge.second;
        if (u < 0 || v < 0 || u >= vertex_count || v >= vertex_count || u == v) {
            continue;
        }
        const std::uint64_t key = edge_key(u, v);
        if (seen.insert(key).second) {
            unique_edges.emplace_back(std::min(u, v), std::max(u, v));
        }
    }

    if (declared_edges > 0 && static_cast<int>(unique_edges.size()) != declared_edges) {
        // Keep loading with deduplicated edges; many real-world files include
        // duplicates or metadata mismatches.
    }

    return make_graph_from_edges(vertex_count, unique_edges);
}

inline Graph read_text_graph(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Failed to open graph file: " + path);
    }
    std::string line;
    while (std::getline(input, line)) {
        line = trim_copy(line);
        if (line.empty()) {
            continue;
        }
        if (!line.empty() && line[0] == '#') {
            continue;
        }
        int a = 0;
        int b = 0;
        if (line_is_two_ints(line, a, b)) {
            return read_edge_list_text_graph(path);
        }
        int n = 0;
        if (line_is_only_int(line, n)) {
            std::string l2;
            while (std::getline(input, l2)) {
                l2 = trim_copy(l2);
                if (l2.empty()) {
                    continue;
                }
                if (!l2.empty() && l2[0] == '#') {
                    continue;
                }
                break;
            }
            int m = 0;
            if (!line_is_only_int(l2, m)) {
                return read_edge_list_text_graph(path);
            }
            std::string l3;
            while (std::getline(input, l3)) {
                l3 = trim_copy(l3);
                if (l3.empty()) {
                    continue;
                }
                if (!l3.empty() && l3[0] == '#') {
                    continue;
                }
                break;
            }
            if (n > 0 && l3.find(',') != std::string::npos) {
                return read_csr_text_graph(path);
            }
        }
        return read_edge_list_text_graph(path);
    }
    throw std::runtime_error("Graph file is empty: " + path);
}

inline std::vector<Scenario> build_scenarios(const StudyOptions& options) {
    std::vector<Scenario> scenarios;

    if (options.quick) {
        scenarios = {
            {"random", "n=48,d=4", generate_random_graph(48, 4, options.seed + 1)},
            {"lattice", "6x8", generate_lattice_graph(6, 8)},
            {"scalable", "scale=5,epv=3", generate_rmat_graph(5, 3, options.seed + 7)},
        };
    } else {
        scenarios = {
            {"random", "n=64,d=4", generate_random_graph(64, 4, options.seed + 1)},
            {"random", "n=96,d=6", generate_random_graph(96, 6, options.seed + 2)},
            {"lattice", "8x8", generate_lattice_graph(8, 8)},
            {"lattice", "10x10", generate_lattice_graph(10, 10)},
            {"scalable", "scale=6,epv=4", generate_rmat_graph(6, 4, options.seed + 5)},
            {"scalable", "scale=7,epv=4", generate_rmat_graph(7, 4, options.seed + 6)},
        };
    }

    if (!options.input_file.empty()) {
        scenarios.push_back(Scenario{
            "real",
            basename_from_path(options.input_file),
            read_text_graph(options.input_file),
        });
    }

    return scenarios;
}

inline Graph sample_subgraph(const Graph& base_graph,
                             double edge_probability,
                             std::uint64_t seed,
                             int trial_id) {
    std::vector<std::pair<int, int>> edges;
    edges.reserve(base_graph.edge_u.size());
    for (std::size_t i = 0; i < base_graph.edge_u.size(); ++i) {
        if (sampled_edge_survives(seed, trial_id, static_cast<int>(i), edge_probability)) {
            edges.emplace_back(base_graph.edge_u[i], base_graph.edge_v[i]);
        }
    }
    return make_graph_from_edges(base_graph.vertex_count, edges);
}

inline std::vector<Graph> precompute_samples(const Graph& base_graph,
                                             int samples,
                                             double edge_probability,
                                             std::uint64_t seed) {
    std::vector<Graph> result;
    result.reserve(static_cast<std::size_t>(samples));
    for (int i = 0; i < samples; ++i) {
        result.push_back(sample_subgraph(base_graph, edge_probability, seed, i));
    }
    return result;
}

inline bool is_connected_serial_bfs(const Graph& graph) {
    if (graph.vertex_count == 0) {
        return true;
    }

    std::vector<int> queue;
    queue.reserve(graph.vertex_count);
    std::vector<char> visited(graph.vertex_count, 0);
    queue.push_back(0);
    visited[0] = 1;

    for (std::size_t head = 0; head < queue.size(); ++head) {
        const int u = queue[head];
        for (int edge = graph.offsets[u]; edge < graph.offsets[u + 1]; ++edge) {
            const int v = graph.adjacency[edge];
            if (!visited[v]) {
                visited[v] = 1;
                queue.push_back(v);
            }
        }
    }

    return static_cast<int>(queue.size()) == graph.vertex_count;
}

struct FlowEdge {
    int to = -1;
    int rev = -1;
    int capacity = 0;
    int flow = 0;
    bool counts_as_original = false;
};

struct FlowNetwork {
    int vertex_count = 0;
    int source = 0;
    int sink = 0;
    std::vector<std::vector<int>> adjacency;
    std::vector<FlowEdge> edges;
};

inline int residual_capacity(const FlowNetwork& network, int edge_index) {
    const FlowEdge& edge = network.edges[static_cast<std::size_t>(edge_index)];
    return edge.capacity - edge.flow;
}

inline void add_flow_edge(FlowNetwork& network, int from, int to, int capacity, bool counts_as_original) {
    const int forward_index = static_cast<int>(network.edges.size());
    const int reverse_index = forward_index + 1;
    network.edges.push_back(FlowEdge{to, reverse_index, capacity, 0, counts_as_original});
    network.edges.push_back(FlowEdge{from, forward_index, 0, 0, false});
    network.adjacency[from].push_back(forward_index);
    network.adjacency[to].push_back(reverse_index);
}

inline FlowNetwork build_edge_connectivity_network(const Graph& graph, int source, int sink) {
    const int base_vertices = graph.vertex_count;
    const int expanded_vertices = base_vertices + 2 * static_cast<int>(graph.edge_u.size());
    const int inf_capacity = std::max(1, static_cast<int>(graph.edge_u.size()) + graph.vertex_count + 1);

    FlowNetwork network;
    network.vertex_count = expanded_vertices;
    network.source = source;
    network.sink = sink;
    network.adjacency.resize(static_cast<std::size_t>(expanded_vertices));

    for (std::size_t i = 0; i < graph.edge_u.size(); ++i) {
        const int u = graph.edge_u[i];
        const int v = graph.edge_v[i];
        const int edge_in = base_vertices + static_cast<int>(2 * i);
        const int edge_out = edge_in + 1;

        add_flow_edge(network, u, edge_in, inf_capacity, false);
        add_flow_edge(network, v, edge_in, inf_capacity, false);
        add_flow_edge(network, edge_out, u, inf_capacity, false);
        add_flow_edge(network, edge_out, v, inf_capacity, false);
        add_flow_edge(network, edge_in, edge_out, 1, true);
    }

    return network;
}

inline int augment_from_parents(FlowNetwork& network, const std::vector<int>& parent_edge) {
    int bottleneck = std::numeric_limits<int>::max();
    for (int v = network.sink; v != network.source;) {
        const int edge_index = parent_edge[static_cast<std::size_t>(v)];
        if (edge_index < 0) {
            return 0;
        }
        bottleneck = std::min(bottleneck, residual_capacity(network, edge_index));
        const int reverse_index = network.edges[static_cast<std::size_t>(edge_index)].rev;
        v = network.edges[static_cast<std::size_t>(reverse_index)].to;
    }

    for (int v = network.sink; v != network.source;) {
        const int edge_index = parent_edge[static_cast<std::size_t>(v)];
        const int reverse_index = network.edges[static_cast<std::size_t>(edge_index)].rev;
        network.edges[static_cast<std::size_t>(edge_index)].flow += bottleneck;
        network.edges[static_cast<std::size_t>(reverse_index)].flow -= bottleneck;
        v = network.edges[static_cast<std::size_t>(reverse_index)].to;
    }

    return bottleneck;
}

inline std::vector<int> decompose_path_lengths(const FlowNetwork& solved_network) {
    FlowNetwork network = solved_network;
    std::vector<int> lengths;

    while (true) {
        std::vector<int> parent_edge(static_cast<std::size_t>(network.vertex_count), -1);
        std::queue<int> frontier;
        frontier.push(network.source);
        parent_edge[static_cast<std::size_t>(network.source)] = -2;

        while (!frontier.empty() && parent_edge[static_cast<std::size_t>(network.sink)] == -1) {
            const int u = frontier.front();
            frontier.pop();
            for (int edge_index : network.adjacency[static_cast<std::size_t>(u)]) {
                FlowEdge& edge = network.edges[static_cast<std::size_t>(edge_index)];
                if (edge.flow <= 0) {
                    continue;
                }
                if (parent_edge[static_cast<std::size_t>(edge.to)] != -1) {
                    continue;
                }
                parent_edge[static_cast<std::size_t>(edge.to)] = edge_index;
                frontier.push(edge.to);
            }
        }

        if (parent_edge[static_cast<std::size_t>(network.sink)] == -1) {
            break;
        }

        int path_length = 0;
        for (int v = network.sink; v != network.source;) {
            const int edge_index = parent_edge[static_cast<std::size_t>(v)];
            FlowEdge& edge = network.edges[static_cast<std::size_t>(edge_index)];
            --edge.flow;
            if (edge.counts_as_original) {
                ++path_length;
            }
            const int reverse_index = edge.rev;
            v = network.edges[static_cast<std::size_t>(reverse_index)].to;
        }
        lengths.push_back(path_length);
    }

    return lengths;
}

inline FlowResult solve_edmonds_karp_sequential(const Graph& graph, int source, int sink) {
    FlowNetwork network = build_edge_connectivity_network(graph, source, sink);
    std::vector<int> parent_edge(static_cast<std::size_t>(network.vertex_count), -1);
    int max_flow = 0;

    while (true) {
        std::fill(parent_edge.begin(), parent_edge.end(), -1);
        std::queue<int> frontier;
        frontier.push(network.source);
        parent_edge[static_cast<std::size_t>(network.source)] = -2;

        while (!frontier.empty() && parent_edge[static_cast<std::size_t>(network.sink)] == -1) {
            const int u = frontier.front();
            frontier.pop();
            for (int edge_index : network.adjacency[static_cast<std::size_t>(u)]) {
                if (residual_capacity(network, edge_index) <= 0) {
                    continue;
                }
                const int v = network.edges[static_cast<std::size_t>(edge_index)].to;
                if (parent_edge[static_cast<std::size_t>(v)] != -1) {
                    continue;
                }
                parent_edge[static_cast<std::size_t>(v)] = edge_index;
                frontier.push(v);
            }
        }

        if (parent_edge[static_cast<std::size_t>(network.sink)] == -1) {
            break;
        }

        max_flow += augment_from_parents(network, parent_edge);
    }

    return FlowResult{max_flow, decompose_path_lengths(network)};
}

inline FlowResult solve_push_relabel_sequential(const Graph& graph, int source, int sink) {
    FlowNetwork network = build_edge_connectivity_network(graph, source, sink);
    const int n = network.vertex_count;

    std::vector<int> height(static_cast<std::size_t>(n), 0);
    std::vector<int> excess(static_cast<std::size_t>(n), 0);
    std::vector<std::size_t> current_edge(static_cast<std::size_t>(n), 0);
    std::queue<int> active;
    std::vector<char> in_queue(static_cast<std::size_t>(n), 0);

    auto push = [&](int u, int edge_index) {
        FlowEdge& edge = network.edges[static_cast<std::size_t>(edge_index)];
        const int send = std::min(excess[static_cast<std::size_t>(u)], residual_capacity(network, edge_index));
        if (send <= 0 || height[static_cast<std::size_t>(u)] != height[static_cast<std::size_t>(edge.to)] + 1) {
            return false;
        }
        edge.flow += send;
        network.edges[static_cast<std::size_t>(edge.rev)].flow -= send;
        excess[static_cast<std::size_t>(u)] -= send;
        excess[static_cast<std::size_t>(edge.to)] += send;
        if (edge.to != network.source && edge.to != network.sink &&
            !in_queue[static_cast<std::size_t>(edge.to)] &&
            excess[static_cast<std::size_t>(edge.to)] > 0) {
            active.push(edge.to);
            in_queue[static_cast<std::size_t>(edge.to)] = 1;
        }
        return true;
    };

    auto relabel = [&](int u) {
        int next_height = std::numeric_limits<int>::max();
        for (int edge_index : network.adjacency[static_cast<std::size_t>(u)]) {
            if (residual_capacity(network, edge_index) > 0) {
                const int v = network.edges[static_cast<std::size_t>(edge_index)].to;
                next_height = std::min(next_height, height[static_cast<std::size_t>(v)]);
            }
        }
        if (next_height < std::numeric_limits<int>::max()) {
            height[static_cast<std::size_t>(u)] = next_height + 1;
        }
    };

    height[static_cast<std::size_t>(network.source)] = n;
    for (int edge_index : network.adjacency[static_cast<std::size_t>(network.source)]) {
        FlowEdge& edge = network.edges[static_cast<std::size_t>(edge_index)];
        const int send = residual_capacity(network, edge_index);
        if (send <= 0) {
            continue;
        }
        edge.flow += send;
        network.edges[static_cast<std::size_t>(edge.rev)].flow -= send;
        excess[static_cast<std::size_t>(edge.to)] += send;
        if (edge.to != network.source && edge.to != network.sink &&
            !in_queue[static_cast<std::size_t>(edge.to)] &&
            excess[static_cast<std::size_t>(edge.to)] > 0) {
            active.push(edge.to);
            in_queue[static_cast<std::size_t>(edge.to)] = 1;
        }
    }

    while (!active.empty()) {
        const int u = active.front();
        active.pop();
        in_queue[static_cast<std::size_t>(u)] = 0;

        while (excess[static_cast<std::size_t>(u)] > 0) {
            if (current_edge[static_cast<std::size_t>(u)] >= network.adjacency[static_cast<std::size_t>(u)].size()) {
                relabel(u);
                current_edge[static_cast<std::size_t>(u)] = 0;
                continue;
            }

            const int edge_index =
                network.adjacency[static_cast<std::size_t>(u)][current_edge[static_cast<std::size_t>(u)]];
            if (!push(u, edge_index)) {
                ++current_edge[static_cast<std::size_t>(u)];
            }
        }
    }

    int max_flow = 0;
    for (int edge_index : network.adjacency[static_cast<std::size_t>(network.source)]) {
        const FlowEdge& edge = network.edges[static_cast<std::size_t>(edge_index)];
        max_flow += std::max(0, edge.flow);
    }

    return FlowResult{max_flow, decompose_path_lengths(network)};
}

inline int stoer_wagner_min_cut(const Graph& graph) {
    const int n = graph.vertex_count;
    if (n <= 1) {
        return 0;
    }

    std::vector<std::vector<int>> weight(static_cast<std::size_t>(n), std::vector<int>(static_cast<std::size_t>(n), 0));
    for (std::size_t i = 0; i < graph.edge_u.size(); ++i) {
        const int u = graph.edge_u[i];
        const int v = graph.edge_v[i];
        ++weight[static_cast<std::size_t>(u)][static_cast<std::size_t>(v)];
        ++weight[static_cast<std::size_t>(v)][static_cast<std::size_t>(u)];
    }

    std::vector<int> vertices(n);
    std::iota(vertices.begin(), vertices.end(), 0);
    int best = std::numeric_limits<int>::max();

    while (vertices.size() > 1) {
        std::vector<int> connectivity(static_cast<std::size_t>(n), 0);
        std::vector<char> added(static_cast<std::size_t>(n), 0);
        int prev = -1;
        int selected = -1;

        for (std::size_t i = 0; i < vertices.size(); ++i) {
            selected = -1;
            for (int v : vertices) {
                if (!added[static_cast<std::size_t>(v)] &&
                    (selected == -1 || connectivity[static_cast<std::size_t>(v)] > connectivity[static_cast<std::size_t>(selected)])) {
                    selected = v;
                }
            }

            if (selected == -1) {
                break;
            }

            added[static_cast<std::size_t>(selected)] = 1;
            if (i + 1 == vertices.size()) {
                best = std::min(best, connectivity[static_cast<std::size_t>(selected)]);
                if (prev != -1) {
                    for (int v : vertices) {
                        if (v == selected || v == prev) {
                            continue;
                        }
                        weight[static_cast<std::size_t>(prev)][static_cast<std::size_t>(v)] +=
                            weight[static_cast<std::size_t>(selected)][static_cast<std::size_t>(v)];
                        weight[static_cast<std::size_t>(v)][static_cast<std::size_t>(prev)] =
                            weight[static_cast<std::size_t>(prev)][static_cast<std::size_t>(v)];
                    }
                    vertices.erase(std::find(vertices.begin(), vertices.end(), selected));
                }
                break;
            }

            prev = selected;
            for (int v : vertices) {
                if (!added[static_cast<std::size_t>(v)]) {
                    connectivity[static_cast<std::size_t>(v)] += weight[static_cast<std::size_t>(selected)][static_cast<std::size_t>(v)];
                }
            }
        }
    }

    return best == std::numeric_limits<int>::max() ? 0 : best;
}

inline double terminal_path_lower_bound(const std::vector<int>& path_lengths, double edge_probability) {
    if (path_lengths.empty()) {
        return 0.0;
    }

    double failure_probability = 1.0;
    for (int length : path_lengths) {
        failure_probability *= (1.0 - std::pow(edge_probability, static_cast<double>(length)));
    }
    return 1.0 - failure_probability;
}

template <typename Solver>
double all_terminal_lower_bound_sequential(const Graph& graph, double edge_probability, Solver&& solver) {
    if (graph.vertex_count <= 1) {
        return 1.0;
    }

    double bound_product = 1.0;
    for (int sink = 1; sink < graph.vertex_count; ++sink) {
        const FlowResult result = solver(graph, 0, sink);
        const double terminal_bound = terminal_path_lower_bound(result.path_lengths, edge_probability);
        bound_product *= terminal_bound;
    }

    return std::clamp(bound_product, 0.0, 1.0);
}

inline double upper_bound_from_min_cut(int min_cut, double edge_probability) {
    const double q = 1.0 - edge_probability;
    return 1.0 - std::pow(q, static_cast<double>(min_cut));
}

inline Stats compute_stats(const std::vector<double>& samples_ms) {
    return Stats{
        std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) / static_cast<double>(samples_ms.size()),
        *std::min_element(samples_ms.begin(), samples_ms.end()),
        *std::max_element(samples_ms.begin(), samples_ms.end()),
    };
}

template <typename Fn>
auto benchmark_value(int repeats, Fn&& fn) -> TimedResult<decltype(fn())> {
    using Value = decltype(fn());
    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(repeats));
    std::optional<Value> first_value;

    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::high_resolution_clock::now();
        Value value = fn();
        const auto stop = std::chrono::high_resolution_clock::now();
        samples_ms.push_back(
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(stop - start).count());
        if (!first_value.has_value()) {
            first_value.emplace(std::move(value));
        }
    }

    return TimedResult<Value>{compute_stats(samples_ms), std::move(first_value.value())};
}

template <typename ConnectivityFn>
double monte_carlo_reliability(const std::vector<Graph>& samples, ConnectivityFn&& fn) {
    int connected_count = 0;
    for (const Graph& sample : samples) {
        if (fn(sample)) {
            ++connected_count;
        }
    }
    return static_cast<double>(connected_count) / static_cast<double>(samples.size());
}

inline std::string format_stats(const Stats& stats) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3)
        << stats.avg_ms << " ms avg (" << stats.min_ms << ".." << stats.max_ms << ")";
    return out.str();
}

}  // namespace reliability
