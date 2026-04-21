#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <set>
#include <numeric>
#include <algorithm>
#include <string>

// Хеш-функция для хранения пар вершин в std::unordered_set или std::set
struct Edge {
    int u, v;
    bool operator<(const Edge& other) const {
        if (u != other.u) return u < other.u;
        return v < other.v;
    }
};

void generate_connected_random_graph(int n, int m, const std::string& filename) {
    if (m < n - 1) {
        std::cerr << "[ОШИБКА] Для связности графа требуется минимум N-1 ребер (m >= " << n - 1 << ").\n";
        return;
    }

    std::ofstream outfile(filename);
    if (!outfile.is_open()) {
        std::cerr << "[ОШИБКА] Не удалось открыть файл.\n";
        return;
    }

    std::random_device rd;
    std::mt19937 gen(rd());
    std::set<Edge> edges;

    // ШАГ 1: Генерация случайного остовного дерева (гарантия связности)
    std::vector<int> nodes(n);
    std::iota(nodes.begin(), nodes.end(), 0);
    std::shuffle(nodes.begin(), nodes.end(), gen);

    for (int i = 1; i < n; ++i) {
        // Подключаем новую вершину к одной из уже добавленных
        std::uniform_int_distribution<> dist(0, i - 1);
        int target = nodes[dist(gen)];
        
        int u = std::min(nodes[i], target);
        int v = std::max(nodes[i], target);
        
        edges.insert({u, v});
        outfile << u << " " << v << "\n";
    }

    // ШАГ 2: Добавление оставшихся случайных ребер (Эрдеш-Реньи)
    int remaining_edges = m - (n - 1);
    std::uniform_int_distribution<> dist_node(0, n - 1);

    while (remaining_edges > 0) {
        int u = dist_node(gen);
        int v = dist_node(gen);

        if (u == v) continue; // Избегаем петель (self-loops)

        int min_u = std::min(u, v);
        int max_v = std::max(u, v);
        Edge new_edge = {min_u, max_v};

        // Если такого ребра еще нет - добавляем
        if (edges.find(new_edge) == edges.end()) {
            edges.insert(new_edge);
            outfile << min_u << " " << max_v << "\n";
            remaining_edges--;
        }
    }

    outfile.close();
    std::cout << "[ОК] Сгенерирован связный случайный граф: " << n 
              << " вершин, " << m << " ребер -> " << filename << "\n";
}

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::cerr << "Использование: " << argv[0] << " <nodes> <edges> <output_file.txt>\n";
        std::cerr << "Пример: " << argv[0] << " 1000 5000 random_1k.txt\n";
        return 1;
    }

    try {
        int n = std::stoi(argv[1]);
        int m = std::stoi(argv[2]);
        std::string filename = argv[3];

        generate_connected_random_graph(n, m, filename);
    } catch (const std::exception& e) {
        std::cerr << "[ОШИБКА] Неверный формат чисел.\n";
        return 1;
    }

    return 0;
}