#include <iostream>
#include <fstream>
#include <vector>
#include <numeric>
#include <set>
#include <string>
#include <algorithm>

// Простая реализация Union-Find для работы с файлом
struct UnionFind {
    std::vector<int> parent;
    UnionFind(int n) {
        parent.resize(n);
        std::iota(parent.begin(), parent.end(), 0);
    }
    int find(int i) {
        if (parent[i] == i) return i;
        return parent[i] = find(parent[i]);
    }
    void unite(int i, int j) {
        int root_i = find(i);
        int root_j = find(j);
        if (root_i != root_j) parent[root_i] = root_j;
    }
};

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Использование: " << argv[0] << " <filename.txt> [num_vertices]\n";
        return 1;
    }

    std::string filename = argv[1];
    
    // 1. Первый проход: определяем количество вершин и текущую связность
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        std::cerr << "Ошибка: не удалось открыть файл " << filename << std::endl;
        return 1;
    }

    int u, v;
    int max_vertex = -1;
    std::vector<std::pair<int, int>> existing_edges;

    while (infile >> u >> v) {
        existing_edges.push_back({u, v});
        if (u > max_vertex) max_vertex = u;
        if (v > max_vertex) max_vertex = v;
    }
    infile.close();

    int n = (argc > 2) ? std::stoi(argv[2]) : (max_vertex + 1);
    if (n <= 0) return 0;

    // 2. Вычисляем компоненты
    UnionFind uf(n);
    for (const auto& edge : existing_edges) {
        if (edge.first < n && edge.second < n) {
            uf.unite(edge.first, edge.second);
        }
    }
// 3. Считаем размеры компонент и находим корни
    std::vector<int> component_sizes(n, 0);
    std::vector<int> roots;
    
    // Считаем, сколько вершин принадлежит каждому корню
    for (int i = 0; i < n; ++i) {
        int root = uf.find(i);
        component_sizes[root]++;
    }

    // Собираем уникальные корни
    for (int i = 0; i < n; ++i) {
        if (uf.parent[i] == i) {
            roots.push_back(i);
        }
    }

    if (roots.size() <= 1) {
        std::cout << "Граф уже связен. Модификация не требуется.\n";
        return 0;
    }

    // 3.1. Ищем корень самой большой компоненты ("материк")
    int largest_root = roots[0];
    int max_size = component_sizes[largest_root];
    
    for (int r : roots) {
        if (component_sizes[r] > max_size) {
            max_size = component_sizes[r];
            largest_root = r;
        }
    }

    // 4. Дописываем недостающие ребра в конец файла
    std::ofstream outfile(filename, std::ios::app);
    if (!outfile.is_open()) {
        std::cerr << "Ошибка доступа к файлу для записи.\n";
        return 1;
    }

    std::cout << "Найдено " << roots.size() << " компонент.\n";
    std::cout << "Самая большая компонента (корень " << largest_root 
              << ") содержит " << max_size << " вершин.\n";
    std::cout << "Привязываем остальные " << roots.size() - 1 << " компонент к ней...\n";

    for (int r : roots) {
        if (r != largest_root) {
            // Соединяем корень мелкого острова с корнем материка
            outfile << largest_root << " " << r << "\n";
        }
    }

    outfile.close();
    std::cout << "Файл " << filename << " успешно обновлен.\n";
    return 0;
}