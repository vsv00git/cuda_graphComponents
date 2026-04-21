#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <string>
#include <set>
#include <stdexcept>

// Генерация графа по модели Барабаши-Альберта
void generate_barabasi_albert(int n, int m, const std::string& filename) {
    std::ofstream outfile(filename);
    if (!outfile.is_open()) {
        std::cerr << "[ОШИБКА] Не удалось создать файл: " << filename << "\n";
        return;
    }

    if (m < 1 || n <= m) {
        std::cerr << "[ОШИБКА] Неверные параметры: m должно быть >= 1 и меньше n.\n";
        return;
    }

    // Массив для "рулетки": каждая вершина встречается в нем столько раз, какова её степень
    std::vector<int> degrees_roulette;
    
    // Инициализация: создаем полносвязную группу (клику) из m0 = m вершин.
    // Если m = 1, стартуем с 2 связанных вершин.
    int m0 = (m == 1) ? 2 : m;
    
    for (int i = 0; i < m0; ++i) {
        for (int j = i + 1; j < m0; ++j) {
            outfile << i << " " << j << "\n";
            degrees_roulette.push_back(i);
            degrees_roulette.push_back(j);
        }
    }

    // Настраиваем генератор случайных чисел
    std::random_device rd;
    std::mt19937 gen(rd());

    // Рост сети: добавляем вершины от m0 до n - 1
    for (int i = m0; i < n; ++i) {
        std::set<int> targets; // Используем set, чтобы избежать кратных ребер
        
        // Выбираем m уникальных вершин-целей
        while (targets.size() < m) {
            std::uniform_int_distribution<> dist(0, degrees_roulette.size() - 1);
            int target = degrees_roulette[dist(gen)];
            targets.insert(target);
        }
        
        // Добавляем ребра и обновляем рулетку степеней
        for (int target : targets) {
            outfile << i << " " << target << "\n";
            degrees_roulette.push_back(i);
            degrees_roulette.push_back(target);
        }
    }

    outfile.close();
}

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::cerr << "Использование: " << argv[0] << " <nodes> <m> <output_file.txt>\n";
        std::cerr << "Где <m> - число связей, добавляемых с каждой новой вершиной.\n";
        std::cerr << "Пример: " << argv[0] << " 10000 3 scale_free_10k.txt\n";
        return 1;
    }

    try {
        int n = std::stoi(argv[1]);
        int m = std::stoi(argv[2]);
        std::string filename = argv[3];

        generate_barabasi_albert(n, m, filename);
        
        // Количество ребер в графе будет примерно равно m * n
        std::cout << "[ОК] Сгенерирован scale-free граф: " << n << " вершин, параметр m=" << m 
                  << " -> " << filename << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[ОШИБКА] Неверный формат чисел.\n";
        return 1;
    }

    return 0;
}