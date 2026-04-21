#include <iostream>
#include <fstream>
#include <string>

void generate_lattice(int width, int height, const std::string& filename) {
    std::ofstream outfile(filename);
    if (!outfile.is_open()) {
        std::cerr << "[ОШИБКА] Не удалось создать файл: " << filename << "\n";
        return;
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int u = y * width + x;

            // Ребро вправо
            if (x + 1 < width) {
                outfile << u << " " << (y * width + (x + 1)) << "\n";
            }
            // Ребро вниз
            if (y + 1 < height) {
                outfile << u << " " << ((y + 1) * width + x) << "\n";
            }
        }
    }
    outfile.close();
}

int main(int argc, char* argv[]) {
    if (argc != 4) {
        std::cerr << "Использование: " << argv[0] << " <width> <height> <output_file.txt>\n";
        std::cerr << "Пример: " << argv[0] << " 100 100 graph_10k.txt\n";
        return 1;
    }

    try {
        int w = std::stoi(argv[1]);
        int h = std::stoi(argv[2]);
        std::string filename = argv[3];

        if (w <= 0 || h <= 0) {
            std::cerr << "[ОШИБКА] Размеры должны быть положительными числами.\n";
            return 1;
        }

        generate_lattice(w, h, filename);
        std::cout << "[ОК] Сгенерирована решетка " << w << "x" << h 
                  << " (" << w * h << " вершин) -> " << filename << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[ОШИБКА] Неверный формат чисел.\n";
        return 1;
    }

    return 0;
}