@echo off
setlocal enabledelayedexpansion

echo ========================================
echo   Компиляция генератора решеток...
echo ========================================
:: g++ -O3 lattice_gen.cpp -o lattice_gen.exe
cl /EHsc /O2 lattice_gen.cpp
if %ERRORLEVEL% neq 0 (
    echo [ОШИБКА] Компиляция не удалась. Убедитесь, что g++ в PATH.
    pause
    exit /b %ERRORLEVEL%
)

:: Создаем папку для датасета, если ее нет
set OUT_DIR=test_lattices
if not exist %OUT_DIR% mkdir %OUT_DIR%

echo.
echo ========================================
echo   Генерация квадратных решеток
echo ========================================

:: Задаем список размеров для генерации (ширина = высота)
for %%S in (200 500 1000) do (
    lattice_gen.exe %%S %%S %OUT_DIR%\lattice_%%Sx%%S.txt
)

echo.
echo ========================================
echo   Генерация прямоугольных (вытянутых)
echo ========================================

lattice_gen.exe 2 5000 %OUT_DIR%\lattice_5x5000.txt
lattice_gen.exe 10 1000 %OUT_DIR%\lattice_10x1000.txt
lattice_gen.exe 20 500 %OUT_DIR%\lattice_20x500.txt
lattice_gen.exe 40 250 %OUT_DIR%\lattice_40x250.txt

:: Компиляция генератора scale-free
cl /EHsc /O2 scale_free_gen.cpp

echo ========================================
echo   Генерация scale-free графов (m=3)
echo ========================================

:: Генерируем графы на 1k, 10k и 100k вершин, где каждая новая вершина бросает 3 связи
scale_free_gen.exe 1000 3 %OUT_DIR%\sf_1k_m3.txt
scale_free_gen.exe 10000 3 %OUT_DIR%\sf_10k_m3.txt
scale_free_gen.exe 100000 3 %OUT_DIR%\sf_100k_m3.txt

echo ========================================
echo   Генерация "плотных" scale-free графов (m=10)
echo ========================================

scale_free_gen.exe 10000 10 %OUT_DIR%\sf_10k_m10.txt

echo.
echo ========================================
echo [ГОТОВО] Все графы сохранены в папку: %OUT_DIR%
echo ========================================

echo.
echo ========================================
echo   Компиляция генератора случайных графов...
echo ========================================
cl /EHsc /O2 erdos_renyi_gen.cpp

echo.
echo ========================================
echo   Генерация случайных (Erdos-Renyi) графов
echo ========================================

:: N = 1000
:: Разреженный граф (в среднем 2 связи на узел)
erdos_renyi_gen.exe 1000 2000 %OUT_DIR%\er_1k_2k_sparse.txt
:: Плотный граф (в среднем 10 связей на узел)
erdos_renyi_gen.exe 1000 10000 %OUT_DIR%\er_1k_10k_dense.txt

:: N = 10000
erdos_renyi_gen.exe 10000 30000 %OUT_DIR%\er_10k_30k_sparse.txt
erdos_renyi_gen.exe 10000 150000 %OUT_DIR%\er_10k_150k_dense.txt

:: N = 100000 (Большой граф для стресс-теста GPU)
erdos_renyi_gen.exe 100000 500000 %OUT_DIR%\er_100k_500k.txt
pause