@echo off
setlocal enabledelayedexpansion

:: --- НАСТРОЙКИ ---
set EXE=.\reliability_parallel.exe
set INPUT_DIR=test_lattices
set LOG_FILE=benchmark_results.log

:: Параметры запуска
set SAMPLES=128
set REPEATS=1
set PROB=0.95
set THREADS=12

:: Очистка старого лога
if exist %LOG_FILE% del %LOG_FILE%

echo =====================================================
echo   Запуск бенчмарка для всех файлов в %INPUT_DIR%
echo   Параметры: p=%PROB%, samples=%SAMPLES%, threads=%THREADS%
echo =====================================================
echo Запуск: %date% %time% >> %LOG_FILE%

:: Проверка наличия папки
if not exist %INPUT_DIR% (
    echo [ОШИБКА] Папка %INPUT_DIR% не найдена.
    pause
    exit /b
)

:: Цикл по всем txt файлам в папке
for %%F in (%INPUT_DIR%\*.txt) do (
    echo.
    echo [ОБРАБОТКА] Файл: %%~nxF
    echo -----------------------------------------------------
    
    :: Запуск бенчмарка
    :: %%F содержит полный путь к файлу
    %EXE% --input-file "%%F" --samples %SAMPLES% --repeats %REPEATS% --p %PROB% --omp-threads %THREADS%
    
    :: Дублируем имя файла в лог для удобства парсинга
    echo Файл: %%~nxF >> %LOG_FILE%
    %EXE% --input-file "%%F" --samples %SAMPLES% --repeats %REPEATS% --p %PROB% --omp-threads %THREADS% >> %LOG_FILE%
)

echo.
echo =====================================================
echo   Тестирование завершено. 
echo   Результаты сохранены в %LOG_FILE%
echo =====================================================
pause