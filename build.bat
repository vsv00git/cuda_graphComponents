@echo off
setlocal

call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64
if errorlevel 1 exit /b %errorlevel%

nvcc -std=c++17 -O3 -Xcompiler "/O2 /openmp /EHsc" graph_benchmark.cu -o graph_benchmark.exe
if errorlevel 1 exit /b %errorlevel%

echo Built graph_benchmark.exe
