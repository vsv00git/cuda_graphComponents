@echo off
setlocal

call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64
if errorlevel 1 exit /b %errorlevel%

set "DEFAULT_GRAPH=%~1"
set "CPU_DEFINE="
set "CUDA_DEFINE="
if not "%DEFAULT_GRAPH%"=="" (
    set "ESCAPED_GRAPH=%DEFAULT_GRAPH:\=\\%"
    set "CPU_DEFINE=/DRELIABILITY_DEFAULT_INPUT_FILE=\"%ESCAPED_GRAPH%\""
    set "CUDA_DEFINE=-DRELIABILITY_DEFAULT_INPUT_FILE=\"%ESCAPED_GRAPH%\""
)

cl /std:c++17 /O2 /EHsc %CPU_DEFINE% reliability_cpu.cpp /Fe:reliability_cpu.exe
if errorlevel 1 exit /b %errorlevel%

nvcc -std=c++17 -O3 -Wno-deprecated-gpu-targets %CUDA_DEFINE% -Xcompiler "/O2 /openmp /EHsc" reliability_parallel.cu -o reliability_parallel.exe
if errorlevel 1 exit /b %errorlevel%

echo Built reliability_cpu.exe and reliability_parallel.exe
