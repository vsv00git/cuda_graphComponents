# Parallel Graph Benchmark

This project benchmarks OpenMP and CUDA implementations of:

- BFS
- Shiloach-Vishkin style connected components
- Union-Find connected components

The program generates a synthetic undirected graph with a configurable number of disconnected groups, validates every parallel result against a serial reference, and reports average/min/max runtime plus an approximate throughput.

## Build

From a Visual Studio Developer Command Prompt, or by using the provided script:

```bat
build.bat
```

Manual build:

```bat
nvcc -std=c++17 -O3 -Xcompiler "/O2 /openmp /EHsc" graph_benchmark.cu -o graph_benchmark.exe
```

## Run

```bat
graph_benchmark.exe --vertices 200000 --degree 12 --groups 16 --warmup 1 --runs 5 --source 0
```

## Options

- `--vertices <int>`: number of vertices
- `--degree <int>`: target average degree
- `--groups <int>`: number of disconnected graph groups
- `--source <int>`: BFS source vertex
- `--warmup <int>`: warmup runs per benchmark
- `--runs <int>`: timed runs per benchmark
- `--seed <uint64>`: RNG seed

## Notes

- The graph is stored as CSR for BFS and as an edge list for the connected-component algorithms.
- The Shiloach-Vishkin implementation uses the common hooking plus pointer-jumping structure used in parallel CC benchmarks.
- Approximate throughput is based on input edges only, so elapsed time is the most meaningful metric for multi-iteration methods.
