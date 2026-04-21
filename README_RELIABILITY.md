# Monte Carlo Graph Reliability Study

This adds a separate reliability study without modifying the original benchmark source.

## Executables

- `reliability_cpu.exe`: sequential CPU baseline
- `reliability_parallel.exe`: OpenMP and CUDA study with speedup reporting, including inline Monte Carlo BFS variants

## Reliability Model

- Each undirected edge survives independently with probability `p`
- Exact reliability is estimated by Monte Carlo sampling
- A sampled graph is considered operational when it remains connected
- Additional `MC BFS` variants sample edge survival inside frontier expansion, using probability `p` on each explored frontier edge
- The CUDA `MC BFS` path batches many trials on-device, so one graph upload can drive many Monte Carlo samples before control returns to the CPU
- The exact CUDA Union-Find and Shiloach-Vishkin paths also batch the precomputed sampled edge lists on-device, avoiding one CUDA upload/launch sequence per sample
- Real CSR text graphs can be appended with `--input-file <path>`

## Bounds

- Lower bounds:
  - Edmonds-Karp, using edge-disjoint path packs from source `0` to every other vertex
  - Push-relabel, using the same path-pack lower-bound construction
  - All-terminal lower bounds are combined with a monotone-event product bound
- Upper bound:
  - Stoer-Wagner global minimum cut
  - `R <= 1 - (1 - p)^lambda`, where `lambda` is the minimum cut size

## Graph Families

- Random connected graphs
- 2D lattice graphs
- Scalable R-MAT style graphs

## Build

```bat
build_reliability.bat
```

Optional compile-time default input graph:

```bat
build_reliability.bat "C:\path\to\roadNet-TX.txt"
```

This embeds the file path as `RELIABILITY_DEFAULT_INPUT_FILE`, so binaries use it
when `--input-file` is not provided.

## Quick Test

```bat
reliability_cpu.exe --quick --samples 8 --repeats 1 --p 0.9
reliability_parallel.exe --quick --samples 8 --repeats 1 --p 0.9
reliability_parallel.exe --quick --samples 8 --repeats 1 --p 0.9 --input-file "C:\Users\nonamee\Downloads\GEANT.txt"
```

## Full Study

```bat
reliability_cpu.exe --samples 32 --repeats 3 --p 0.9
reliability_parallel.exe --samples 32 --repeats 3 --p 0.9
```

## Input File Format

The loader supports two text formats:

- CSR format:
  - Line 1: vertex count
  - Line 2: undirected edge count
  - Line 3: CSR offsets, comma-separated, length `vertex_count + 1`
  - Line 4: CSR adjacency array, comma-separated
  - Adjacency values may be 0-based or 1-based; the loader normalizes them automatically
- Edge-list format with optional comments/headers, e.g.:
  - `# Nodes: 1379917 Edges: 3843320`
  - `# FromNodeId ToNodeId`
  - followed by lines `u v`
  - Node ids may be 0-based or 1-based; unordered duplicate pairs are deduplicated
