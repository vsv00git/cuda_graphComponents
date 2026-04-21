#pragma once

#include <cstdint>

namespace mc_bfs {

#ifdef __CUDACC__
#define MC_BFS_HD __host__ __device__
#define MC_BFS_INLINE __forceinline__
#else
#define MC_BFS_HD
#define MC_BFS_INLINE inline
#endif

MC_BFS_HD MC_BFS_INLINE std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

MC_BFS_HD MC_BFS_INLINE double sample_unit(std::uint64_t seed,
                                           int trial_id,
                                           int edge_id) {
    std::uint64_t mixed = seed;
    mixed ^= 0xD6E8FEB86659FD93ULL * static_cast<std::uint64_t>(trial_id + 1);
    mixed ^= 0xE7037ED1A0B428DBULL * static_cast<std::uint64_t>(edge_id + 1);
    const std::uint64_t value = splitmix64(mixed);
    return static_cast<double>(value >> 11) * (1.0 / 9007199254740992.0);
}

MC_BFS_HD MC_BFS_INLINE bool edge_survives(std::uint64_t seed,
                                           int trial_id,
                                           int edge_id,
                                           double edge_probability) {
    return sample_unit(seed, trial_id, edge_id) <= edge_probability;
}

#undef MC_BFS_HD
#undef MC_BFS_INLINE

}  // namespace mc_bfs
