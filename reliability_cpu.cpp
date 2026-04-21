#include "mc_bfs_openmp.hpp"
#include "reliability_common.hpp"

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifndef RELIABILITY_DEFAULT_INPUT_FILE
#define RELIABILITY_DEFAULT_INPUT_FILE ""
#endif

namespace {

using reliability::FlowResult;
using reliability::Graph;
using reliability::Scenario;
using reliability::Stats;
using reliability::StudyOptions;
using reliability::TimedResult;

std::string help_text() {
    return
        "Usage: reliability_cpu.exe [options]\n"
        "  --samples <int>    Monte Carlo samples per graph (default: 32)\n"
        "  --repeats <int>    Timing repeats per graph (default: 3)\n"
        "  --p <double>       Edge survival probability (default: 0.90)\n"
        "  --seed <uint64>    RNG seed (default: 12345)\n"
        "  --input-file <p>   Append a real graph from text (CSR or edge-list)\n"
        "  --quick            Run a compact 3-graph suite\n"
        "  --help             Print this message\n";
}

StudyOptions parse_options(int argc, char** argv) {
    StudyOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string& name) -> const char* {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + name);
            }
            return argv[++i];
        };

        if (arg == "--samples") {
            options.samples = std::stoi(require_value(arg));
        } else if (arg == "--repeats") {
            options.repeats = std::stoi(require_value(arg));
        } else if (arg == "--p") {
            options.edge_probability = std::stod(require_value(arg));
        } else if (arg == "--seed") {
            options.seed = static_cast<std::uint64_t>(std::stoull(require_value(arg)));
        } else if (arg == "--input-file") {
            options.input_file = require_value(arg);
        } else if (arg == "--quick") {
            options.quick = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << help_text();
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }

    if (options.samples <= 0) {
        throw std::invalid_argument("--samples must be positive");
    }
    if (options.repeats <= 0) {
        throw std::invalid_argument("--repeats must be positive");
    }
    if (!(options.edge_probability > 0.0 && options.edge_probability <= 1.0)) {
        throw std::invalid_argument("--p must be in (0, 1]");
    }
    if (options.input_file.empty()) {
        options.input_file = RELIABILITY_DEFAULT_INPUT_FILE;
    }
    return options;
}

void print_header(const StudyOptions& options, const std::vector<Scenario>& scenarios) {
    std::cout << "Sequential CPU reliability baseline\n";
    std::cout << "  scenarios : " << scenarios.size() << "\n";
    std::cout << "  samples   : " << options.samples << "\n";
    std::cout << "  repeats   : " << options.repeats << "\n";
    std::cout << "  p         : " << std::fixed << std::setprecision(3) << options.edge_probability << "\n\n";
}

void print_scenario_summary(const Scenario& scenario) {
    std::cout << scenario.family << " / " << scenario.label
              << "  (n=" << scenario.graph.vertex_count
              << ", m=" << scenario.graph.edge_u.size() << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const StudyOptions options = parse_options(argc, argv);
        const std::vector<Scenario> scenarios = reliability::build_scenarios(options);

        print_header(options, scenarios);

        for (std::size_t index = 0; index < scenarios.size(); ++index) {
            const Scenario& scenario = scenarios[index];
            print_scenario_summary(scenario);

            const std::vector<Graph> samples = reliability::precompute_samples(
                scenario.graph,
                options.samples,
                options.edge_probability,
                options.seed + static_cast<std::uint64_t>(index * 1009 + 17));

            const TimedResult<double> exact = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::monte_carlo_reliability(samples, [](const Graph& sample) {
                    return reliability::is_connected_serial_bfs(sample);
                });
            });

            const TimedResult<double> inline_mc_bfs = reliability::benchmark_value(options.repeats, [&]() {
                return mc_bfs::estimate_serial(
                    scenario.graph,
                    options.samples,
                    options.edge_probability,
                    options.seed + static_cast<std::uint64_t>(index * 1009 + 17));
            });

            const TimedResult<double> edmonds_karp_lb = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::all_terminal_lower_bound_sequential(
                    scenario.graph,
                    options.edge_probability,
                    [](const Graph& graph, int source, int sink) {
                        return reliability::solve_edmonds_karp_sequential(graph, source, sink);
                    });
            });

            const TimedResult<double> push_relabel_lb = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::all_terminal_lower_bound_sequential(
                    scenario.graph,
                    options.edge_probability,
                    [](const Graph& graph, int source, int sink) {
                        return reliability::solve_push_relabel_sequential(graph, source, sink);
                    });
            });

            const TimedResult<int> min_cut = reliability::benchmark_value(options.repeats, [&]() {
                return reliability::stoer_wagner_min_cut(scenario.graph);
            });

            const double upper_bound = reliability::upper_bound_from_min_cut(min_cut.value, options.edge_probability);

            std::cout << "  exact(serial bfs)    : " << std::fixed << std::setprecision(6) << exact.value
                      << "  [" << reliability::format_stats(exact.stats) << "]\n";
            std::cout << "  exact(serial mc-bfs) : " << inline_mc_bfs.value
                      << "  [" << reliability::format_stats(inline_mc_bfs.stats) << "]\n";
            std::cout << "  lower(edmonds-karp)  : " << edmonds_karp_lb.value
                      << "  [" << reliability::format_stats(edmonds_karp_lb.stats) << "]\n";
            std::cout << "  lower(push-relabel)  : " << push_relabel_lb.value
                      << "  [" << reliability::format_stats(push_relabel_lb.stats) << "]\n";
            std::cout << "  upper(stoer-wagner)  : " << upper_bound
                      << "  [min-cut=" << min_cut.value << ", "
                      << reliability::format_stats(min_cut.stats) << "]\n\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
