#pragma once

// MSRPBK1: the block-route problem bundle of snn_qp_v09c.
//
// Little-endian, no padding:
//   char[8]  magic "MSRPBK1\0"
//   u32      version (1), n, n_blocks, iterations
//   f64      k0
//   f64      A[n*n] (row-major), b[n], x0[n], lo[n], hi[n], total[n_blocks]
//   u32      block_word[n_blocks]   bits 0..3 length, bit 8 has sum
// and nothing after. The bundle is read into the same msrp_v05::Problem the
// row route uses (m = 0, no rows, no scalar box, projection cap 1), plus a
// BlockTable. Range and feasibility checks belong to the kernel CONFIGURE
// (ERR_BAD_BLOCKS); this reader only checks the framing and the shape.

#include "../../kv260_v05/src/msrp_bundle.hpp"
#include "v09_abi.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace snn_v09c_blocks {

constexpr std::array<char, 8> BLOCK_MAGIC{
    'M', 'S', 'R', 'P', 'B', 'K', '1', '\0'};
constexpr std::uint32_t BLOCK_BUNDLE_VERSION = 1;

struct BlockTable {
    int n_blocks = 0;
    std::vector<std::uint32_t> words;
    std::vector<double> lo;
    std::vector<double> hi;
    std::vector<double> total;
};

inline bool is_block_bundle(const std::string& path) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) return false;
    char magic[8] = {};
    const bool ok = std::fread(magic, 1, 8, file) == 8 &&
                    std::memcmp(magic, BLOCK_MAGIC.data(), 8) == 0;
    std::fclose(file);
    return ok;
}

inline void load_block_bundle(const std::string& path, int max_n,
                              msrp_v05::Problem& problem, BlockTable& table) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    char magic[8];
    msrp_v05::read_exact(file, magic, 8, "block bundle magic");
    if (std::memcmp(magic, BLOCK_MAGIC.data(), 8) != 0) {
        std::fprintf(stderr, "not an MSRPBK1 bundle: %s\n", path.c_str());
        std::exit(2);
    }
    std::uint32_t header[4];
    msrp_v05::read_exact(file, header, 4, "block bundle header");
    if (header[0] != BLOCK_BUNDLE_VERSION) {
        std::fprintf(stderr, "unsupported block bundle version %u\n",
                     header[0]);
        std::exit(2);
    }
    const int n = static_cast<int>(header[1]);
    const int nb = static_cast<int>(header[2]);
    const int iterations = static_cast<int>(header[3]);
    if (n < 1 || n > max_n || nb < 1 || nb > snn_v08::BLOCK_MAX_COUNT ||
        iterations <= 0) {
        std::fprintf(stderr, "block bundle dimensions are out of range\n");
        std::exit(2);
    }
    double k0 = 0.0;
    msrp_v05::read_exact(file, &k0, 1, "k0");

    problem = msrp_v05::Problem{};
    problem.n = n;
    problem.m = 0;
    problem.iterations = iterations;
    problem.projection_cap = 1;
    problem.has_lower = false;
    problem.has_upper = false;
    problem.k0 = k0;
    problem.constraint_tol = 0.0;
    const std::size_t nn = static_cast<std::size_t>(n);
    problem.A = msrp_v05::read_vector<double>(file, nn * nn, "A");
    problem.b = msrp_v05::read_vector<double>(file, nn, "b");
    problem.x0 = msrp_v05::read_vector<double>(file, nn, "x0");

    table = BlockTable{};
    table.n_blocks = nb;
    table.lo = msrp_v05::read_vector<double>(file, nn, "lo");
    table.hi = msrp_v05::read_vector<double>(file, nn, "hi");
    table.total = msrp_v05::read_vector<double>(
        file, static_cast<std::size_t>(nb), "total");
    table.words.resize(static_cast<std::size_t>(nb));
    msrp_v05::read_exact(file, table.words.data(), table.words.size(),
                         "block words");
    if (std::fgetc(file) != EOF) {
        std::fprintf(stderr, "block bundle contains trailing bytes\n");
        std::exit(2);
    }
    std::fclose(file);
}

}  // namespace snn_v09c_blocks
