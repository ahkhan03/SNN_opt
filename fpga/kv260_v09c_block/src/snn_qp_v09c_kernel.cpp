// SNN-QP v09c resident command-service kernel.
//
// Semantics, command ABI, mailbox, telemetry words, fixed-point formats, and
// the gradient / scan / event / digest operation order are the v0.8 kernel.
// The resident store is the WINNER row-interleave BRAM image: static 2D
// arrays, RG=4 by UF=8, no URAM and no packed 256-bit words. The cap is
// n,m <= 128 and the only route is FULL. CG and STREAM stay in the ABI and
// are rejected.
//
// Matvec issue width stays RG=4 by UF=8, so one column step still holds 32
// products. The accumulation contract is v0.8 mac_four, four products wide.
// A product of two dt values has 48 fraction bits. part += product rounds
// that product into acc_t (32 fraction bits, AP_RND_CONV) against the bits
// already in part. An eight-long chain rounds columns 4..7 against a partial
// that already holds columns 0..3, which is not the v0.6 / v0.8 result.
// mac_four starts each partial at zero and folds four products in ascending
// column order. The boundaries are absolute columns 0, 4, 8, and so on.
// Each eight-column step is two of those partials, part_lo over j+0..j+3 and
// part_hi over j+4..j+7, then acc += part_lo and acc += part_hi. Two acc_t
// adds match mac_four when a partial saturates. One add of (part_lo+part_hi)
// matches only while that sum does not saturate, so this kernel uses the two
// adds. A tree over the four products would not match either. Event bodies
// are single products and keep the v0.8 casts. The coefficient read is the
// 2D array, not a packed word.

#include "dt.h"
#include "v09_abi.hpp"
#include "v09c_decay.hpp"

#include <ap_int.h>
#include <ap_utils.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef MAXN
#define MAXN 128
#endif

#ifndef MAXM
#define MAXM 128
#endif

#ifndef UF
#define UF 8
#endif

#ifndef RG
#define RG 4
#endif

#ifndef POLL_CYCLES
#define POLL_CYCLES 256
#endif

// The fused scan width. The factor below is the literal 8: this HLS version
// does not expand a macro inside an ARRAY_PARTITION factor.
#ifndef SCAN_LANES
#define SCAN_LANES 8
#endif

// Block route caps: up to 128 blocks of length 1..8.
#define MAXB 128
#define PMAX 8

#if MAXN != 128 || MAXM != 128
#error "v09c is capped at n,m <= 128"
#endif

#if DATA_W != 32 || DATA_I != 8
#error "v09c ABI requires the v05 ap_fixed<32,8> state"
#endif

#if UF != 8 || RG != 4
#error "The v09c arithmetic shape is fixed at UF=8 and RG=4"
#endif

#if SCAN_LANES != 8
#error "The fused scan is built for SCAN_LANES=8"
#endif

#if UF != SCAN_LANES
#error "Event updates step by UF and the scan steps by SCAN_LANES"
#endif

#if (MAXN % SCAN_LANES) != 0 || (MAXM % SCAN_LANES) != 0
#error "Scan groups must stay inside x and residual"
#endif

#if (MAXN % RG) != 0 || (MAXM % RG) != 0
#error "Row groups must stay inside the resident matrices"
#endif

#if MAXB != 128 || PMAX != 8
#error "The block table is built for 128 blocks of length <= 8"
#endif

// Exact working type of the block projector: the accumulator's width and
// binary point (32 fraction bits) without rounding or saturation logic.
// Every value it holds is exact: a breakpoint y - bound (|.| < 256), a
// clipped sum over <= 8 coordinates (|.| < 1024), a total (|.| < 32768) and
// tau = t_a + floor(delta / k) on the 2^-32 grid.
using blk_t = ap_fixed<ACC_W, ACC_I>;

namespace {

constexpr unsigned long long DIGEST_OFFSET = 14695981039346656037ULL;
constexpr unsigned long long NO_CANDIDATE = ~0ULL;

// WINNER partitioning, literals not macros. A and C are read RG rows by UF
// columns per cycle. G and Ct are read one row by UF columns (event update).
// Ct is row-major by facet: Ct[j][i] = C[i][j].
static dt resident_A[MAXN][MAXN];

static dt resident_C[MAXM][MAXN];

static dt resident_Ct[MAXN][MAXM];

static dt resident_G[MAXM][MAXM];

static dt resident_cns[MAXM];
static dt resident_scale[MAXM];
static dt resident_state[MAXN];

// Block route tables (proj_mode = PROJ_BLOCKS). Blocks are contiguous from
// coordinate 0; block k covers [block_start[k], block_start[k]+block_len[k]).
// Coordinates past the last block are free. Bounds are per coordinate in
// the state format; totals are held at accumulator width so a block total
// above the +-128 state range is representable.
static dt resident_lo[MAXN];
static dt resident_hi[MAXN];
static ap_uint<8> block_start[MAXB];
static ap_uint<4> block_len[MAXB];
static ap_uint<1> block_has_sum[MAXB];
static blk_t block_total[MAXB];
static int configured_mode = snn_v08::PROJ_ROWS;
static int configured_nb = 0;
static int configured_covered = 0;  // sum of block lengths
// Block-route working buffers, separate from x: the gradient step writes y
// into block_y beside x, the projector reads block_y and writes block_out,
// and one sequential loop copies block_out back into x. The projector never
// addresses the banked x array, whose shared read/write muxes feed the
// Hessian and residual multipliers.
static dt block_y[MAXN];
static dt block_out[MAXN];

static int configured_n = 0;
static int configured_m = 0;
// AUTO until a configure succeeds, exactly as v0.6/v0.8: the route word of
// a pre-configure or rejected-command acknowledgement reports AUTO. An
// in-cap configure selects FULL (the only route this kernel implements).
static int configured_route = snn_v08::AUTO;
static int configured_iters = 0;
static int configured_projmax = 0;
static int configured_has_lower = 0;
static int configured_has_upper = 0;
static dt configured_k0 = 0;
static dt configured_k0_floor = 0;
static ap_uint<34> configured_k0_floor_triple = 0;
static int configured_decay_segment = 0;
static dt configured_ctol = 0;
#ifndef __SYNTHESIS__
constexpr int DEBUG_K0_LEVEL_CAP = 64;
static std::uint32_t debug_k0_levels[DEBUG_K0_LEVEL_CAP];
static int debug_k0_level_count = 0;
#endif
static dt configured_lower = 0;
static dt configured_upper = 0;
static ap_uint<1> is_configured = 0;
static ap_uint<1> is_stopped = 0;
static ap_uint<1> geometry_range_violation = 0;
static ap_uint<1> initial_range_violation = 0;
static ap_uint<1> state_has_committed = 0;
static ap_uint<1> a_range_violation = 0;
static ap_uint<1> c_range_violation = 0;
static ap_uint<1> g_range_violation = 0;
static ap_uint<1> cns_range_violation = 0;
static ap_uint<1> scale_range_violation = 0;

inline ap_uint<64> digest_word(ap_uint<64> hash, ap_uint<64> word) {
#pragma HLS INLINE
    const ap_uint<64> value = hash ^ (word + 1);
    // 1099511628211 = 2^40 + 2^8 + 2^7 + 2^5 + 2^4 + 2^1 + 1.
    return value + (value << 1) + (value << 4) + (value << 5) +
           (value << 7) + (value << 8) + (value << 40);
}

inline dt cast_dt(acc_t value, ap_uint<1>& range_violation) {
#pragma HLS INLINE
    const acc_t magnitude_limit = static_cast<acc_t>(1ULL << (DATA_I - 1));
    if (value < -magnitude_limit || value >= magnitude_limit)
        range_violation = 1;
    return static_cast<dt>(value);
}

inline std::uint32_t dt_to_raw(dt value) {
#pragma HLS INLINE
    const ap_uint<DATA_W> bits = value.range(DATA_W - 1, 0);
    return static_cast<std::uint32_t>(bits);
}

#ifndef __SYNTHESIS__
inline void debug_reset_k0(dt value) {
    debug_k0_level_count = 1;
    debug_k0_levels[0] = dt_to_raw(value);
}

inline void debug_record_k0(dt value) {
    const std::uint32_t raw = dt_to_raw(value);
    if (debug_k0_level_count > 0 &&
        debug_k0_levels[debug_k0_level_count - 1] != raw &&
        debug_k0_level_count < DEBUG_K0_LEVEL_CAP) {
        debug_k0_levels[debug_k0_level_count] = raw;
        ++debug_k0_level_count;
    }
}
#endif

inline void write_image(std::uint32_t* image, std::uint32_t index, dt value) {
#pragma HLS INLINE
    if (image != nullptr) image[index] = dt_to_raw(value);
}

inline bool dimensions_valid(int n, int m) {
#pragma HLS INLINE
    return n >= 1 && m >= 1 && n <= MAXN && m <= MAXM;
}

// AUTO and FORCE_FULL select FULL inside the cap. FORCE_CG and FORCE_STREAM
// are removed routes: the caller maps -1 to ERR_CAPACITY, which stays
// distinct from ERR_BAD_DIMENSIONS for an over-cap geometry.
inline int choose_route(int n, int m, int requested) {
#pragma HLS INLINE
    if (requested == snn_v08::FORCE_CG ||
        requested == snn_v08::FORCE_STREAM)
        return -1;
    if (requested != snn_v08::AUTO && requested != snn_v08::FORCE_FULL)
        return -1;
    if (!dimensions_valid(n, m)) return -1;
    return snn_v08::FORCE_FULL;
}

inline void clear_outputs(long long* x_raw_out,
                          unsigned long long* telemetry_out, int n) {
#pragma HLS INLINE
    if (x_raw_out != nullptr) {
        const int limit = n < MAXN ? n : MAXN;
        for (int i = 0; i < limit; ++i) x_raw_out[i] = 0;
    }
    if (telemetry_out != nullptr) {
        for (int i = 0; i < static_cast<int>(snn_v08::TELEMETRY_WORDS); ++i)
            telemetry_out[i] = 0;
    }
}

inline void write_mailbox(volatile std::uint32_t* mb_out,
                          std::uint32_t sequence, std::uint32_t error,
                          std::uint32_t status, std::uint32_t route,
                          std::uint32_t iterations) {
#pragma HLS INLINE
    if (mb_out == nullptr) return;
    // Commit words first and the sequence word last.  The host uses sequence
    // as the acquire point for the preceding result fields.
    mb_out[snn_v08::OUT_ERROR_CODE] = error;
    mb_out[snn_v08::OUT_STATUS] = status;
    mb_out[snn_v08::OUT_SELECTED_ROUTE] = route;
    mb_out[snn_v08::OUT_ITERATIONS] = iterations;
    mb_out[snn_v08::OUT_DONE_SEQUENCE] = sequence;
}

inline void write_litmus_pattern(
    long long* x_raw_out, unsigned long long* telemetry_out,
    volatile const std::uint32_t* mb_in, int n) {
#pragma HLS INLINE off
    if (x_raw_out != nullptr) {
        for (int i = 0; i < n && i < MAXN; ++i)
            x_raw_out[i] = static_cast<long long>(
                UINT64_C(0x13579bdf00000000) |
                static_cast<unsigned long long>(i));
    }
    if (telemetry_out != nullptr) {
        telemetry_out[0] = mb_in == nullptr
                               ? UINT64_C(0xa5a5000000000000)
                               : static_cast<unsigned long long>(
                                     mb_in[snn_v08::MAILBOX_LITMUS_INPUT]);
        for (std::size_t i = 1; i < snn_v08::TELEMETRY_WORDS; ++i)
            telemetry_out[i] = UINT64_C(0xa5a5000000000000) | i;
    }
}

inline void write_geometry_range_flag() {
#pragma HLS INLINE
    geometry_range_violation = a_range_violation | c_range_violation |
                               g_range_violation | cns_range_violation |
                               scale_range_violation;
}

constexpr int GEOMETRY_A = 0;
constexpr int GEOMETRY_C = 1;
constexpr int GEOMETRY_G = 2;

inline dt binary64_to_dt(double value, double input_limit,
                         ap_uint<1>& range_violation) {
#pragma HLS INLINE off
    if (value < -input_limit || value >= input_limit)
        range_violation = 1;
    return static_cast<dt>(value);
}

// Load A, C, or G from the binary64 configure image into the resident BRAM
// and the fixed-point DDR image. C also fills Ct[j][i] = C[i][j] in the
// same pass. One shared body, matching the v0.8 allocation of the converter.
inline void load_geometry_matrix(
    const double* source, std::uint32_t* image,
    std::uint32_t* transpose_image, int matrix_selector, int transpose,
    int rows, int columns, ap_uint<1>& range_violation) {
#pragma HLS INLINE off
    const double input_limit = static_cast<double>(1ULL << (DATA_I - 1));
load_geometry_rows:
    for (int i = 0; i < rows; ++i) {
        const std::uint32_t row_base =
            static_cast<std::uint32_t>(i) * static_cast<std::uint32_t>(columns);
    load_geometry_columns:
        for (int j = 0; j < columns; ++j) {
            const double value =
                source == nullptr ? 0.0 : source[row_base + static_cast<std::uint32_t>(j)];
            const dt fixed = binary64_to_dt(value, input_limit, range_violation);
            write_image(image, row_base + static_cast<std::uint32_t>(j), fixed);
            if (matrix_selector == GEOMETRY_A) {
                resident_A[i][j] = fixed;
            } else if (matrix_selector == GEOMETRY_C) {
                resident_C[i][j] = fixed;
                if (transpose) {
                    resident_Ct[j][i] = fixed;
                    const std::uint32_t transposed_index =
                        static_cast<std::uint32_t>(j) *
                            static_cast<std::uint32_t>(rows) +
                        static_cast<std::uint32_t>(i);
                    write_image(transpose_image, transposed_index, fixed);
                }
            } else {
                resident_G[i][j] = fixed;
            }
        }
    }
}

inline void load_cns_scale(const double* cns_source,
                           const double* scale_source, int rows,
                           ap_uint<1>& cns_range,
                           ap_uint<1>& scale_range) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances = binary64_to_dt limit = 1
    const double input_limit = static_cast<double>(1ULL << (DATA_I - 1));
load_cns_scale_shared:
    for (int i = 0; i < rows; ++i) {
        const double cns_value = cns_source == nullptr ? 0.0 : cns_source[i];
        const double scale_value =
            scale_source == nullptr ? 0.0 : scale_source[i];
        resident_cns[i] = binary64_to_dt(cns_value, input_limit, cns_range);
        resident_scale[i] =
            binary64_to_dt(scale_value, input_limit, scale_range);
    }
}

// Block table check, run before anything resident changes. Reads the
// binary64 / word images once. A bound must sit inside the state range
// [-128, 128) and a total inside the accumulator range [-32768, 32768); NaN
// fails both comparisons. Totals are checked after their conversion, against
// the exact sums of the converted bounds, so a feasible table here is
// feasible for the fixed-point projector.
inline int validate_blocks(const std::uint32_t* len_cfg, const double* lo_cfg,
                           const double* hi_cfg, const double* total_cfg,
                           int n, int nb) {
#pragma HLS INLINE off
    if (nb < 1 || nb > MAXB) return snn_v08::ERR_BAD_BLOCKS;
    if (len_cfg == nullptr || lo_cfg == nullptr || hi_cfg == nullptr ||
        total_cfg == nullptr)
        return snn_v08::ERR_BAD_BLOCKS;
    const double state_limit = static_cast<double>(1ULL << (DATA_I - 1));
    const double total_limit = static_cast<double>(1ULL << (ACC_I - 1));
    bool bad = false;
    int start = 0;
validate_block_table:
    for (int k = 0; k < nb; ++k) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 128
        const std::uint32_t word = len_cfg[k];
        const int len = static_cast<int>(word & snn_v08::BLOCK_LEN_MASK);
        if ((word & ~snn_v08::BLOCK_WORD_MASK) != 0 || len < 1 ||
            len > PMAX || start + len > n) {
            bad = true;
            break;
        }
        blk_t lo_sum = 0;
        blk_t hi_sum = 0;
    validate_block_bounds:
        for (int u = 0; u < len; ++u) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 8
            const double lo_value = lo_cfg[start + u];
            const double hi_value = hi_cfg[start + u];
            if (!(lo_value >= -state_limit && lo_value < state_limit) ||
                !(hi_value >= -state_limit && hi_value < state_limit)) {
                bad = true;
                break;
            }
            const dt lo = static_cast<dt>(lo_value);
            const dt hi = static_cast<dt>(hi_value);
            if (lo > hi) {
                bad = true;
                break;
            }
            lo_sum += static_cast<blk_t>(lo);
            hi_sum += static_cast<blk_t>(hi);
        }
        if (bad) break;
        if ((word & snn_v08::BLOCK_HAS_SUM) != 0) {
            const double total_value = total_cfg[k];
            if (!(total_value >= -total_limit && total_value < total_limit)) {
                bad = true;
                break;
            }
            const blk_t total =
                static_cast<blk_t>(static_cast<acc_t>(total_value));
            if (total < lo_sum || total > hi_sum) {
                bad = true;
                break;
            }
        }
        start += len;
    }
    return bad ? static_cast<int>(snn_v08::ERR_BAD_BLOCKS)
               : static_cast<int>(snn_v08::ERR_OK);
}

// Commit a validated block table. Coordinates outside every block keep
// lo = hi = 0 in the tables; the projector never reads them.
inline void load_blocks(const std::uint32_t* len_cfg, const double* lo_cfg,
                        const double* hi_cfg, const double* total_cfg,
                        int n, int nb) {
#pragma HLS INLINE off
clear_block_bounds:
    for (int i = 0; i < MAXN; ++i) {
        resident_lo[i] = 0;
        resident_hi[i] = 0;
    }
    int start = 0;
load_block_table:
    for (int k = 0; k < nb; ++k) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 128
        const std::uint32_t word = len_cfg[k];
        const int len = static_cast<int>(word & snn_v08::BLOCK_LEN_MASK);
        block_start[k] = start;
        block_len[k] = len;
        block_has_sum[k] = (word & snn_v08::BLOCK_HAS_SUM) != 0 ? 1 : 0;
        block_total[k] = (word & snn_v08::BLOCK_HAS_SUM) != 0
                             ? static_cast<blk_t>(
                                   static_cast<acc_t>(total_cfg[k]))
                             : static_cast<blk_t>(0);
    load_block_bounds:
        for (int u = 0; u < len; ++u) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 8
            resident_lo[start + u] = static_cast<dt>(lo_cfg[start + u]);
            resident_hi[start + u] = static_cast<dt>(hi_cfg[start + u]);
        }
        start += len;
    }
    configured_covered = start;
}

inline int configure_geometry(
    const double* cns_cfg, const double* row_scale_cfg,
    const double* x0_in, int n, int m, double k0_f, double ctol_f,
    int n_iters, int projmax, int has_lower, double lower_f, int has_upper,
    double upper_f, double k0_floor_f, int decay_segment,
    int requested_route, const std::uint32_t* blk_len_cfg,
    const double* blk_lo_cfg, const double* blk_hi_cfg,
    const double* blk_total_cfg, int n_blocks, int proj_mode) {
#pragma HLS INLINE off
    if (proj_mode != snn_v08::PROJ_ROWS && proj_mode != snn_v08::PROJ_BLOCKS)
        return snn_v08::ERR_BAD_DIMENSIONS;
    const bool blocks = proj_mode == snn_v08::PROJ_BLOCKS;
    if (!blocks) {
        // The v09b check, unchanged.
        if (!dimensions_valid(n, m) || n_iters <= 0 || projmax <= 0 ||
            (has_lower != 0 && has_lower != 1) ||
            (has_upper != 0 && has_upper != 1))
            return snn_v08::ERR_BAD_DIMENSIONS;
    } else {
        // The block route has no rows and no scalar box: m = 0, both bound
        // flags 0. projmax and ctol are not read.
        if (!dimensions_valid(n, 1) || m != 0 || n_iters <= 0 ||
            has_lower != 0 || has_upper != 0)
            return snn_v08::ERR_BAD_DIMENSIONS;
    }

    if (!std::isfinite(k0_floor_f) || k0_floor_f < 0.0)
        return snn_v08::ERR_BAD_K0_FLOOR;
    const dt next_k0 = static_cast<dt>(k0_f);
    const dt next_k0_floor = static_cast<dt>(k0_floor_f);
    const std::uint32_t start_quanta = dt_to_raw(next_k0);
    const std::uint32_t floor_quanta = dt_to_raw(next_k0_floor);
    if (k0_floor_f > 0.0) {
        if (!(k0_floor_f < k0_f) || decay_segment < 1 || floor_quanta == 0 ||
            floor_quanta < snn_v09c_decay::MIN_FLOOR_QUANTA ||
            floor_quanta >= start_quanta)
            return snn_v08::ERR_BAD_K0_FLOOR;
        const int levels =
            snn_v09c_decay::level_count(start_quanta, floor_quanta);
        if (static_cast<long long>(decay_segment) * levels > n_iters)
            return snn_v08::ERR_BAD_K0_FLOOR;
    }

    const int route = choose_route(n, blocks ? 1 : m, requested_route);
    if (route < 0) return snn_v08::ERR_CAPACITY;
    if (blocks) {
        const int block_error = validate_blocks(
            blk_len_cfg, blk_lo_cfg, blk_hi_cfg, blk_total_cfg, n, n_blocks);
        if (block_error != snn_v08::ERR_OK) return block_error;
    }

    // Validation is complete before the current configuration changes. A
    // rejected FORCE_CG or FORCE_STREAM leaves the previous one intact.
    configured_n = n;
    configured_m = m;
    configured_route = route;
    configured_iters = n_iters;
    configured_projmax = projmax;
    configured_has_lower = has_lower;
    configured_has_upper = has_upper;
    configured_k0 = next_k0;
    configured_k0_floor = next_k0_floor;
    configured_k0_floor_triple = static_cast<ap_uint<34>>(floor_quanta) * 3;
    configured_decay_segment = k0_floor_f > 0.0 ? decay_segment : 0;
    configured_ctol = static_cast<dt>(ctol_f);
    configured_lower = static_cast<dt>(lower_f);
    configured_upper = static_cast<dt>(upper_f);
    configured_mode = proj_mode;
    configured_nb = blocks ? n_blocks : 0;
    configured_covered = 0;
    if (blocks)
        load_blocks(blk_len_cfg, blk_lo_cfg, blk_hi_cfg, blk_total_cfg, n,
                    n_blocks);

    a_range_violation = 0;
    c_range_violation = 0;
    g_range_violation = 0;
    cns_range_violation = 0;
    scale_range_violation = 0;
    initial_range_violation = 0;
    load_cns_scale(cns_cfg, row_scale_cfg, m, cns_range_violation,
                   scale_range_violation);

    const double input_limit = static_cast<double>(1ULL << (DATA_I - 1));
initialize_state:
    for (int i = 0; i < n; ++i) {
        const double value = x0_in == nullptr ? 0.0 : x0_in[i];
        if (x0_in != nullptr &&
            (value < -input_limit || value >= input_limit))
            initial_range_violation = 1;
        resident_state[i] = static_cast<dt>(value);
    }
    for (int i = n; i < MAXN; ++i) resident_state[i] = static_cast<dt>(0);

    is_configured = 1;
    is_stopped = 0;
    state_has_committed = 0;
    return snn_v08::ERR_OK;
}

inline int refresh_a(int n, int m) {
#pragma HLS INLINE off
    if (!is_configured) return snn_v08::ERR_NOT_CONFIGURED;
    if (n != configured_n || m != configured_m ||
        !dimensions_valid(
            n, configured_mode == snn_v08::PROJ_BLOCKS ? 1 : m))
        return snn_v08::ERR_BAD_DIMENSIONS;
    a_range_violation = 0;
    return snn_v08::ERR_OK;
}

inline void apply_shift(dt* x, dt* shifted, int n, int stride, int tail) {
#pragma HLS INLINE off
    if (stride == 0) {
        for (int i = 0; i < n; ++i) shifted[i] = x[i];
    } else {
    shift_body:
        for (int i = 0; i < n; ++i) {
            if (i < n - stride) {
                shifted[i] = x[i + stride];
            } else if (tail == snn_v08::REPEAT_LAST) {
                shifted[i] = x[n - 1];
            } else {
                shifted[i] = x[i];
            }
        }
    }
    for (int i = 0; i < n; ++i) x[i] = shifted[i];
}

inline void write_telemetry(long long* x_raw_out,
                            unsigned long long* telemetry_out, dt* x,
                            int n, int status, int executed,
                            int n_iters, ap_uint<64> total_events,
                            ap_uint<64> row_events,
                            ap_uint<64> lower_events,
                            ap_uint<64> upper_events,
                            ap_uint<64> cap_rechecks,
                            ap_uint<64> event_digest,
                            ap_uint<64> first_candidate,
                            ap_uint<64> last_candidate,
                            ap_uint<1> any_range_violation) {
#pragma HLS INLINE off
    if (x_raw_out != nullptr) {
    write_state:
        for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II = 1
            const ap_int<DATA_W> raw = x[i].range(DATA_W - 1, 0);
            const ap_int<64> extended = raw;
            x_raw_out[i] = static_cast<long long>(extended);
        }
    }
    if (telemetry_out == nullptr) return;
    telemetry_out[0] = snn_v08::TELEMETRY_MAGIC;
    telemetry_out[1] = static_cast<unsigned long long>(status);
    telemetry_out[2] = static_cast<unsigned long long>(n_iters);
    telemetry_out[3] = static_cast<unsigned long long>(executed);
    telemetry_out[4] = status == 0 && executed == n_iters ? 1ULL : 0ULL;
    telemetry_out[5] = static_cast<unsigned long long>(total_events);
    telemetry_out[6] = static_cast<unsigned long long>(row_events);
    telemetry_out[7] = static_cast<unsigned long long>(lower_events);
    telemetry_out[8] = static_cast<unsigned long long>(upper_events);
    telemetry_out[9] = static_cast<unsigned long long>(cap_rechecks);
    telemetry_out[10] = static_cast<unsigned long long>(event_digest);
    telemetry_out[11] = static_cast<unsigned long long>(first_candidate);
    telemetry_out[12] = static_cast<unsigned long long>(last_candidate);
    telemetry_out[13] = static_cast<unsigned long long>(DATA_W);
    telemetry_out[14] = static_cast<unsigned long long>(DATA_I);
    telemetry_out[15] = static_cast<unsigned long long>(any_range_violation);
}

struct CandidateWinner {
    acc_t score;
    int index;
    int kind;
    ap_uint<1> valid;
};

inline CandidateWinner prefer_earlier(CandidateWinner earlier,
                                      CandidateWinner later) {
#pragma HLS INLINE
    if (!later.valid) return earlier;
    if (!earlier.valid) return later;
    if (later.score > earlier.score) return later;
    return earlier;
}

inline CandidateWinner reduce_lanes(const CandidateWinner lane[SCAN_LANES]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable = lane complete
    const CandidateWinner w01 = prefer_earlier(lane[0], lane[1]);
    const CandidateWinner w23 = prefer_earlier(lane[2], lane[3]);
    const CandidateWinner w45 = prefer_earlier(lane[4], lane[5]);
    const CandidateWinner w67 = prefer_earlier(lane[6], lane[7]);
    const CandidateWinner w03 = prefer_earlier(w01, w23);
    const CandidateWinner w47 = prefer_earlier(w45, w67);
    return prefer_earlier(w03, w47);
}

inline void consider_group(CandidateWinner& best, CandidateWinner group,
                           int kind) {
#pragma HLS INLINE
    if (!group.valid) return;
    if (!best.valid || group.score > best.score) {
        group.kind = kind;
        best = group;
    }
}

// First maximum over rows (residual * scale), then lower facets
// (lower - x), then upper facets (x - upper). One pipelined pass steps
// SCAN_LANES coordinates. Families stay separate during the pass and combine
// at the end, so a later lower candidate still beats an earlier upper
// candidate on a tie. Within a family the tree plus a strict-greater update
// is the scalar first-maximum rule.
inline CandidateWinner scan_candidates(const dt x[MAXN],
                                      const dt residual[MAXM], dt lower_bound,
                                      dt upper_bound, int n, int m,
                                      int has_lower, int has_upper) {
#pragma HLS INLINE
    CandidateWinner best_row;
    best_row.score = 0;
    best_row.index = 0;
    best_row.kind = 0;
    best_row.valid = 0;
    CandidateWinner best_lower = best_row;
    CandidateWinner best_upper = best_row;

    const int bound_span = (has_lower || has_upper) ? n : 0;
    const int span = bound_span > m ? bound_span : m;

scan_fused:
    for (int base = 0; base < span; base += SCAN_LANES) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16
        CandidateWinner row_lane[SCAN_LANES];
        CandidateWinner lower_lane[SCAN_LANES];
        CandidateWinner upper_lane[SCAN_LANES];
#pragma HLS ARRAY_PARTITION variable = row_lane complete
#pragma HLS ARRAY_PARTITION variable = lower_lane complete
#pragma HLS ARRAY_PARTITION variable = upper_lane complete
        for (int k = 0; k < SCAN_LANES; ++k) {
#pragma HLS UNROLL
            const int local = base + k;
            const ap_uint<1> row_ok = local < m;
            const ap_uint<1> col_ok = local < n;
            const acc_t row_score = static_cast<acc_t>(residual[local]) *
                                    static_cast<acc_t>(resident_scale[local]);
            const acc_t lower_score = static_cast<acc_t>(lower_bound) -
                                      static_cast<acc_t>(x[local]);
            const acc_t upper_score = static_cast<acc_t>(x[local]) -
                                      static_cast<acc_t>(upper_bound);
            row_lane[k].score = row_ok ? row_score : static_cast<acc_t>(0);
            row_lane[k].index = local;
            row_lane[k].kind = 0;
            row_lane[k].valid = row_ok;
            lower_lane[k].score = col_ok ? lower_score : static_cast<acc_t>(0);
            lower_lane[k].index = local;
            lower_lane[k].kind = 1;
            lower_lane[k].valid = col_ok;
            upper_lane[k].score = col_ok ? upper_score : static_cast<acc_t>(0);
            upper_lane[k].index = local;
            upper_lane[k].kind = 2;
            upper_lane[k].valid = col_ok;
        }
        if (base < m) consider_group(best_row, reduce_lanes(row_lane), 0);
        if (has_lower && base < n)
            consider_group(best_lower, reduce_lanes(lower_lane), 1);
        if (has_upper && base < n)
            consider_group(best_upper, reduce_lanes(upper_lane), 2);
    }
    return prefer_earlier(best_row, prefer_earlier(best_lower, best_upper));
}

// Hessian y = A x. One pipeline step still covers UF=8 columns and RG=4
// rows (32 products). Each row folds those columns as two mac_four partials
// from zero, low columns first, then adds each partial into acc. Edge lanes
// are masked the way the WINNER amac loop masks them. The store is cast_dt,
// the v0.8 saturating store, not a bare dt cast of a partial sum.
inline void hessian_matvec(dt Ax[MAXN], const dt x[MAXN], int n,
                           ap_uint<1> lane_range_violation[SCAN_LANES]) {
#pragma HLS INLINE
hessian_rows:
    for (int i0 = 0; i0 < n; i0 += RG) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 32
        acc_t acc[RG];
#pragma HLS ARRAY_PARTITION variable = acc complete
        for (int g = 0; g < RG; ++g) acc[g] = 0;
    hessian_columns:
        for (int j = 0; j < n; j += UF) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16
            for (int g = 0; g < RG; ++g) {
#pragma HLS UNROLL
                const int ii = i0 + g;
                // Low half: absolute columns j+0..j+3. Fresh partial.
                acc_t part_lo = 0;
                for (int u = 0; u < 4; ++u) {
#pragma HLS UNROLL
                    const int jj = j + u;
                    if (jj < n && ii < n)
                        part_lo += resident_A[ii][jj] * x[jj];
                }
                // High half: absolute columns j+4..j+7. Fresh partial, so
                // these four products do not round against part_lo.
                acc_t part_hi = 0;
                for (int u = 0; u < 4; ++u) {
#pragma HLS UNROLL
                    const int jj = j + 4 + u;
                    if (jj < n && ii < n)
                        part_hi += resident_A[ii][jj] * x[jj];
                }
                // Separate adds. acc += (part_lo + part_hi) clips when the
                // sum of the two partials saturates acc_t and mac_four does
                // not, or the other way around.
                acc[g] += part_lo;
                acc[g] += part_hi;
            }
        }
#pragma HLS UNROLL
        for (int g = 0; g < RG; ++g) {
            if (i0 + g < n)
                Ax[i0 + g] = cast_dt(acc[g], lane_range_violation[g]);
        }
    }
}

// Residual r = C x + d. Same two mac_four partials as the Hessian. d is
// added in acc_t before the saturating cast, which is the v0.8 order. A cast
// of the accumulator to dt followed by a dt add of d would not match.
inline void residual_matvec(dt residual[MAXM], const dt x[MAXN], const dt d[MAXM],
                            int m, int n,
                            ap_uint<1> lane_range_violation[SCAN_LANES]) {
#pragma HLS INLINE off
residual_rows:
    for (int i0 = 0; i0 < m; i0 += RG) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 32
        acc_t acc[RG];
#pragma HLS ARRAY_PARTITION variable = acc complete
        for (int g = 0; g < RG; ++g) acc[g] = 0;
    residual_columns:
        for (int j = 0; j < n; j += UF) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16
            for (int g = 0; g < RG; ++g) {
#pragma HLS UNROLL
                const int ii = i0 + g;
                acc_t part_lo = 0;
                for (int u = 0; u < 4; ++u) {
#pragma HLS UNROLL
                    const int jj = j + u;
                    if (jj < n && ii < m)
                        part_lo += resident_C[ii][jj] * x[jj];
                }
                acc_t part_hi = 0;
                for (int u = 0; u < 4; ++u) {
#pragma HLS UNROLL
                    const int jj = j + 4 + u;
                    if (jj < n && ii < m)
                        part_hi += resident_C[ii][jj] * x[jj];
                }
                acc[g] += part_lo;
                acc[g] += part_hi;
            }
        }
#pragma HLS UNROLL
        for (int g = 0; g < RG; ++g) {
            if (i0 + g < m)
                residual[i0 + g] = cast_dt(
                    acc[g] + static_cast<acc_t>(d[i0 + g]),
                    lane_range_violation[g]);
        }
    }
}

inline void or_lane_flags(ap_uint<1> lane_range_violation[SCAN_LANES],
                          const ap_uint<1> lane_flag[SCAN_LANES]) {
#pragma HLS INLINE
    for (int lane = 0; lane < SCAN_LANES; ++lane) {
#pragma HLS UNROLL
        lane_range_violation[lane] = lane_range_violation[lane] | lane_flag[lane];
    }
}

// Exact floor(N / d) for 0 <= N < 2^47 and d in 1..8 by one multiply
// (Granlund and Montgomery 1994, Theorem 4.2 with W = 47): with
// l = ceil(log2 d) and M = floor(2^(47+l) / d) + 1, 2^(47+l) < M d <=
// 2^(47+l) + 2^l, so floor(N M / 2^(47+l)) = floor(N / d) for every N < 2^47.
// Index 0 is unused (d >= 1 is guaranteed by the caller). The native build
// runs the same expression, and tests/test_v09c_divider.py checks it against
// integer division.
inline ap_uint<47> divide_small(ap_uint<47> numerator, ap_uint<4> divisor) {
#pragma HLS INLINE
    static const ap_uint<49> multiplier[9] = {
        0ULL,
        140737488355329ULL,  // d=1: 2^47 + 1, shift 47
        140737488355329ULL,  // d=2: 2^47 + 1, shift 48
        187649984473771ULL,  // d=3: floor(2^49/3) + 1, shift 49
        140737488355329ULL,  // d=4: 2^47 + 1, shift 49
        225179981368525ULL,  // d=5: floor(2^50/5) + 1, shift 50
        187649984473771ULL,  // d=6: floor(2^50/6) + 1, shift 50
        160842843834661ULL,  // d=7: floor(2^50/7) + 1, shift 50
        140737488355329ULL,  // d=8: 2^47 + 1, shift 50
    };
    static const ap_uint<6> shift[9] = {0, 47, 48, 49, 49, 50, 50, 50, 50};
    const ap_uint<96> product =
        static_cast<ap_uint<96>>(numerator) * multiplier[divisor];
    return static_cast<ap_uint<47>>(product >> shift[divisor]);
}

struct BlockCounters {
    ap_uint<64> moved = 0;        // block projections that changed x
    ap_uint<64> sum_moved = 0;    // ... of those, blocks with a sum
    ap_uint<64> lower = 0;        // coordinates clipped to their lower bound
    ap_uint<64> upper = 0;        // coordinates clipped to their upper bound
};

// The exact Euclidean projection onto each block's {lo <= z <= hi, 1'z = c}
// (or onto the box alone), applied once per outer iteration after the
// gradient step: x_B <- clip(y_B - tau, lo_B, hi_B), y = the gradient-step
// state. tau is a root of phi(t) = sum clip(y_i - t, lo_i, hi_i) - c, a
// non-increasing piecewise-linear function with breakpoints y_i - hi_i and
// y_i - lo_i. The scan evaluates phi at every breakpoint (exact in blk_t),
// takes t_a = the largest breakpoint with phi(t_a) >= c and, if
// phi(t_a) > c, the next breakpoint t_b > t_a and the number k >= 1 of
// coordinates free on (t_a, t_b); then tau = t_a + floor((phi(t_a)-c)/k)
// on the 2^-32 grid. No sort, no iteration, no tolerance. The only
// roundings are that floor and the final cast of y_i - tau to the state
// format (convergent rounding; a clipped coordinate is its bound exactly).
// Configure guarantees sum lo <= c <= sum hi, which makes t_a exist and,
// when phi(t_a) > c, t_b exist and k >= 1.
inline void project_blocks(int outer, BlockCounters& counters,
                           ap_uint<64>& event_digest,
                           ap_uint<64>& first_candidate,
                           ap_uint<64>& last_candidate) {
#pragma HLS INLINE off
block_loop:
    for (int k = 0; k < configured_nb; ++k) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 128
        const int start = block_start[k];
        const int len = block_len[k];
        const bool has_sum = block_has_sum[k] != 0;
        const blk_t total = block_total[k];

        dt y[PMAX];
        dt lo[PMAX];
        dt hi[PMAX];
        ap_uint<1> valid[PMAX];
#pragma HLS ARRAY_PARTITION variable = y complete
#pragma HLS ARRAY_PARTITION variable = lo complete
#pragma HLS ARRAY_PARTITION variable = hi complete
#pragma HLS ARRAY_PARTITION variable = valid complete
    clear_block_lanes:
        for (int u = 0; u < PMAX; ++u) {
#pragma HLS UNROLL
            y[u] = 0;
            lo[u] = 0;
            hi[u] = 0;
            valid[u] = 0;
        }
    load_block:
        for (int u = 0; u < len; ++u) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 8
            y[u] = block_y[start + u];
            lo[u] = resident_lo[start + u];
            hi[u] = resident_hi[start + u];
            valid[u] = 1;
        }

        blk_t tau = 0;
        if (has_sum) {
            // Breakpoints: 2u = y_u - hi_u (u leaves its upper bound),
            // 2u+1 = y_u - lo_u (u reaches its lower bound).
            blk_t point[2 * PMAX];
            ap_uint<1> point_valid[2 * PMAX];
#pragma HLS ARRAY_PARTITION variable = point complete
#pragma HLS ARRAY_PARTITION variable = point_valid complete
        make_breakpoints:
            for (int u = 0; u < PMAX; ++u) {
#pragma HLS UNROLL
                point[2 * u] =
                    static_cast<blk_t>(y[u]) - static_cast<blk_t>(hi[u]);
                point[2 * u + 1] =
                    static_cast<blk_t>(y[u]) - static_cast<blk_t>(lo[u]);
                point_valid[2 * u] = valid[u];
                point_valid[2 * u + 1] = valid[u];
            }

            blk_t t_a = 0;
            blk_t phi_a = 0;
            ap_uint<1> found = 0;
        phi_scan:
            for (int j = 0; j < 2 * PMAX; ++j) {
#pragma HLS PIPELINE II = 1
                const blk_t t = point[j];
                blk_t phi = 0;
                for (int u = 0; u < PMAX; ++u) {
#pragma HLS UNROLL
                    blk_t v = static_cast<blk_t>(y[u]) - t;
                    if (v < static_cast<blk_t>(lo[u])) v = lo[u];
                    if (v > static_cast<blk_t>(hi[u])) v = hi[u];
                    if (valid[u]) phi += v;
                }
                if (point_valid[j] && phi >= total &&
                    (!found || t > t_a)) {
                    t_a = t;
                    phi_a = phi;
                    found = 1;
                }
            }

            if (phi_a == total) {
                tau = t_a;
            } else {
                blk_t t_b = 0;
                ap_uint<1> have_b = 0;
            segment_scan:
                for (int j = 0; j < 2 * PMAX; ++j) {
#pragma HLS PIPELINE II = 1
                    const blk_t t = point[j];
                    if (point_valid[j] && t > t_a && (!have_b || t < t_b)) {
                        t_b = t;
                        have_b = 1;
                    }
                }
                ap_uint<4> free_count = 0;
            count_free:
                for (int u = 0; u < PMAX; ++u) {
#pragma HLS UNROLL
                    if (valid[u] && point[2 * u] <= t_a &&
                        point[2 * u + 1] >= t_b)
                        ++free_count;
                }
                // Unreachable on a validated table; keeps the divider total.
                if (free_count == 0) free_count = 1;
                const blk_t delta = phi_a - total;
                const ap_uint<47> delta_raw = delta.range(46, 0);
                const ap_uint<47> step_raw =
                    divide_small(delta_raw, free_count);
                blk_t step = 0;
                step.range(46, 0) = step_raw;
                tau = t_a + step;
            }
        }

        dt out[PMAX];
#pragma HLS ARRAY_PARTITION variable = out complete
        ap_uint<1> moved = 0;
        ap_uint<4> lower_hits = 0;
        ap_uint<4> upper_hits = 0;
    clip_block:
        for (int u = 0; u < PMAX; ++u) {
#pragma HLS UNROLL
            const blk_t v = static_cast<blk_t>(y[u]) - tau;
            dt value;
            if (v < static_cast<blk_t>(lo[u])) {
                value = lo[u];
                if (valid[u]) ++lower_hits;
            } else if (v > static_cast<blk_t>(hi[u])) {
                value = hi[u];
                if (valid[u]) ++upper_hits;
            } else {
                // Inside [lo, hi], both on the 2^-24 grid, so the
                // convergent rounding stays inside and cannot saturate.
                value = static_cast<dt>(v);
            }
            out[u] = value;
            if (valid[u] && value != y[u]) moved = 1;
        }
    store_block:
        for (int u = 0; u < len; ++u) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 8
            block_out[start + u] = out[u];
        }

        counters.lower += lower_hits;
        counters.upper += upper_hits;
        if (moved) {
            ++counters.moved;
            if (has_sum) ++counters.sum_moved;
            const ap_uint<64> candidate = static_cast<ap_uint<64>>(k);
            if (first_candidate == static_cast<ap_uint<64>>(NO_CANDIDATE))
                first_candidate = candidate;
            last_candidate = candidate;
            const ap_int<ACC_W> tau_bits = tau.range(ACC_W - 1, 0);
            const ap_int<64> tau_word = tau_bits;
            event_digest = digest_word(
                event_digest, static_cast<ap_uint<64>>(outer));
            event_digest = digest_word(event_digest, candidate);
            event_digest =
                digest_word(event_digest, static_cast<ap_uint<64>>(tau_word));
        }
    }
}

inline int solve_current(const double* b_in, const double* d_in,
                         const double* x0_in, long long* x_raw_out,
                         unsigned long long* telemetry_out, int start_mode,
                         int shift_stride, int tail_policy) {
#pragma HLS INLINE off
    if (!is_configured) return snn_v08::ERR_NOT_CONFIGURED;
    if (start_mode < snn_v08::RESIDENT_WARM ||
        start_mode > snn_v08::COLD_ZERO || shift_stride < 0 ||
        shift_stride > configured_n ||
        (tail_policy != snn_v08::HOLD_TAIL &&
         tail_policy != snn_v08::REPEAT_LAST))
        return snn_v08::ERR_BAD_DIMENSIONS;

    dt b[MAXN];
    dt d[MAXM];
    dt x[MAXN];
    dt shifted[MAXN];
    dt Ax[MAXN];
    dt residual[MAXM];
    using gradient_sum_t = decltype(acc_t() + acc_t());
    using gradient_product_t = decltype(acc_t() * gradient_sum_t());
#pragma HLS ARRAY_PARTITION variable = b cyclic factor = 4 dim = 1
#pragma HLS ARRAY_PARTITION variable = d cyclic factor = 4 dim = 1
#pragma HLS ARRAY_PARTITION variable = x cyclic factor = 8 dim = 1
#pragma HLS ARRAY_PARTITION variable = residual cyclic factor = 8 dim = 1
#pragma HLS ARRAY_PARTITION variable = Ax cyclic factor = 4 dim = 1
#ifndef __SYNTHESIS__
    // Padding lanes of a scan group read past n or m. The winner mask
    // discards those lanes. Zeroing keeps the native read defined.
    for (int i = 0; i < MAXN; ++i) x[i] = static_cast<dt>(0);
    for (int i = 0; i < MAXM; ++i) residual[i] = static_cast<dt>(0);
#endif

    ap_uint<1> input_range_violation = geometry_range_violation;
    if (start_mode == snn_v08::RESIDENT_WARM && !state_has_committed)
        input_range_violation |= initial_range_violation;
    ap_uint<1> scalar_range_violation = 0;
    ap_uint<1> gradient_range_violation = 0;
    ap_uint<1> lane_range_violation[SCAN_LANES];
#pragma HLS ARRAY_PARTITION variable = lane_range_violation complete
init_range_flags:
    for (int lane = 0; lane < SCAN_LANES; ++lane) lane_range_violation[lane] = 0;

    const double input_limit = static_cast<double>(1ULL << (DATA_I - 1));
load_b:
    for (int i = 0; i < configured_n; ++i) {
        const double value = b_in == nullptr ? 0.0 : b_in[i];
        if (b_in != nullptr &&
            (value < -input_limit || value >= input_limit))
            input_range_violation = 1;
        b[i] = static_cast<dt>(value);
    }
load_d:
    for (int i = 0; i < configured_m; ++i) {
        const double value = d_in == nullptr ? 0.0 : d_in[i];
        if (d_in != nullptr &&
            (value < -input_limit || value >= input_limit))
            input_range_violation = 1;
        d[i] = static_cast<dt>(value);
    }

select_start:
    for (int i = 0; i < configured_n; ++i) {
        if (start_mode == snn_v08::RESIDENT_WARM) {
            x[i] = resident_state[i];
        } else if (start_mode == snn_v08::HOST_X0) {
            const double value = x0_in == nullptr ? 0.0 : x0_in[i];
            if (x0_in != nullptr &&
                (value < -input_limit || value >= input_limit))
                input_range_violation = 1;
            x[i] = static_cast<dt>(value);
        } else {
            x[i] = static_cast<dt>(0);
        }
    }
    apply_shift(x, shifted, configured_n, shift_stride, tail_policy);

    dt k0 = configured_k0;
    dt k0_floor = configured_k0_floor;
    int seg = configured_decay_segment;
    const bool decay = (k0_floor > dt(0));
#ifndef __SYNTHESIS__
    debug_reset_k0(k0);
#endif
    const dt ctol = configured_ctol;
    const dt lower = configured_lower;
    const dt upper = configured_upper;
    ap_uint<64> event_digest = DIGEST_OFFSET;
    ap_uint<64> total_events = 0;
    ap_uint<64> row_events = 0;
    ap_uint<64> lower_events = 0;
    ap_uint<64> upper_events = 0;
    ap_uint<64> cap_rechecks = 0;
    ap_uint<64> first_candidate = NO_CANDIDATE;
    ap_uint<64> last_candidate = NO_CANDIDATE;
    int status = 0;
    int executed = 0;
    BlockCounters block_counters;

outer_loop:
    for (int outer = 0; outer < configured_iters; ++outer) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 30000
        hessian_matvec(Ax, x, configured_n, lane_range_violation);

    gradient_fused_step:
        for (int i = 0; i < configured_n; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = x type = inter dependent = false
            const gradient_product_t product =
                static_cast<acc_t>(k0) *
                (static_cast<acc_t>(Ax[i]) + static_cast<acc_t>(b[i]));
            const acc_t next = static_cast<acc_t>(
                static_cast<acc_t>(x[i]) - product);
            const dt y_value = cast_dt(next, gradient_range_violation);
            x[i] = y_value;
            block_y[i] = y_value;
        }

        if (configured_mode == snn_v08::PROJ_BLOCKS) {
            project_blocks(outer, block_counters, event_digest,
                           first_candidate, last_candidate);
        block_write_back:
            for (int i = 0; i < configured_covered; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 128
                x[i] = block_out[i];
            }
        } else {
        residual_matvec(residual, x, d, configured_m, configured_n,
                        lane_range_violation);

        bool left_sweep = false;
    projection_loop:
        for (int ordinal = 0; ordinal < configured_projmax; ++ordinal) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 10000
            const CandidateWinner selected = scan_candidates(
                x, residual, lower, upper, configured_n, configured_m,
                configured_has_lower, configured_has_upper);
            const int winner = selected.index;
            const int kind = selected.kind;
            const acc_t best = selected.score;
            if (best <= static_cast<acc_t>(ctol)) {
                left_sweep = true;
                break;
            }

            ap_uint<64> candidate = 0;
            if (kind == 0) {
                // True division. A reciprocal multiply is not the v0.8 step.
                const dt step = residual[winner] / resident_cns[winner];
            update_x_row:
                for (int j0 = 0; j0 < configured_n; j0 += UF) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = x type = inter dependent = false
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16
                    ap_uint<1> lane_flag[UF];
#pragma HLS ARRAY_PARTITION variable = lane_flag complete
                    for (int lane = 0; lane < UF; ++lane) {
#pragma HLS UNROLL
                        lane_flag[lane] = 0;
                        const int j = j0 + lane;
                        if (j < configured_n) {
                            const acc_t next =
                                static_cast<acc_t>(x[j]) -
                                static_cast<acc_t>(step) *
                                    static_cast<acc_t>(resident_C[winner][j]);
                            x[j] = cast_dt(next, lane_flag[lane]);
                        }
                    }
                    or_lane_flags(lane_range_violation, lane_flag);
                }
                // m <= 8 is one cyclic group. Unrolling it avoids a one-trip
                // pipeline call. Wider rows keep the pipelined loop. Lane k
                // is bank k in both. The arithmetic is the v0.8 residual
                // update either way.
                if (configured_m <= SCAN_LANES) {
                    ap_uint<1> lane_flag[SCAN_LANES];
#pragma HLS ARRAY_PARTITION variable = lane_flag complete
                    for (int lane = 0; lane < SCAN_LANES; ++lane) {
#pragma HLS UNROLL
                        lane_flag[lane] = 0;
                        if (lane < configured_m) {
                            const acc_t next =
                                static_cast<acc_t>(residual[lane]) -
                                static_cast<acc_t>(step) *
                                    static_cast<acc_t>(resident_G[winner][lane]);
                            residual[lane] = cast_dt(next, lane_flag[lane]);
                        }
                    }
                    or_lane_flags(lane_range_violation, lane_flag);
                } else {
                update_residual_row:
                    for (int i0 = 0; i0 < configured_m; i0 += UF) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16
                        ap_uint<1> lane_flag[UF];
#pragma HLS ARRAY_PARTITION variable = lane_flag complete
                        for (int lane = 0; lane < UF; ++lane) {
#pragma HLS UNROLL
                            lane_flag[lane] = 0;
                            const int i = i0 + lane;
                            if (i < configured_m) {
                                const acc_t next =
                                    static_cast<acc_t>(residual[i]) -
                                    static_cast<acc_t>(step) *
                                        static_cast<acc_t>(resident_G[winner][i]);
                                residual[i] = cast_dt(next, lane_flag[lane]);
                            }
                        }
                        or_lane_flags(lane_range_violation, lane_flag);
                    }
                }
                ++row_events;
                candidate = static_cast<ap_uint<64>>(winner);
            } else {
                const dt delta =
                    kind == 1 ? cast_dt(best, scalar_range_violation)
                              : cast_dt(-best, scalar_range_violation);
                x[winner] = cast_dt(static_cast<acc_t>(x[winner]) +
                                        static_cast<acc_t>(delta),
                                    scalar_range_violation);
                if (configured_m <= SCAN_LANES) {
                    ap_uint<1> lane_flag[SCAN_LANES];
#pragma HLS ARRAY_PARTITION variable = lane_flag complete
                    for (int lane = 0; lane < SCAN_LANES; ++lane) {
#pragma HLS UNROLL
                        lane_flag[lane] = 0;
                        if (lane < configured_m) {
                            const acc_t next =
                                static_cast<acc_t>(residual[lane]) +
                                static_cast<acc_t>(delta) *
                                    static_cast<acc_t>(resident_Ct[winner][lane]);
                            residual[lane] = cast_dt(next, lane_flag[lane]);
                        }
                    }
                    or_lane_flags(lane_range_violation, lane_flag);
                } else {
                update_residual_facet:
                    for (int i0 = 0; i0 < configured_m; i0 += UF) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16
                        ap_uint<1> lane_flag[UF];
#pragma HLS ARRAY_PARTITION variable = lane_flag complete
                        for (int lane = 0; lane < UF; ++lane) {
#pragma HLS UNROLL
                            lane_flag[lane] = 0;
                            const int i = i0 + lane;
                            if (i < configured_m) {
                                const acc_t next =
                                    static_cast<acc_t>(residual[i]) +
                                    static_cast<acc_t>(delta) *
                                        static_cast<acc_t>(resident_Ct[winner][i]);
                                residual[i] = cast_dt(next, lane_flag[lane]);
                            }
                        }
                        or_lane_flags(lane_range_violation, lane_flag);
                    }
                }
                if (kind == 1) {
                    ++lower_events;
                    candidate = static_cast<ap_uint<64>>(configured_m + winner);
                } else {
                    ++upper_events;
                    candidate = static_cast<ap_uint<64>>(
                        configured_m + configured_n + winner);
                }
            }

            if (first_candidate == static_cast<ap_uint<64>>(NO_CANDIDATE))
                first_candidate = candidate;
            last_candidate = candidate;
            event_digest = digest_word(
                event_digest, static_cast<ap_uint<64>>(outer));
            event_digest = digest_word(
                event_digest, static_cast<ap_uint<64>>(ordinal));
            event_digest = digest_word(event_digest, candidate);
            ++total_events;
        }

        if (!left_sweep) {
            ++cap_rechecks;
            residual_matvec(residual, x, d, configured_m, configured_n,
                            lane_range_violation);
            const CandidateWinner selected = scan_candidates(
                x, residual, lower, upper, configured_n, configured_m,
                configured_has_lower, configured_has_upper);
            acc_t maximum = 0;
            if (selected.valid && selected.score > maximum)
                maximum = selected.score;
            if (maximum > static_cast<acc_t>(ctol)) {
                status = 2;
                executed = outer + 1;
                break;
            }
        }
        }  // PROJ_ROWS
        executed = outer + 1;
        if (decay) {
            if (--seg == 0) {
                if (k0 > k0_floor) {
                    k0 = dt(k0 / 2);
                    const ap_uint<34> twice_k0 =
                        static_cast<ap_uint<34>>(dt_to_raw(k0)) << 1;
                    if (twice_k0 <= configured_k0_floor_triple)
                        k0 = k0_floor;
                }
                seg = configured_decay_segment;
            }
        }
#ifndef __SYNTHESIS__
        debug_record_k0(k0);
#endif
    }

    for (int i = 0; i < configured_n; ++i) resident_state[i] = x[i];
    state_has_committed = 1;
    initial_range_violation = 0;
    // Lane flags are not part of word 15. v0.6 and v0.8 both omit them.
    const ap_uint<1> any_range_violation =
        input_range_violation | scalar_range_violation |
        gradient_range_violation;
    // Block route telemetry reuses the event words: 5 = block projections
    // that moved x, 6 = those with a sum, 7 / 8 = coordinates clipped to a
    // lower / upper bound, 9 = 0; 10-12 = digest and first / last moved
    // block index. The digest folds (outer, block, tau bits) per moved block.
    if (configured_mode == snn_v08::PROJ_BLOCKS) {
        total_events = block_counters.moved;
        row_events = block_counters.sum_moved;
        lower_events = block_counters.lower;
        upper_events = block_counters.upper;
    }
    write_telemetry(x_raw_out, telemetry_out, x, configured_n, status,
                    executed, configured_iters, total_events, row_events,
                    lower_events, upper_events, cap_rechecks, event_digest,
                    first_candidate, last_candidate, any_range_violation);
    return snn_v08::ERR_OK;
}

struct DispatchResult {
    int error = snn_v08::ERR_OK;
    int status = 0;
    int iterations = 0;
    int route = snn_v08::AUTO;
};

inline DispatchResult dispatch_command(
    int command, int requested_route, int start_mode, int shift_stride,
    int tail_policy, const double* A_cfg, const double* C_cfg,
    const double* G_cfg, const double* cns_cfg, const double* row_scale_cfg,
    const double* b_in, const double* d_in, const double* x0_in,
    std::uint32_t* A_ddr, std::uint32_t* C_ddr, std::uint32_t* Ct_ddr,
    std::uint32_t* G_ddr, long long* x_raw_out,
    unsigned long long* telemetry_out, int n, int m, double k0_f,
    double ctol_f, int n_iters, int projmax, int has_lower, double lower_f,
    int has_upper, double upper_f, double k0_floor_f, int decay_segment,
    const std::uint32_t* blk_len_cfg, const double* blk_lo_cfg,
    const double* blk_hi_cfg, const double* blk_total_cfg, int n_blocks,
    int proj_mode) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances = load_geometry_matrix limit = 1
#pragma HLS ALLOCATION function instances = binary64_to_dt limit = 1
    DispatchResult result;
    result.route = configured_route;
    if (command == snn_v08::CONFIGURE) {
        result.error = configure_geometry(
            cns_cfg, row_scale_cfg, x0_in, n, m, k0_f, ctol_f, n_iters,
            projmax, has_lower, lower_f, has_upper, upper_f,
            k0_floor_f, decay_segment, requested_route, blk_len_cfg,
            blk_lo_cfg, blk_hi_cfg, blk_total_cfg, n_blocks, proj_mode);
        if (result.error == snn_v08::ERR_OK) {
            load_geometry_matrix(A_cfg, A_ddr, nullptr, GEOMETRY_A, 0, n, n,
                                 a_range_violation);
            load_geometry_matrix(C_cfg, C_ddr, Ct_ddr, GEOMETRY_C, 1, m, n,
                                 c_range_violation);
            load_geometry_matrix(G_cfg, G_ddr, nullptr, GEOMETRY_G, 0, m, m,
                                 g_range_violation);
            write_geometry_range_flag();
        }
        result.route = configured_route;
        return result;
    }
    if (command == snn_v08::REFRESH_A) {
        result.error = refresh_a(n, m);
        if (result.error == snn_v08::ERR_OK) {
            load_geometry_matrix(A_cfg, A_ddr, nullptr, GEOMETRY_A, 0, n, n,
                                 a_range_violation);
            write_geometry_range_flag();
        }
        result.route = configured_route;
        return result;
    }
    if (command == snn_v08::SOLVE) {
        if (is_stopped) {
            result.error = snn_v08::ERR_STOPPED;
            result.route = configured_route;
            return result;
        }
        result.error = solve_current(
            b_in, d_in, x0_in, x_raw_out, telemetry_out, start_mode,
            shift_stride, tail_policy);
        result.route = configured_route;
        if (telemetry_out != nullptr) {
            result.status = static_cast<int>(telemetry_out[1]);
            result.iterations = static_cast<int>(telemetry_out[3]);
        }
        return result;
    }
    if (command == snn_v08::STOP) {
        is_stopped = 1;
        result.error = snn_v08::ERR_STOPPED;
        result.route = configured_route;
        return result;
    }
    result.error = snn_v08::ERR_BAD_COMMAND;
    return result;
}

inline void acknowledge_dispatch(volatile std::uint32_t* mb_out,
                                 std::uint32_t sequence,
                                 const DispatchResult& result) {
#pragma HLS INLINE
    write_mailbox(
        mb_out, sequence, static_cast<std::uint32_t>(result.error),
        static_cast<std::uint32_t>(result.status),
        static_cast<std::uint32_t>(result.route),
        static_cast<std::uint32_t>(result.iterations));
}

}  // namespace

extern "C" void snn_qp_v09c(
    const double* A_cfg, const double* C_cfg, const double* G_cfg,
    const double* cns_cfg, const double* row_scale_cfg, const double* b_in,
    const double* d_in, const double* x0_in, std::uint32_t* A_ddr,
    std::uint32_t* C_ddr, std::uint32_t* Ct_ddr, std::uint32_t* G_ddr,
    long long* x_raw_out, unsigned long long* telemetry_out,
    volatile const std::uint32_t* mb_in, volatile std::uint32_t* mb_out,
    int command, int launch_mode, int route_mode, int start_mode,
    int shift_stride, int tail_policy, int n, int m, double k0_f,
    double ctol_f, int n_iters, int projmax, int has_lower, double lower_f,
    int has_upper, double upper_f, double k0_floor_f, int decay_segment,
    const std::uint32_t* blk_len_cfg, const double* blk_lo_cfg,
    const double* blk_hi_cfg, const double* blk_total_cfg, int n_blocks,
    int proj_mode) {
#pragma HLS INTERFACE m_axi port = A_cfg bundle = g0 offset = slave depth = 16384
#pragma HLS INTERFACE m_axi port = C_cfg bundle = g0 offset = slave depth = 16384
#pragma HLS INTERFACE m_axi port = G_cfg bundle = g0 offset = slave depth = 16384
#pragma HLS INTERFACE m_axi port = cns_cfg bundle = g0 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = row_scale_cfg bundle = g0 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = A_ddr bundle = g1 offset = slave depth = 16384
#pragma HLS INTERFACE m_axi port = C_ddr bundle = g1 offset = slave depth = 16384
#pragma HLS INTERFACE m_axi port = Ct_ddr bundle = g1 offset = slave depth = 16384
#pragma HLS INTERFACE m_axi port = G_ddr bundle = g1 offset = slave depth = 16384
#pragma HLS INTERFACE m_axi port = b_in bundle = g2 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = d_in bundle = g2 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = x0_in bundle = g2 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = mb_in bundle = g2 offset = slave depth = 64
#pragma HLS INTERFACE m_axi port = mb_out bundle = g2 offset = slave depth = 64
#pragma HLS INTERFACE m_axi port = x_raw_out bundle = g2 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = telemetry_out bundle = g2 offset = slave depth = 16
#pragma HLS INTERFACE s_axilite port = A_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = C_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = G_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = cns_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = row_scale_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = b_in bundle = c
#pragma HLS INTERFACE s_axilite port = d_in bundle = c
#pragma HLS INTERFACE s_axilite port = x0_in bundle = c
#pragma HLS INTERFACE s_axilite port = A_ddr bundle = c
#pragma HLS INTERFACE s_axilite port = C_ddr bundle = c
#pragma HLS INTERFACE s_axilite port = Ct_ddr bundle = c
#pragma HLS INTERFACE s_axilite port = G_ddr bundle = c
#pragma HLS INTERFACE s_axilite port = x_raw_out bundle = c
#pragma HLS INTERFACE s_axilite port = telemetry_out bundle = c
#pragma HLS INTERFACE s_axilite port = mb_in bundle = c
#pragma HLS INTERFACE s_axilite port = mb_out bundle = c
#pragma HLS INTERFACE s_axilite port = command bundle = c
#pragma HLS INTERFACE s_axilite port = launch_mode bundle = c
#pragma HLS INTERFACE s_axilite port = route_mode bundle = c
#pragma HLS INTERFACE s_axilite port = start_mode bundle = c
#pragma HLS INTERFACE s_axilite port = shift_stride bundle = c
#pragma HLS INTERFACE s_axilite port = tail_policy bundle = c
#pragma HLS INTERFACE s_axilite port = n bundle = c
#pragma HLS INTERFACE s_axilite port = m bundle = c
#pragma HLS INTERFACE s_axilite port = k0_f bundle = c
#pragma HLS INTERFACE s_axilite port = ctol_f bundle = c
#pragma HLS INTERFACE s_axilite port = n_iters bundle = c
#pragma HLS INTERFACE s_axilite port = projmax bundle = c
#pragma HLS INTERFACE s_axilite port = has_lower bundle = c
#pragma HLS INTERFACE s_axilite port = lower_f bundle = c
#pragma HLS INTERFACE s_axilite port = has_upper bundle = c
#pragma HLS INTERFACE s_axilite port = upper_f bundle = c
#pragma HLS INTERFACE s_axilite port = k0_floor_f bundle = c
#pragma HLS INTERFACE s_axilite port = decay_segment bundle = c
#pragma HLS INTERFACE m_axi port = blk_len_cfg bundle = g0 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = blk_lo_cfg bundle = g0 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = blk_hi_cfg bundle = g0 offset = slave depth = 128
#pragma HLS INTERFACE m_axi port = blk_total_cfg bundle = g0 offset = slave depth = 128
#pragma HLS INTERFACE s_axilite port = blk_len_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = blk_lo_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = blk_hi_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = blk_total_cfg bundle = c
#pragma HLS INTERFACE s_axilite port = n_blocks bundle = c
#pragma HLS INTERFACE s_axilite port = proj_mode bundle = c
#pragma HLS INTERFACE s_axilite port = return bundle = c

    // Storage directives for the file-scope resident arrays. The HLS
    // frontend rejects '#pragma HLS' at namespace scope (parse error
    // 'expected unqualified-id'; g++ accepts it, so x86 parity cannot
    // catch this). Inside the top function they bind the globals by
    // name: the v08 kernel places its bind_storage block here too.
#pragma HLS ARRAY_PARTITION variable = resident_A cyclic factor = 4 dim = 1
#pragma HLS ARRAY_PARTITION variable = resident_A cyclic factor = 8 dim = 2
#pragma HLS bind_storage variable = resident_A type = ram_t2p impl = bram
#pragma HLS ARRAY_PARTITION variable = resident_C cyclic factor = 4 dim = 1
#pragma HLS ARRAY_PARTITION variable = resident_C cyclic factor = 8 dim = 2
#pragma HLS bind_storage variable = resident_C type = ram_t2p impl = bram
#pragma HLS ARRAY_PARTITION variable = resident_Ct cyclic factor = 8 dim = 2
#pragma HLS bind_storage variable = resident_Ct type = ram_t2p impl = bram
#pragma HLS ARRAY_PARTITION variable = resident_G cyclic factor = 8 dim = 2
#pragma HLS bind_storage variable = resident_G type = ram_t2p impl = bram
#pragma HLS ARRAY_PARTITION variable = resident_scale cyclic factor = 8 dim = 1
#pragma HLS bind_storage variable = resident_cns type = ram_1p impl = bram
#pragma HLS bind_storage variable = resident_scale type = ram_1p impl = bram
#pragma HLS bind_storage variable = resident_state type = ram_1p impl = bram
#pragma HLS bind_storage variable = resident_lo type = ram_1p impl = bram
#pragma HLS bind_storage variable = resident_hi type = ram_1p impl = bram
#pragma HLS bind_storage variable = block_y type = ram_1p impl = bram
#pragma HLS bind_storage variable = block_out type = ram_1p impl = bram


    clear_outputs(x_raw_out, telemetry_out, n);

    if (launch_mode != snn_v08::PERSISTENT) {
        int effective_command = command;
        int effective_start = start_mode;
        int effective_shift = shift_stride;
        int effective_tail = tail_policy;
        int effective_route = route_mode;
        std::uint32_t sequence = 0;
        if (command == snn_v08::SERVE) {
            if (mb_in != nullptr) {
                sequence = mb_in[snn_v08::MAILBOX_SEQUENCE];
                effective_command =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_COMMAND]);
                effective_start =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_START_MODE]);
                effective_shift =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_SHIFT_STRIDE]);
                effective_tail =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_TAIL_POLICY]);
                const std::uint32_t flags = mb_in[snn_v08::MAILBOX_FLAGS];
                if ((flags & snn_v08::FLAG_ROUTE_MASK) != 0)
                    effective_route =
                        static_cast<int>(flags & snn_v08::FLAG_ROUTE_MASK);
            }
        } else if (mb_in != nullptr) {
            sequence = mb_in[snn_v08::MAILBOX_SEQUENCE];
        }
        DispatchResult result;
        if (effective_command == snn_v08::LITMUS) {
            write_litmus_pattern(x_raw_out, telemetry_out, mb_in, n);
            result.error = snn_v08::ERR_OK;
            result.route = configured_route;
        } else {
            result = dispatch_command(
                effective_command, effective_route, effective_start,
                effective_shift, effective_tail, A_cfg, C_cfg, G_cfg,
                cns_cfg, row_scale_cfg, b_in, d_in, x0_in, A_ddr, C_ddr,
                Ct_ddr, G_ddr, x_raw_out, telemetry_out, n, m, k0_f, ctol_f,
                n_iters, projmax, has_lower, lower_f, has_upper, upper_f, k0_floor_f, decay_segment, blk_len_cfg, blk_lo_cfg,
                    blk_hi_cfg, blk_total_cfg, n_blocks, proj_mode);
        }
        acknowledge_dispatch(mb_out, sequence, result);
        return;
    }

    std::uint32_t seen_sequence = mb_in == nullptr
                                       ? 0
                                       : mb_in[snn_v08::MAILBOX_SEQUENCE];
    if (command != snn_v08::SERVE) {
        DispatchResult result;
        if (command == snn_v08::LITMUS) {
            write_litmus_pattern(x_raw_out, telemetry_out, mb_in, n);
            result.error = snn_v08::ERR_OK;
            result.route = configured_route;
        } else {
            result = dispatch_command(
                command, route_mode, start_mode, shift_stride, tail_policy,
                A_cfg, C_cfg, G_cfg, cns_cfg, row_scale_cfg, b_in, d_in,
                x0_in, A_ddr, C_ddr, Ct_ddr, G_ddr, x_raw_out,
                telemetry_out, n, m, k0_f, ctol_f, n_iters, projmax,
                has_lower, lower_f, has_upper, upper_f, k0_floor_f, decay_segment, blk_len_cfg, blk_lo_cfg,
                    blk_hi_cfg, blk_total_cfg, n_blocks, proj_mode);
        }
        acknowledge_dispatch(mb_out, seen_sequence, result);
        if (command == snn_v08::STOP) return;
    }

persistent_wait:
    volatile unsigned int poll_counter = 0;
    while (!is_stopped) {
        std::uint32_t sequence =
            mb_in == nullptr ? seen_sequence
                             : mb_in[snn_v08::MAILBOX_SEQUENCE];
        if (sequence != seen_sequence) {
#ifndef __SYNTHESIS__
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
            int mailbox_command = snn_v08::SERVE;
            int mailbox_start = start_mode;
            int mailbox_shift = shift_stride;
            int mailbox_tail = tail_policy;
            int mailbox_route = route_mode;
            if (mb_in != nullptr) {
                mailbox_command =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_COMMAND]);
                mailbox_start =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_START_MODE]);
                mailbox_shift =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_SHIFT_STRIDE]);
                mailbox_tail =
                    static_cast<int>(mb_in[snn_v08::MAILBOX_TAIL_POLICY]);
                const std::uint32_t flags = mb_in[snn_v08::MAILBOX_FLAGS];
                if ((flags & snn_v08::FLAG_ROUTE_MASK) != 0)
                    mailbox_route =
                        static_cast<int>(flags & snn_v08::FLAG_ROUTE_MASK);
            }
            DispatchResult result;
            if (mailbox_command == snn_v08::LITMUS) {
                write_litmus_pattern(x_raw_out, telemetry_out, mb_in, n);
                result.error = snn_v08::ERR_OK;
                result.route = configured_route;
            } else {
                result = dispatch_command(
                    mailbox_command, mailbox_route, mailbox_start,
                    mailbox_shift, mailbox_tail, A_cfg, C_cfg, G_cfg,
                    cns_cfg, row_scale_cfg, b_in, d_in, x0_in, A_ddr, C_ddr,
                    Ct_ddr, G_ddr, x_raw_out, telemetry_out, n, m, k0_f,
                    ctol_f, n_iters, projmax, has_lower, lower_f, has_upper,
                    upper_f, k0_floor_f, decay_segment, blk_len_cfg, blk_lo_cfg,
                    blk_hi_cfg, blk_total_cfg, n_blocks, proj_mode);
            }
            acknowledge_dispatch(mb_out, sequence, result);
            seen_sequence = sequence;
            if (mailbox_command == snn_v08::STOP) break;
        }
    poll_wait:
        for (int poll = 0; poll < POLL_CYCLES; ++poll) {
#pragma HLS LOOP_TRIPCOUNT min = 256 max = 256
            poll_counter = static_cast<unsigned int>(poll);
            ap_wait_n(1);
        }
    }
}

#ifndef __SYNTHESIS__
// Native-only probe of the block projector's divider (tests only).
unsigned long long snn_qp_v09c_debug_divide(unsigned long long numerator,
                                            int divisor) {
    return static_cast<unsigned long long>(divide_small(
        static_cast<ap_uint<47>>(numerator), static_cast<ap_uint<4>>(divisor)));
}

int snn_qp_v09c_debug_decay_chain(std::uint32_t* output, int capacity) {
    const int count = debug_k0_level_count < capacity
                          ? debug_k0_level_count
                          : capacity;
    for (int i = 0; i < count; ++i) output[i] = debug_k0_levels[i];
    return debug_k0_level_count;
}
#endif
