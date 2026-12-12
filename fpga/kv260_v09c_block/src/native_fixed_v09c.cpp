// Native fixed-point driver for snn_qp_v09c.
// File magic is MSRP V091. Telemetry word 0 stays the v0.5 magic.
//
// The persistent path deliberately uses the same publication order as the
// host ABI: payload first, mailbox words 1..5 next, and sequence last.

#include "../../kv260_v05/src/msrp_bundle.hpp"
#include "v09_abi.hpp"
#include "v09c_decay.hpp"
#include "v09c_block_bundle.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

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
    int proj_mode);

int snn_qp_v09c_debug_decay_chain(std::uint32_t* output, int capacity);

namespace {

// Block table of the current run; empty (n_blocks = 0) on the row route.
snn_v09c_blocks::BlockTable g_blocks;

// File magic for this driver's raw dump.  Telemetry word 0 is unchanged.
constexpr std::uint64_t OUTPUT_MAGIC = UINT64_C(0x4d53525056303931);
constexpr int MAX_WAIT_MS = 30000;

struct Buffers {
    std::vector<std::uint32_t> a_ddr;
    std::vector<std::uint32_t> c_ddr;
    std::vector<std::uint32_t> ct_ddr;
    std::vector<std::uint32_t> g_ddr;
    std::vector<long long> raw;
    std::array<unsigned long long, snn_v08::TELEMETRY_WORDS> telemetry{};
    std::array<std::uint32_t, snn_v08::MAILBOX_WORDS> mb_in{};
    std::array<std::uint32_t, snn_v08::MAILBOX_WORDS> mb_out{};
};

void allocate_buffers(const msrp_v05::Problem& q, Buffers& b) {
    b.a_ddr.resize(static_cast<std::size_t>(q.n) * q.n);
    b.c_ddr.resize(static_cast<std::size_t>(q.m) * q.n);
    b.ct_ddr.resize(static_cast<std::size_t>(q.m) * q.n);
    b.g_ddr.resize(static_cast<std::size_t>(q.m) * q.m);
    b.raw.assign(static_cast<std::size_t>(q.n), 0);
    b.mb_in.fill(0);
    b.mb_out.fill(0);
}

void call_kernel(const msrp_v05::Problem& q, Buffers& b, int command,
                 int launch, int route, int start, int shift, int tail,
                 double k0_floor, int decay_segment) {
    snn_qp_v09c(
        q.A.data(), q.C.data(), q.G.data(), q.c_norms_sq.data(),
        q.row_scale.data(), q.b.data(), q.d.data(), q.x0.data(),
        b.a_ddr.data(), b.c_ddr.data(), b.ct_ddr.data(), b.g_ddr.data(),
        b.raw.data(), b.telemetry.data(), b.mb_in.data(), b.mb_out.data(),
        command, launch, route, start, shift, tail, q.n, q.m, q.k0,
        q.constraint_tol, q.iterations, q.projection_cap,
        q.has_lower ? 1 : 0, q.lower, q.has_upper ? 1 : 0, q.upper,
        k0_floor, decay_segment,
        g_blocks.n_blocks ? g_blocks.words.data() : nullptr,
        g_blocks.n_blocks ? g_blocks.lo.data() : nullptr,
        g_blocks.n_blocks ? g_blocks.hi.data() : nullptr,
        g_blocks.n_blocks ? g_blocks.total.data() : nullptr,
        g_blocks.n_blocks,
        g_blocks.n_blocks ? snn_v08::PROJ_BLOCKS : snn_v08::PROJ_ROWS);
}

void wait_done(const Buffers& b, std::uint32_t sequence) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(MAX_WAIT_MS);
    const volatile std::uint32_t* done = b.mb_out.data();
    while (done[snn_v08::OUT_DONE_SEQUENCE] != sequence) {
        if (std::chrono::steady_clock::now() >= deadline) {
            std::fprintf(stderr, "persistent kernel timed out at sequence %u\n",
                         sequence);
            std::exit(3);
        }
        std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

void publish(Buffers& b, std::uint32_t sequence, int command, int start,
             int shift, int tail, int route = snn_v08::AUTO) {
    // The arrays are ordinary host memory in native emulation.  Fences retain
    // the release/acquire ordering used by the XRT BO implementation.
    b.mb_in[snn_v08::MAILBOX_COMMAND] =
        static_cast<std::uint32_t>(command);
    b.mb_in[snn_v08::MAILBOX_START_MODE] = static_cast<std::uint32_t>(start);
    b.mb_in[snn_v08::MAILBOX_SHIFT_STRIDE] = static_cast<std::uint32_t>(shift);
    b.mb_in[snn_v08::MAILBOX_TAIL_POLICY] = static_cast<std::uint32_t>(tail);
    b.mb_in[snn_v08::MAILBOX_FLAGS] =
        route == snn_v08::AUTO ? 0U : static_cast<std::uint32_t>(route);
    std::atomic_thread_fence(std::memory_order_release);
    b.mb_in[snn_v08::MAILBOX_SEQUENCE] = sequence;
}

int parse_route(const char* text) {
    if (std::strcmp(text, "auto") == 0) return snn_v08::AUTO;
    if (std::strcmp(text, "full") == 0) return snn_v08::FORCE_FULL;
    if (std::strcmp(text, "cg") == 0) return snn_v08::FORCE_CG;
    if (std::strcmp(text, "stream") == 0) return snn_v08::FORCE_STREAM;
    std::fprintf(stderr, "invalid route: %s\n", text);
    std::exit(2);
}

void write_output(const char* path, const msrp_v05::Problem& q,
                  const Buffers& b) {
    std::FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::perror(path);
        std::exit(2);
    }
    const std::uint64_t magic = OUTPUT_MAGIC;
    const std::uint32_t header[3] = {1U, static_cast<std::uint32_t>(q.n),
                                     snn_v08::MAILBOX_WORDS};
    std::fwrite(&magic, sizeof(magic), 1, f);
    std::fwrite(header, sizeof(header[0]), 3, f);
    std::fwrite(b.raw.data(), sizeof(b.raw[0]), b.raw.size(), f);
    std::fwrite(b.telemetry.data(), sizeof(b.telemetry[0]), b.telemetry.size(),
                f);
    std::fwrite(b.mb_out.data(), sizeof(b.mb_out[0]), b.mb_out.size(), f);
    std::fclose(f);
}

msrp_v05::Problem generated_problem(int n, int m) {
    msrp_v05::Problem q;
    q.n = n;
    q.m = m;
    q.iterations = 3;
    q.projection_cap = 16;
    q.k0 = 0.05;
    q.constraint_tol = 1e-6;
    q.has_lower = true;
    q.lower = -1.0;
    q.has_upper = true;
    q.upper = 1.0;
    q.A.assign(static_cast<std::size_t>(n) * n, 0.0);
    q.C.assign(static_cast<std::size_t>(m) * n, 0.0);
    q.G.assign(static_cast<std::size_t>(m) * m, 0.0);
    q.b.assign(n, 0.0);
    q.d.assign(m, 0.0);
    q.c_norms_sq.assign(m, 0.0);
    q.row_scale.assign(m, 1.0);
    q.x0.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        q.A[static_cast<std::size_t>(i) * n + i] = 1.0;
        q.b[i] = (i & 1) ? -0.1 : 0.1;
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j)
            q.C[static_cast<std::size_t>(i) * n + j] =
                ((i + j) & 1) ? -0.05 : 0.05;
        q.d[i] = -0.2;
        q.c_norms_sq[i] = 0.05 * 0.05 * n;
        for (int j = 0; j < m; ++j)
            q.G[static_cast<std::size_t>(i) * m + j] =
                (i == j) ? q.c_norms_sq[i] : 0.0;
    }
    return q;
}

int check_decay_chain(const msrp_v05::Problem& q, double floor, int segment,
                      int& executed_levels) {
    if (floor == 0.0) {
        executed_levels = 1;
        return 0;
    }
    const std::uint32_t start = snn_v09c_decay::quantize_positive(q.k0);
    const std::uint32_t floor_raw = snn_v09c_decay::quantize_positive(floor);
    std::vector<std::uint32_t> expected;
    std::uint64_t level = start;
    while (2ULL * level > 3ULL * floor_raw) {
        expected.push_back(static_cast<std::uint32_t>(level));
        level /= 2ULL;
    }
    expected.push_back(floor_raw);

    std::uint32_t actual[64] = {};
    const int actual_count = snn_qp_v09c_debug_decay_chain(actual, 64);
    executed_levels = actual_count;
    bool match = actual_count == static_cast<int>(expected.size()) &&
                 snn_v09c_decay::level_count(start, floor_raw) ==
                     static_cast<int>(expected.size()) &&
                 snn_v09c_decay::final_level(start, floor_raw, segment,
                                            q.iterations) == floor_raw;
    if (match) {
        for (int i = 0; i < actual_count; ++i) {
            if (actual[i] != expected[static_cast<std::size_t>(i)]) {
                match = false;
                break;
            }
        }
    }
    std::printf("DECAY_CHAIN expected=[");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (i) std::printf(",");
        std::printf("%u", expected[i]);
    }
    std::printf("] actual=[");
    for (int i = 0; i < actual_count && i < 64; ++i) {
        if (i) std::printf(",");
        std::printf("%u", actual[i]);
    }
    std::printf("] match=%s\n", match ? "true" : "false");
    return match ? 0 : 1;
}

int run(const msrp_v05::Problem& q, const char* output, bool persistent,
        int route, double k0_floor, int decay_segment) {
    Buffers buffers;
    allocate_buffers(q, buffers);
    std::uint32_t sequence = 1;
    int error = 0;
    // A rejected CONFIGURE ends the run with its own error code. Without this
    // the following SOLVE would overwrite the mailbox with
    // ERR_NOT_CONFIGURED (4) and hide the configure error (for example
    // ERR_BAD_BLOCKS, 8).
    int configure_error = 0;
    if (!persistent) {
        buffers.mb_in[snn_v08::MAILBOX_SEQUENCE] = sequence;
        call_kernel(q, buffers, snn_v08::CONFIGURE, snn_v08::ONESHOT,
                    route, snn_v08::HOST_X0, 0, snn_v08::HOLD_TAIL,
                    k0_floor, decay_segment);
        error = static_cast<int>(buffers.mb_out[snn_v08::OUT_ERROR_CODE]);
        configure_error = error;
        if (configure_error == snn_v08::ERR_OK) {
            ++sequence;
            buffers.mb_in[snn_v08::MAILBOX_SEQUENCE] = sequence;
            call_kernel(q, buffers, snn_v08::SOLVE, snn_v08::ONESHOT,
                        route, snn_v08::HOST_X0, 0, snn_v08::HOLD_TAIL,
                        k0_floor, decay_segment);
            error = static_cast<int>(buffers.mb_out[snn_v08::OUT_ERROR_CODE]);
        }
    } else {
        publish(buffers, sequence, snn_v08::CONFIGURE, snn_v08::HOST_X0, 0,
                snn_v08::HOLD_TAIL, route);
        std::thread worker([&]() {
            call_kernel(q, buffers, snn_v08::CONFIGURE, snn_v08::PERSISTENT,
                        route, snn_v08::HOST_X0, 0, snn_v08::HOLD_TAIL,
                        k0_floor, decay_segment);
        });
        wait_done(buffers, sequence);
        error = static_cast<int>(buffers.mb_out[snn_v08::OUT_ERROR_CODE]);
        configure_error = error;
        if (configure_error == snn_v08::ERR_OK) {
            ++sequence;
            publish(buffers, sequence, snn_v08::SOLVE, snn_v08::HOST_X0, 0,
                    snn_v08::HOLD_TAIL, route);
            wait_done(buffers, sequence);
            error = static_cast<int>(buffers.mb_out[snn_v08::OUT_ERROR_CODE]);
        }
        ++sequence;
        publish(buffers, sequence, snn_v08::STOP, snn_v08::HOST_X0, 0,
                snn_v08::HOLD_TAIL);
        wait_done(buffers, sequence);
        worker.join();
    }

    write_output(output, q, buffers);
    int executed_levels = 1;
    const int chain_error =
        check_decay_chain(q, k0_floor, decay_segment, executed_levels);
    std::printf(
        "{\"schema\":\"msrp-v09c-native-fixed-v1\",\"n\":%d,\"m\":%d,"
        "\"persistent\":%s,\"error\":%u,\"status\":%llu,"
        "\"iterations\":%llu,\"route\":%u,\"k0_floor\":%.17g,"
        "\"decay_segment\":%d,\"decay_levels\":%d,"
        "\"decay_chain_match\":%s,\"proj_mode\":%d,\"n_blocks\":%d,"
        "\"configure_error\":%d}\n",
        q.n, q.m, persistent ? "true" : "false", error,
        static_cast<unsigned long long>(buffers.telemetry[1]),
        static_cast<unsigned long long>(buffers.telemetry[3]),
        static_cast<unsigned>(buffers.mb_out[snn_v08::OUT_SELECTED_ROUTE]),
        k0_floor, decay_segment, executed_levels,
        chain_error == 0 ? "true" : "false",
        g_blocks.n_blocks ? snn_v08::PROJ_BLOCKS : snn_v08::PROJ_ROWS,
        g_blocks.n_blocks, configure_error);
    return error == snn_v08::ERR_OK && chain_error == 0 ? 0 : 3;
}

double parse_floor(const char* text) {
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0') {
        std::fprintf(stderr, "invalid k0 floor: %s\n", text);
        std::exit(2);
    }
    return value;
}

int parse_segment(const char* text) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < -2147483647L ||
        value > 2147483647L) {
        std::fprintf(stderr, "invalid decay segment: %s\n", text);
        std::exit(2);
    }
    return static_cast<int>(value);
}

int effective_segment(const msrp_v05::Problem& q, double floor, int segment,
                      bool explicit_segment) {
    if (floor == 0.0) return 0;
    if (explicit_segment) return segment;
    const std::uint32_t start = snn_v09c_decay::quantize_positive(q.k0);
    const std::uint32_t floor_raw = snn_v09c_decay::quantize_positive(floor);
    if (floor_raw == 0 || floor_raw >= start) return 0;
    return q.iterations / snn_v09c_decay::level_count(start, floor_raw);
}

}  // namespace

int main(int argc, char** argv) {
    bool persistent = false;
    int route = snn_v08::AUTO;
    double k0_floor = 0.0;
    int decay_segment = 0;
    bool explicit_segment = false;
    const bool generate = argc >= 2 && std::strcmp(argv[1], "--generate") == 0;
    const int first_option = generate ? 5 : 3;
    if ((generate && argc < 5) || (!generate && argc < 3)) {
        std::fprintf(stderr,
                     "usage: %s [--generate N M] problem.bin output.bin "
                     "[--persistent] [--route auto|full|cg|stream] "
                     "[--k0-floor F] [--decay-segment N]\n",
                     argv[0]);
        return 2;
    }
    for (int i = first_option; i < argc; ++i) {
        if (std::strcmp(argv[i], "--persistent") == 0) {
            persistent = true;
        } else if (std::strcmp(argv[i], "--route") == 0 && i + 1 < argc) {
            route = parse_route(argv[++i]);
        } else if (std::strcmp(argv[i], "--k0-floor") == 0 && i + 1 < argc) {
            k0_floor = parse_floor(argv[++i]);
        } else if (std::strcmp(argv[i], "--decay-segment") == 0 && i + 1 < argc) {
            decay_segment = parse_segment(argv[++i]);
            explicit_segment = true;
        } else {
            std::fprintf(stderr, "invalid option: %s\n", argv[i]);
            return 2;
        }
    }
    if (generate) {
        const int n = std::atoi(argv[2]);
        const int m = std::atoi(argv[3]);
        if (n < 1 || n > 128 || m < 1 || m > 128) {
            std::fprintf(stderr,
                         "generated dimensions must be within 1..128\n");
            return 2;
        }
        const auto q = generated_problem(n, m);
        decay_segment = effective_segment(q, k0_floor, decay_segment,
                                          explicit_segment);
        return run(q, argv[4], persistent, route, k0_floor, decay_segment);
    }
    msrp_v05::Problem q;
    if (snn_v09c_blocks::is_block_bundle(argv[1]))
        snn_v09c_blocks::load_block_bundle(argv[1], 128, q, g_blocks);
    else
        q = msrp_v05::load_problem(argv[1], false, 128, 128);
    decay_segment = effective_segment(q, k0_floor, decay_segment,
                                      explicit_segment);
    return run(q, argv[2], persistent, route, k0_floor, decay_segment);
}
