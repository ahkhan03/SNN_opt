// Generic XRT 2.13 host for the v09c resident kernel.
//
// The board path uses one input BO (mailbox, b, d, x0) and one output BO
// (mailbox, raw state, telemetry).  Geometry configure inputs and the four
// fixed-point backing images remain separate BOs.  When XRT is unavailable,
// the same control path is built against v09c_xrt_mock.hpp so mailbox ordering,
// offsets, JSON, and the litmus procedure can be checked on a workstation.

#include "v09_abi.hpp"
#include "v09c_decay.hpp"
#include "v09c_host_protocol.hpp"
#include "v09c_block_bundle.hpp"
#include "v09c_xrt_compat.hpp"

#include "msrp_bundle.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <exception>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <time.h>
#include <utility>
#include <vector>

#if defined(V09C_MOCK_NATIVE_HOOK)
// The gate-3 workstation build can link the v09c native kernel while retaining
// the XRT-shaped BO facade.  The hook is deliberately compile-time only: a
// normal mock build keeps its tiny deterministic record, while the stress
// build gets an independent fixed-point execution path without changing the
// board ABI.
extern void v09c_mock_native_invoke(
    const msrp_v05::Problem* problem, const double* b_in, const double* d_in,
    const double* x0_in, std::uint32_t* a_ddr, std::uint32_t* c_ddr,
    std::uint32_t* ct_ddr, std::uint32_t* g_ddr, long long* raw_out,
    unsigned long long* telemetry_out, std::uint32_t* mb_in,
    std::uint32_t* mb_out, int command, double k0_floor, int decay_segment);
#endif

namespace {

constexpr std::uint64_t FIXED_SCALE = UINT64_C(1) << 24;
constexpr std::uint64_t LITMUS_RAW0 = UINT64_C(0x13579bdf00000000);
constexpr std::uint64_t LITMUS_META0 = UINT64_C(0xa5a5000000000000);
constexpr std::uint32_t LITMUS_INPUT = UINT32_C(0xdecafbad);
constexpr int WAIT_TIMEOUT_MS = 30000;
constexpr int STOP_TIMEOUT_MS = 30000;

// A signal handler may only publish a flag.  The owning session notices the
// flag in its mailbox wait and then performs the ordinary STOP handshake from
// process context, where XRT calls are legal.
volatile std::sig_atomic_t g_signal_number = 0;

void v09c_signal_handler(int signal_number) {
    g_signal_number = signal_number;
}

bool signal_requested() { return g_signal_number != 0; }

class SignalGuard {
  public:
    SignalGuard()
        : old_int_(std::signal(SIGINT, v09c_signal_handler)),
          old_term_(std::signal(SIGTERM, v09c_signal_handler)) {}

    ~SignalGuard() {
        std::signal(SIGINT, old_int_);
        std::signal(SIGTERM, old_term_);
    }

    SignalGuard(const SignalGuard&) = delete;
    SignalGuard& operator=(const SignalGuard&) = delete;

  private:
    using Handler = void (*)(int);
    Handler old_int_;
    Handler old_term_;
};

struct Options {
    std::string xclbin;
    std::string problem;
    std::string output;
    std::string json_out;
    int warmups = 0;
    int repetitions = 1;
    int route = snn_v08::AUTO;
    int start = snn_v08::HOST_X0;
    int shift = 0;
    int tail = snn_v08::HOLD_TAIL;
    double k0_floor = 0.0;
    int decay_segment = 0;
    int decay_levels = 1;
    double final_k0 = 0.0;
    std::uint32_t start_quanta = 0;
    std::uint32_t floor_quanta = 0;
    double start_effective = 0.0;
    double floor_effective = 0.0;
    std::vector<std::uint32_t> decay_chain_quanta;
    bool decay_segment_explicit = false;
    bool persistent = true;
    bool litmus = false;
    bool force_mock = false;
    enum class PollSync { Always, Never };
    enum class Poll { Spin, Yield, SleepUs };
    PollSync poll_sync = PollSync::Always;
    Poll poll = Poll::Yield;
    unsigned int poll_sleep_us = 0;
    // Mailbox sequence numbers are deliberately uint32_t.  Keeping the
    // initial value configurable lets the stress harness cross UINT32_MAX in
    // a handful of commands instead of requiring a four-billion-command run.
    std::uint32_t sequence_seed = 1;
};

[[noreturn]] void usage(const char* program, int status) {
    std::FILE* stream = status == 0 ? stdout : stderr;
    std::fprintf(
        stream,
        "usage: %s <kernel.xclbin> <problem.bin> <fixed-output.bin> "
        "[--one-shot|--persistent] [--warmups N] [--reps N] "
        "[--route auto|full|cg|stream] [--start host_x0|resident_warm|cold_zero] "
        "[--shift S] [--tail hold|repeat] [--k0-floor F] [--decay-segment N] "
        "[--litmus] [--mock] [--poll-sync always|never] [--poll spin|yield|sleep-us=N] "
        "[--sequence-seed UINT32] "
        "[--json-out PATH]\n"
        "k0 floor is an absolute step. A positive floor must quantize to at "
        "least 128 quanta, lie below the start, and sit outside the "
        "near-floor band (2*start quanta <= 3*floor quanta). An omitted "
        "segment defaults to iterations / levels.\n",
        program);
    std::exit(status);
}

int parse_integer(const char* text, const char* label, bool allow_zero) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' ||
        (allow_zero ? value < 0 : value <= 0) || value > 100000000L) {
        std::fprintf(stderr, "invalid %s: %s\n", label, text);
        std::exit(2);
    }
    return static_cast<int>(value);
}

int parse_signed_integer(const char* text, const char* label) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < -100000000L ||
        value > 100000000L) {
        std::fprintf(stderr, "invalid %s: %s\n", label, text);
        std::exit(2);
    }
    return static_cast<int>(value);
}

double parse_double(const char* text, const char* label) {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0') {
        std::fprintf(stderr, "invalid %s: %s\n", label, text);
        std::exit(2);
    }
    return value;
}

int parse_route(const char* text) {
    const std::string value(text);
    if (value == "auto") return snn_v08::AUTO;
    if (value == "full") return snn_v08::FORCE_FULL;
    if (value == "cg") return snn_v08::FORCE_CG;
    if (value == "stream") return snn_v08::FORCE_STREAM;
    std::fprintf(stderr, "invalid route: %s\n", text);
    std::exit(2);
}

int parse_start(const char* text) {
    const std::string value(text);
    if (value == "host_x0" || value == "host") return snn_v08::HOST_X0;
    if (value == "resident_warm" || value == "warm")
        return snn_v08::RESIDENT_WARM;
    if (value == "cold_zero" || value == "cold") return snn_v08::COLD_ZERO;
    std::fprintf(stderr, "invalid start mode: %s\n", text);
    std::exit(2);
}

int parse_tail(const char* text) {
    const std::string value(text);
    if (value == "hold" || value == "hold_tail") return snn_v08::HOLD_TAIL;
    if (value == "repeat" || value == "repeat_last")
        return snn_v08::REPEAT_LAST;
    std::fprintf(stderr, "invalid tail policy: %s\n", text);
    std::exit(2);
}

Options::PollSync parse_poll_sync(const char* text) {
    const std::string value(text);
    if (value == "always") return Options::PollSync::Always;
    if (value == "never") return Options::PollSync::Never;
    std::fprintf(stderr, "invalid poll-sync policy: %s\n", text);
    std::exit(2);
}

Options::Poll parse_poll(const char* text, unsigned int& sleep_us) {
    const std::string value(text);
    if (value == "spin") return Options::Poll::Spin;
    if (value == "yield") return Options::Poll::Yield;
    constexpr const char* PREFIX = "sleep-us=";
    if (value.rfind(PREFIX, 0) == 0 && value.size() > std::strlen(PREFIX)) {
        sleep_us = static_cast<unsigned int>(parse_integer(
            value.c_str() + std::strlen(PREFIX), "poll sleep microseconds",
            true));
        return Options::Poll::SleepUs;
    }
    std::fprintf(stderr, "invalid poll policy: %s\n", text);
    std::exit(2);
}

std::uint32_t parse_u32(const char* text, const char* label) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' ||
        value > static_cast<unsigned long long>(UINT32_MAX)) {
        std::fprintf(stderr, "invalid %s: %s\n", label, text);
        std::exit(2);
    }
    return static_cast<std::uint32_t>(value);
}

const char* poll_sync_name(Options::PollSync policy) {
    return policy == Options::PollSync::Always ? "always" : "never";
}

std::string poll_name(Options::Poll policy, unsigned int sleep_us) {
    if (policy == Options::Poll::Spin) return "spin";
    if (policy == Options::Poll::Yield) return "yield";
    return std::string("sleep-us=") + std::to_string(sleep_us);
}

std::string poll_name(const Options& options) {
    return poll_name(options.poll, options.poll_sleep_us);
}

#ifndef V09C_HOST_NO_MAIN
Options parse_options(int argc, char** argv) {
    if (argc < 4) usage(argv[0], 2);
    Options options;
    options.xclbin = argv[1];
    options.problem = argv[2];
    options.output = argv[3];
    for (int i = 4; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--one-shot") {
            options.persistent = false;
        } else if (arg == "--persistent") {
            options.persistent = true;
        } else if (arg == "--warmups" && i + 1 < argc) {
            options.warmups = parse_integer(argv[++i], "warmup count", true);
        } else if (arg == "--reps" && i + 1 < argc) {
            options.repetitions = parse_integer(argv[++i], "repetition count", false);
        } else if (arg == "--route" && i + 1 < argc) {
            options.route = parse_route(argv[++i]);
        } else if (arg == "--start" && i + 1 < argc) {
            options.start = parse_start(argv[++i]);
        } else if (arg == "--shift" && i + 1 < argc) {
            options.shift = parse_integer(argv[++i], "shift stride", true);
        } else if (arg == "--tail" && i + 1 < argc) {
            options.tail = parse_tail(argv[++i]);
        } else if (arg == "--k0-floor" && i + 1 < argc) {
            options.k0_floor = parse_double(argv[++i], "k0 floor");
        } else if (arg == "--decay-segment" && i + 1 < argc) {
            options.decay_segment = parse_signed_integer(argv[++i], "decay segment");
            options.decay_segment_explicit = true;
        } else if (arg == "--poll-sync" && i + 1 < argc) {
            options.poll_sync = parse_poll_sync(argv[++i]);
        } else if (arg == "--poll" && i + 1 < argc) {
            options.poll = parse_poll(argv[++i], options.poll_sleep_us);
        } else if (arg == "--sequence-seed" && i + 1 < argc) {
            options.sequence_seed = parse_u32(argv[++i], "sequence seed");
        } else if (arg == "--litmus") {
            options.litmus = true;
        } else if (arg == "--mock") {
            options.force_mock = true;
        } else if (arg == "--json-out" && i + 1 < argc) {
            options.json_out = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0], 0);
        } else {
            std::fprintf(stderr, "unrecognized or incomplete argument: %s\n",
                         arg.c_str());
            usage(argv[0], 2);
        }
    }
    return options;
}
#endif  // V09C_HOST_NO_MAIN

void configure_decay(Options& options, const msrp_v05::Problem& q) {
    const double floor = options.k0_floor;
    if (!std::isfinite(floor) || floor < 0.0 || !(floor < q.k0)) {
        std::fprintf(stderr, "invalid k0 floor %.17g for start %.17g\n",
                     floor, q.k0);
        std::exit(2);
    }
    const double scale = static_cast<double>(FIXED_SCALE);
    const std::uint32_t start = snn_v09c_decay::quantize_positive(q.k0);
    const std::uint32_t floor_raw = snn_v09c_decay::quantize_positive(floor);
    options.start_quanta = start;
    options.start_effective = static_cast<double>(start) / scale;
    options.decay_chain_quanta.clear();
    options.final_k0 = options.start_effective;
    if (floor == 0.0) {
        options.floor_quanta = 0;
        options.floor_effective = 0.0;
        options.decay_segment = 0;
        options.decay_levels = 1;
        return;
    }
    options.floor_quanta = floor_raw;
    options.floor_effective = static_cast<double>(floor_raw) / scale;
    if (floor_raw < snn_v09c_decay::MIN_FLOOR_QUANTA || floor_raw >= start) {
        std::fprintf(stderr,
                     "k0 floor must quantize to at least 128 quanta below the start\n");
        std::exit(2);
    }
    // level_count drops the start level when 2*start <= 3*floor, but the
    // kernel still executes that start and then the floor. Refuse the band.
    if ((static_cast<std::uint64_t>(start) << 1) <=
        3ULL * static_cast<std::uint64_t>(floor_raw)) {
        std::fprintf(stderr,
                     "k0 floor is in the near-floor band (2*start <= 3*floor); "
                     "level_count under-counts the executed chain\n");
        std::exit(2);
    }
    // next_level is the step the kernel takes. Outside the band the chain
    // length equals level_count. A halving that lands in (floor, 1.5*floor]
    // becomes the floor and is not its own level.
    std::vector<std::uint32_t> chain;
    chain.push_back(start);
    std::uint32_t level = start;
    while (level > floor_raw) {
        const std::uint32_t nxt = snn_v09c_decay::next_level(level, floor_raw);
        if (nxt == level) break;
        chain.push_back(nxt);
        level = nxt;
    }
    const int counted = snn_v09c_decay::level_count(start, floor_raw);
    // Outside the refused near-floor band the chain length and the counted
    // levels are the same number. A disagreement is an internal error.
    if (static_cast<int>(chain.size()) != counted) {
        std::fprintf(stderr,
                     "decay chain length %zu disagrees with level_count %d\n",
                     chain.size(), counted);
        std::exit(3);
    }
    options.decay_chain_quanta = std::move(chain);
    options.decay_levels = counted;
    if (!options.decay_segment_explicit)
        options.decay_segment = q.iterations / options.decay_levels;
    if (options.decay_segment < 1 ||
        static_cast<long long>(options.decay_segment) * options.decay_levels >
            q.iterations) {
        std::fprintf(stderr,
                     "decay segment %d cannot cover %d levels within %d iterations\n",
                     options.decay_segment, options.decay_levels, q.iterations);
        std::exit(2);
    }
    options.final_k0 = static_cast<double>(snn_v09c_decay::final_level(
                           start, floor_raw, options.decay_segment,
                           q.iterations)) /
                       scale;
}

std::uint64_t monotonic_raw_ns() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    timespec stamp{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &stamp) != 0) {
        std::perror("clock_gettime(CLOCK_MONOTONIC_RAW)");
        // Keep cleanup paths unwindable if the clock is temporarily
        // unavailable.  The fallback is only a last-resort diagnostic clock;
        // normal board measurements always use CLOCK_MONOTONIC_RAW.
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    }
    const std::uint64_t result = static_cast<std::uint64_t>(stamp.tv_sec) *
                                     UINT64_C(1000000000) +
                                 static_cast<std::uint64_t>(stamp.tv_nsec);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return result;
}

std::uint64_t clock_resolution_ns() {
    timespec stamp{};
    if (clock_getres(CLOCK_MONOTONIC_RAW, &stamp) != 0) {
        std::perror("clock_getres(CLOCK_MONOTONIC_RAW)");
        return 0;
    }
    return static_cast<std::uint64_t>(stamp.tv_sec) * UINT64_C(1000000000) +
           static_cast<std::uint64_t>(stamp.tv_nsec);
}

template <typename Bo, typename Direction>
auto sync_bo_impl(Bo& buffer, Direction direction, std::size_t bytes,
                  std::size_t offset, int)
    -> decltype(buffer.sync(direction, bytes, offset), void()) {
    buffer.sync(direction, bytes, offset);
}

template <typename Bo, typename Direction>
auto sync_bo_impl(Bo& buffer, Direction direction, std::size_t, std::size_t,
                  long) -> decltype(buffer.sync(direction), void()) {
    buffer.sync(direction);
}

template <typename Bo, typename Direction>
void sync_bo(Bo& buffer, Direction direction, std::size_t bytes,
             std::size_t offset) {
    // The block route has m = 0, so the row-route geometry is empty; there
    // is nothing to move and a zero-byte sync is not issued.
    if (bytes == 0) return;
    sync_bo_impl(buffer, direction, bytes, offset, 0);
}

void append_u64_array(std::ostringstream& json,
                      const std::vector<std::uint64_t>& values) {
    json << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) json << ',';
        json << values[i];
    }
    json << ']';
}

void append_i64_array(std::ostringstream& json,
                      const std::vector<std::int64_t>& values) {
    json << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) json << ',';
        json << values[i];
    }
    json << ']';
}

void append_double_array(std::ostringstream& json,
                         const std::vector<double>& values) {
    json << '[' << std::setprecision(17);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) json << ',';
        json << values[i];
    }
    json << ']';
}

void append_u32_array(std::ostringstream& json,
                      const std::vector<std::uint32_t>& values) {
    json << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) json << ',';
        json << values[i];
    }
    json << ']';
}

void append_quanta_as_doubles(std::ostringstream& json,
                              const std::vector<std::uint32_t>& quanta) {
    if (quanta.empty()) {
        json << "[]";
        return;
    }
    const double scale = static_cast<double>(FIXED_SCALE);
    json << '[';
    for (std::size_t i = 0; i < quanta.size(); ++i) {
        if (i) json << ',';
        json << static_cast<double>(quanta[i]) / scale;
    }
    json << ']';
}

const char* route_name(int route) {
    if (route == snn_v08::FORCE_FULL) return "FULL";
    if (route == snn_v08::FORCE_CG) return "CG";
    if (route == snn_v08::FORCE_STREAM) return "STREAM";
    return "AUTO";
}

const char* start_name(int start) {
    if (start == snn_v08::RESIDENT_WARM) return "RESIDENT_WARM";
    if (start == snn_v08::COLD_ZERO) return "COLD_ZERO";
    return "HOST_X0";
}

std::size_t padded_matrix_row(int columns) {
    const std::size_t width = columns < 0 ? 0U : static_cast<std::size_t>(columns);
    return ((width + 7U) / 8U) * 8U;
}

bool host_route_fits(const msrp_v05::Problem& q, int route) {
    if (q.n < 1 || q.m < 1 || q.n > 1024 || q.m > 1024) return false;
    const std::size_t pn = padded_matrix_row(q.n);
    const std::size_t pm = padded_matrix_row(q.m);
    const std::size_t full = static_cast<std::size_t>(q.n) * pn +
                             static_cast<std::size_t>(q.m) * pn +
                             static_cast<std::size_t>(q.n) * pm +
                             static_cast<std::size_t>(q.m) * pm;
    const std::size_t cg = static_cast<std::size_t>(q.m) * pn +
                           static_cast<std::size_t>(q.n) * pm +
                           static_cast<std::size_t>(q.m) * pm;
    const bool bram = 16U * static_cast<std::size_t>(q.n + q.m) + 4096U <=
                      129024U;
    if (!bram) return false;
    if (route == snn_v08::FORCE_FULL)
        return full <= 440000U && (q.n != q.m || q.n <= 320);
    if (route == snn_v08::FORCE_CG)
        return cg <= 440000U && (q.n != q.m || q.n <= 372);
    return route == snn_v08::FORCE_STREAM;
}

int host_selected_route(const msrp_v05::Problem& q, int requested) {
    if (requested == snn_v08::AUTO) {
        for (int candidate = snn_v08::FORCE_FULL;
             candidate <= snn_v08::FORCE_STREAM; ++candidate)
            if (host_route_fits(q, candidate)) return candidate;
        return snn_v08::AUTO;
    }
    return host_route_fits(q, requested) ? requested : snn_v08::AUTO;
}

struct TimingRecord {
    std::uint64_t payload_write_ns = 0;
    std::uint64_t sync_to_device_ns = 0;
    std::uint64_t mailbox_publish_ns = 0;
    std::uint64_t mailbox_wait_ns = 0;
    std::uint64_t doorbell_to_done_ns = 0;
    std::uint64_t kernel_ns = 0;
    std::uint64_t output_sync_read_ns = 0;
    std::uint64_t complete_ns = 0;
    std::uint32_t sequence = 0;
};

struct ResultRecord {
    std::vector<std::int64_t> raw;
    std::array<std::uint64_t, snn_v08::TELEMETRY_WORDS> telemetry{};
    std::array<std::uint32_t, snn_v08::MAILBOX_WORDS> mailbox{};
};

class V09bSession {
  public:
    explicit V09bSession(const Options& options, const msrp_v05::Problem& problem,
                         const snn_v09c_blocks::BlockTable& blocks = {})
        : options_(options), q_(problem), blocks_(blocks), input_layout_(snn_v09c_host::input_layout(
                                      problem.n, problem.m)),
          output_layout_(snn_v09c_host::output_layout(problem.n)),
          device_(0), uuid_(device_.load_xclbin(options.xclbin.c_str())),
          kernel_(device_, uuid_, "snn_qp_v09c") {
        // All pointers in each group share the same HLS m_axi bundle.  The
        // group selected from the first pointer therefore places the whole
        // packed BO on the intended memory bank.
        input_bo_ = std::make_unique<xrt::bo>(
            device_, input_layout_.bytes, kernel_.group_id(5));
        output_bo_ = std::make_unique<xrt::bo>(
            device_, output_layout_.bytes, kernel_.group_id(12));
        a_cfg_bo_ = make_bo(0, q_.A.size() * sizeof(double));
        c_cfg_bo_ = make_bo(1, q_.C.size() * sizeof(double));
        g_cfg_bo_ = make_bo(2, q_.G.size() * sizeof(double));
        cns_cfg_bo_ = make_bo(3, q_.c_norms_sq.size() * sizeof(double));
        scale_cfg_bo_ = make_bo(4, q_.row_scale.size() * sizeof(double));
        a_ddr_bo_ = make_bo(8, snn_v09c_host::matrix_image_bytes(q_.n, q_.n));
        c_ddr_bo_ = make_bo(9, snn_v09c_host::matrix_image_bytes(q_.m, q_.n));
        ct_ddr_bo_ = make_bo(10, snn_v09c_host::matrix_image_bytes(q_.n, q_.m));
        g_ddr_bo_ = make_bo(11, snn_v09c_host::matrix_image_bytes(q_.m, q_.m));
        blk_len_bo_ = make_bo(34, blocks_.words.size() * sizeof(std::uint32_t));
        blk_lo_bo_ = make_bo(35, blocks_.lo.size() * sizeof(double));
        blk_hi_bo_ = make_bo(36, blocks_.hi.size() * sizeof(double));
        blk_total_bo_ = make_bo(37, blocks_.total.size() * sizeof(double));

        input_map_ = input_bo_->map<std::uint8_t*>();
        output_map_ = output_bo_->map<std::uint8_t*>();
        if (input_map_ == nullptr || output_map_ == nullptr) {
            std::fprintf(stderr, "XRT BO mapping returned null\n");
            std::exit(3);
        }
        std::memset(input_map_, 0, input_layout_.bytes);
        std::memset(output_map_, 0, output_layout_.bytes);
        upload_configure_inputs();
    }

    ~V09bSession() noexcept {
        // Destruction is the last safety net for exceptions and early
        // returns.  Never let an XRT exception escape a destructor while a
        // persistent CU may still own an outstanding command.
        try {
            (void)stop();
        } catch (const std::exception& error) {
            std::fprintf(stderr,
                         "ERROR: STOP cleanup raised an exception: %s; "
                         "the only known recovery from an orphaned persistent "
                         "run is a board reboot.\n",
                         error.what());
        } catch (...) {
            std::fprintf(stderr,
                         "ERROR: STOP cleanup raised an unknown exception; "
                         "the only known recovery from an orphaned persistent "
                         "run is a board reboot.\n");
        }
    }

    int configure(std::uint32_t initial_sequence = 0) {
        sequence_ = initial_sequence == 0 ? options_.sequence_seed
                                          : initial_sequence;
        // Zero is a valid post-wrap sequence, but using it for the very first
        // command would be indistinguishable from an untouched output BO on
        // a few mailbox implementations.  Keep the initial command nonzero;
        // subsequent increments are intentionally allowed to wrap to zero.
        if (sequence_ == 0) sequence_ = 1;
        have_completed_sequence_ = false;
        stop_sent_ = false;
        stop_ok_ = true;
        publish(sequence_, snn_v08::CONFIGURE, options_.start, 0,
                snn_v08::HOLD_TAIL, false);
        if (options_.persistent) {
            persistent_run_ = std::make_unique<xrt::run>(kernel_);
            set_run_arguments(*persistent_run_, snn_v08::CONFIGURE,
                              snn_v08::PERSISTENT);
            // Arm the cleanup guard before start().  XRT can report an error
            // after submitting a CU command; treating that path as live
            // ensures the destructor still publishes STOP instead of
            // abandoning an outstanding persistent run.
            persistent_started_ = true;
            running_ = true;
            persistent_run_->start();
            mock_complete(sequence_, snn_v08::CONFIGURE);
            if (!wait_done(sequence_, nullptr)) return snn_v08::ERR_BUSY;
        } else {
            auto run = std::make_unique<xrt::run>(kernel_);
            set_run_arguments(*run, snn_v08::SERVE, snn_v08::ONESHOT);
            run->start();
            run->wait();
            mock_complete(sequence_, snn_v08::CONFIGURE);
        }
        configured_ = true;
        const ResultRecord result = read_output(nullptr);
        last_error_code_ = result.mailbox[snn_v08::OUT_ERROR_CODE];
        return static_cast<int>(result.mailbox[snn_v08::OUT_ERROR_CODE]);
    }

    // Reconfigure and REFRESH_A are mailbox transactions on the already
    // armed persistent CU.  They are kept as explicit Session methods so the
    // stress path exercises the same production publication/acknowledgement
    // code as ordinary solves.
    ResultRecord reconfigure() {
        ResultRecord failed;
        if (!persistent_started_ || !configured_) {
            failed.mailbox[snn_v08::OUT_ERROR_CODE] = snn_v08::ERR_NOT_CONFIGURED;
            return failed;
        }
        upload_configure_inputs();
        ++sequence_;
        publish(sequence_, snn_v08::CONFIGURE, options_.start, 0,
                snn_v08::HOLD_TAIL, false);
        mock_complete(sequence_, snn_v08::CONFIGURE);
        if (!wait_done(sequence_, nullptr)) {
            failed.mailbox[snn_v08::OUT_DONE_SEQUENCE] = sequence_;
            failed.mailbox[snn_v08::OUT_ERROR_CODE] = snn_v08::ERR_BUSY;
            return failed;
        }
        const ResultRecord result = read_output(nullptr);
        configured_ = result.mailbox[snn_v08::OUT_ERROR_CODE] == snn_v08::ERR_OK;
        last_error_code_ = result.mailbox[snn_v08::OUT_ERROR_CODE];
        return result;
    }

    ResultRecord refresh_a() {
        ResultRecord failed;
        if (!persistent_started_ || !configured_) {
            failed.mailbox[snn_v08::OUT_ERROR_CODE] = snn_v08::ERR_NOT_CONFIGURED;
            return failed;
        }
        a_cfg_bo_->write(q_.A.data(), q_.A.size() * sizeof(double), 0);
        sync_bo(*a_cfg_bo_, XCL_BO_SYNC_BO_TO_DEVICE,
                q_.A.size() * sizeof(double), 0);
        ++sequence_;
        publish(sequence_, snn_v08::REFRESH_A, options_.start, 0,
                snn_v08::HOLD_TAIL, false);
        mock_complete(sequence_, snn_v08::REFRESH_A);
        if (!wait_done(sequence_, nullptr)) {
            failed.mailbox[snn_v08::OUT_DONE_SEQUENCE] = sequence_;
            failed.mailbox[snn_v08::OUT_ERROR_CODE] = snn_v08::ERR_BUSY;
            return failed;
        }
        const ResultRecord result = read_output(nullptr);
        last_error_code_ = result.mailbox[snn_v08::OUT_ERROR_CODE];
        return result;
    }

    std::uint32_t sequence() const { return sequence_; }
    std::uint32_t last_done_sequence() const { return last_completed_sequence_; }
    std::uint32_t last_error_code() const { return last_error_code_; }

    ResultRecord solve(const std::vector<double>& b, const std::vector<double>& d,
                       const std::vector<double>& x0, TimingRecord* timing,
                       int start_override = -1, int shift_override = -1,
                       int tail_override = -1) {
        if (!configured_) {
            ResultRecord result;
            result.mailbox[snn_v08::OUT_ERROR_CODE] = snn_v08::ERR_NOT_CONFIGURED;
            return result;
        }
        if (static_cast<int>(b.size()) != q_.n || static_cast<int>(d.size()) != q_.m ||
            static_cast<int>(x0.size()) != q_.n) {
            std::fprintf(stderr, "solve payload dimensions do not match problem\n");
            ResultRecord result;
            result.mailbox[snn_v08::OUT_ERROR_CODE] = snn_v08::ERR_BAD_DIMENSIONS;
            return result;
        }
        const std::uint64_t total_start = monotonic_raw_ns();
        const std::uint64_t write_start = total_start;
        std::memcpy(input_map_ + input_layout_.b, b.data(), b.size() * sizeof(double));
        std::memcpy(input_map_ + input_layout_.d, d.data(), d.size() * sizeof(double));
        std::memcpy(input_map_ + input_layout_.x0, x0.data(), x0.size() * sizeof(double));
        const std::uint64_t write_done = monotonic_raw_ns();

        const int solve_start =
            start_override < 0 ? options_.start : start_override;
        const int solve_shift =
            shift_override < 0 ? options_.shift : shift_override;
        const int solve_tail =
            tail_override < 0 ? options_.tail : tail_override;
        ++sequence_;
        write_mailbox_fields(snn_v08::SOLVE, solve_start, solve_shift,
                             solve_tail, false);
        std::atomic_thread_fence(std::memory_order_release);
        mailbox_in()[snn_v08::MAILBOX_SEQUENCE] = sequence_;
        const std::uint64_t publish_done = monotonic_raw_ns();
        const std::uint64_t sync_start = publish_done;
        sync_to_device(*input_bo_, input_layout_.bytes, 0);
        const std::uint64_t sync_done = monotonic_raw_ns();

        const std::uint64_t doorbell_start = sync_done;
        if (options_.persistent) {
            mock_complete(sequence_, snn_v08::SOLVE);
            if (!wait_done(sequence_, timing)) {
                ResultRecord failed;
                failed.mailbox[0] = sequence_;
                failed.mailbox[1] = snn_v08::ERR_BUSY;
                return failed;
            }
        } else {
            auto run = std::make_unique<xrt::run>(kernel_);
            set_run_arguments(*run, snn_v08::SERVE, snn_v08::ONESHOT,
                              -1, solve_start, solve_shift, solve_tail);
            run->start();
            run->wait();
            mock_complete(sequence_, snn_v08::SOLVE);
        }
        const std::uint64_t doorbell_done = monotonic_raw_ns();
        const std::uint64_t output_start = doorbell_done;
        const ResultRecord result = read_output(timing);
        const std::uint64_t complete_done = monotonic_raw_ns();

        last_error_code_ = result.mailbox[snn_v08::OUT_ERROR_CODE];

        if (timing != nullptr) {
            timing->payload_write_ns = write_done - write_start;
            timing->sync_to_device_ns = sync_done - sync_start;
            timing->mailbox_publish_ns = publish_done - write_done;
            timing->mailbox_wait_ns = doorbell_done - doorbell_start;
            timing->doorbell_to_done_ns = doorbell_done - doorbell_start;
            timing->kernel_ns = timing->doorbell_to_done_ns;
            timing->output_sync_read_ns = complete_done - output_start;
            timing->complete_ns = complete_done - total_start;
            timing->sequence = sequence_;
        }
        return result;
    }

    bool run_litmus(std::ostringstream& report) {
        // The marker is deliberately outside the normal command fields.  The
        // kernel echoes it into telemetry[0] after consuming the input BO.
        mailbox_in()[snn_v08::MAILBOX_LITMUS_INPUT] = LITMUS_INPUT;
        ++sequence_;
        publish(sequence_, snn_v08::LITMUS, snn_v08::HOST_X0, 0,
                snn_v08::HOLD_TAIL, true);
        if (options_.persistent) {
            mock_complete(sequence_, snn_v08::LITMUS);
            if (!wait_done(sequence_, nullptr)) return false;
        } else {
            auto run = std::make_unique<xrt::run>(kernel_);
            set_run_arguments(*run, snn_v08::SERVE, snn_v08::ONESHOT);
            run->start();
            run->wait();
            mock_complete(sequence_, snn_v08::LITMUS);
        }

        const std::uint64_t raw_without_sync =
            *reinterpret_cast<const std::uint64_t*>(output_map_ + output_layout_.raw);
        const std::uint64_t meta_without_sync =
            *reinterpret_cast<const std::uint64_t*>(output_map_ + output_layout_.telemetry);
        sync_from_device(*output_bo_, output_layout_.bytes, 0);
        const std::uint64_t raw_with_sync =
            *reinterpret_cast<const std::uint64_t*>(output_map_ + output_layout_.raw);
        const std::uint64_t meta_with_sync =
            *reinterpret_cast<const std::uint64_t*>(output_map_ + output_layout_.telemetry);
        const std::uint64_t echoed =
            *reinterpret_cast<const std::uint64_t*>(output_map_ + output_layout_.telemetry);
        const bool pattern_without = raw_without_sync == LITMUS_RAW0;
        const bool pattern_with = raw_with_sync == LITMUS_RAW0;
        const bool input_seen = meta_with_sync == LITMUS_INPUT;
        report << "{\"output_pattern_without_sync\":"
               << (pattern_without ? "true" : "false")
               << ",\"output_pattern_with_sync\":"
               << (pattern_with ? "true" : "false")
               << ",\"input_marker\":" << LITMUS_INPUT
               << ",\"input_marker_seen\":" << (input_seen ? "true" : "false")
               << ",\"meta_without_sync\":" << meta_without_sync
               << ",\"meta_with_sync\":" << meta_with_sync
               << ",\"backend\":\"" << (is_mock() ? "mock" : "xrt")
               << "\",\"echoed\":" << echoed << '}';
        return pattern_with && input_seen;
    }

    bool stop() noexcept {
        if (!persistent_started_) return true;
        if (stop_sent_) return stop_ok_;
        ++sequence_;
        try {
            publish(sequence_, snn_v08::STOP, snn_v08::HOST_X0, 0,
                    snn_v08::HOLD_TAIL, false);
            // Do not suppress a retry if the publish itself failed.  Once the
            // command is on the wire, stop_sent_ makes cleanup idempotent.
            stop_sent_ = true;
            mock_complete(sequence_, snn_v08::STOP);
            // A signal may have interrupted the host while the immediately
            // preceding SOLVE was still retiring.  STOP is the one serialized
            // transaction allowed to observe that predecessor before its own
            // acknowledgement; normal SOLVE/REFRESH/CONFIGURE waits remain
            // strict and reject every unexpected sequence.
            const bool acknowledged = wait_done(
                sequence_, nullptr, STOP_TIMEOUT_MS, false, true);
            if (!acknowledged) {
                std::fprintf(
                    stderr,
                    "ERROR: STOP sequence %u was not acknowledged within %d ms; "
                    "the persistent CU may remain outstanding.\n",
                    sequence_, STOP_TIMEOUT_MS);
                std::fprintf(stderr,
                             "ERROR: the only known recovery from an orphaned "
                             "persistent run is a board reboot.\n");
                running_ = false;
                stop_ok_ = false;
                return false;
            }

            // Read the committed mailbox fields after the matching sequence;
            // a STOP acknowledgement with any other error is not a clean
            // terminal handshake.
            const ResultRecord stop_result = read_output(nullptr);
            last_error_code_ = stop_result.mailbox[snn_v08::OUT_ERROR_CODE];
            if (last_error_code_ != snn_v08::ERR_STOPPED) {
                std::fprintf(stderr,
                             "ERROR: STOP sequence %u returned error %u, "
                             "expected %u\n",
                             sequence_, last_error_code_, snn_v08::ERR_STOPPED);
                running_ = false;
                stop_ok_ = false;
                return false;
            }

            const bool completed = wait_run_complete(STOP_TIMEOUT_MS);
            if (!completed) {
                std::fprintf(
                    stderr,
                    "ERROR: STOP was acknowledged but the XRT run did not "
                    "complete within %d ms; reboot the board before relaunch.\n",
                    STOP_TIMEOUT_MS);
            }
            running_ = false;
            persistent_started_ = false;
            stop_ok_ = completed;
            return stop_ok_;
        } catch (const std::exception& error) {
            std::fprintf(stderr,
                         "ERROR: STOP cleanup failed: %s; the persistent CU "
                         "may remain outstanding.\n",
                         error.what());
            std::fprintf(stderr,
                         "ERROR: the only known recovery from an orphaned "
                         "persistent run is a board reboot.\n");
            // Permit the destructor's safety-net call to retry a failed
            // publish or transient XRT operation, but never hide the failure
            // from the caller.
            stop_sent_ = false;
            stop_ok_ = false;
            return false;
        } catch (...) {
            std::fprintf(stderr,
                         "ERROR: STOP cleanup failed with an unknown error; "
                         "the persistent CU may remain outstanding.\n");
            std::fprintf(stderr,
                         "ERROR: the only known recovery from an orphaned "
                         "persistent run is a board reboot.\n");
            stop_sent_ = false;
            stop_ok_ = false;
            return false;
        }
    }

    std::uint64_t input_sync_count() const { return input_syncs_; }
    std::uint64_t output_sync_count() const { return output_syncs_; }
    std::uint64_t configure_sync_count() const { return configure_syncs_; }
    // Backend selection is compile-time: --mock is useful with the fallback
    // build, but must never make a real XRT run look like a simulated result.
    bool is_mock() const { return V09C_HAVE_XRT == 0; }
    int n_blocks() const { return blocks_.n_blocks; }

  private:
    std::unique_ptr<xrt::bo> make_bo(int argument, std::size_t bytes) {
        // A zero-size BO (row geometry on the block route, block tables on
        // the row route) is allocated at one cache line; the kernel never
        // reads it.
        if (bytes < snn_v09c_host::CACHELINE_BYTES)
            bytes = snn_v09c_host::CACHELINE_BYTES;
        return std::make_unique<xrt::bo>(device_, bytes, kernel_.group_id(argument));
    }

    std::uint32_t* mailbox_in() {
        return reinterpret_cast<std::uint32_t*>(input_map_ + input_layout_.mailbox);
    }
    const std::uint32_t* mailbox_in() const {
        return reinterpret_cast<const std::uint32_t*>(input_map_ + input_layout_.mailbox);
    }
    std::uint32_t* mailbox_out() {
        return reinterpret_cast<std::uint32_t*>(output_map_ + output_layout_.mailbox);
    }
    const std::uint32_t* mailbox_out() const {
        return reinterpret_cast<const std::uint32_t*>(output_map_ + output_layout_.mailbox);
    }

    void sync_to_device(xrt::bo& buffer, std::size_t bytes, std::size_t offset) {
        sync_bo(buffer, XCL_BO_SYNC_BO_TO_DEVICE, bytes, offset);
        ++input_syncs_;
    }
    void sync_from_device(xrt::bo& buffer, std::size_t bytes, std::size_t offset) {
        sync_bo(buffer, XCL_BO_SYNC_BO_FROM_DEVICE, bytes, offset);
        ++output_syncs_;
    }

    void upload_configure_inputs() {
        a_cfg_bo_->write(q_.A.data(), q_.A.size() * sizeof(double), 0);
        c_cfg_bo_->write(q_.C.data(), q_.C.size() * sizeof(double), 0);
        g_cfg_bo_->write(q_.G.data(), q_.G.size() * sizeof(double), 0);
        cns_cfg_bo_->write(q_.c_norms_sq.data(), q_.c_norms_sq.size() * sizeof(double), 0);
        scale_cfg_bo_->write(q_.row_scale.data(), q_.row_scale.size() * sizeof(double), 0);
        sync_bo(*a_cfg_bo_, XCL_BO_SYNC_BO_TO_DEVICE, q_.A.size() * sizeof(double), 0);
        sync_bo(*c_cfg_bo_, XCL_BO_SYNC_BO_TO_DEVICE, q_.C.size() * sizeof(double), 0);
        sync_bo(*g_cfg_bo_, XCL_BO_SYNC_BO_TO_DEVICE, q_.G.size() * sizeof(double), 0);
        sync_bo(*cns_cfg_bo_, XCL_BO_SYNC_BO_TO_DEVICE,
                q_.c_norms_sq.size() * sizeof(double), 0);
        sync_bo(*scale_cfg_bo_, XCL_BO_SYNC_BO_TO_DEVICE,
                q_.row_scale.size() * sizeof(double), 0);
        if (blocks_.n_blocks > 0) {
            const std::size_t word_bytes =
                blocks_.words.size() * sizeof(std::uint32_t);
            const std::size_t vec_bytes = blocks_.lo.size() * sizeof(double);
            const std::size_t total_bytes =
                blocks_.total.size() * sizeof(double);
            blk_len_bo_->write(blocks_.words.data(), word_bytes, 0);
            blk_lo_bo_->write(blocks_.lo.data(), vec_bytes, 0);
            blk_hi_bo_->write(blocks_.hi.data(), vec_bytes, 0);
            blk_total_bo_->write(blocks_.total.data(), total_bytes, 0);
            sync_bo(*blk_len_bo_, XCL_BO_SYNC_BO_TO_DEVICE, word_bytes, 0);
            sync_bo(*blk_lo_bo_, XCL_BO_SYNC_BO_TO_DEVICE, vec_bytes, 0);
            sync_bo(*blk_hi_bo_, XCL_BO_SYNC_BO_TO_DEVICE, vec_bytes, 0);
            sync_bo(*blk_total_bo_, XCL_BO_SYNC_BO_TO_DEVICE, total_bytes, 0);
        }
        // The four fixed images are output targets at CONFIGURE.  Initializing
        // and syncing them avoids stale data on one-shot persistence tests.
        sync_bo(*a_ddr_bo_, XCL_BO_SYNC_BO_TO_DEVICE,
                snn_v09c_host::matrix_image_bytes(q_.n, q_.n), 0);
        sync_bo(*c_ddr_bo_, XCL_BO_SYNC_BO_TO_DEVICE,
                snn_v09c_host::matrix_image_bytes(q_.m, q_.n), 0);
        sync_bo(*ct_ddr_bo_, XCL_BO_SYNC_BO_TO_DEVICE,
                snn_v09c_host::matrix_image_bytes(q_.n, q_.m), 0);
        sync_bo(*g_ddr_bo_, XCL_BO_SYNC_BO_TO_DEVICE,
                snn_v09c_host::matrix_image_bytes(q_.m, q_.m), 0);
        // CONFIGURE consumes x0 through the shared input BO.  Seed all three
        // vectors before publishing sequence one so a resident configure is
        // deterministic on real hardware as well as in the mock.
        std::memcpy(input_map_ + input_layout_.b, q_.b.data(),
                    q_.b.size() * sizeof(double));
        std::memcpy(input_map_ + input_layout_.d, q_.d.data(),
                    q_.d.size() * sizeof(double));
        std::memcpy(input_map_ + input_layout_.x0, q_.x0.data(),
                    q_.x0.size() * sizeof(double));
        ++configure_syncs_;
    }

    void write_mailbox_fields(int command, int start, int shift, int tail,
                              bool litmus) {
        std::uint32_t* mb = mailbox_in();
        mb[snn_v08::MAILBOX_COMMAND] = static_cast<std::uint32_t>(command);
        mb[snn_v08::MAILBOX_START_MODE] = static_cast<std::uint32_t>(start);
        mb[snn_v08::MAILBOX_SHIFT_STRIDE] = static_cast<std::uint32_t>(shift);
        mb[snn_v08::MAILBOX_TAIL_POLICY] = static_cast<std::uint32_t>(tail);
        mb[snn_v08::MAILBOX_FLAGS] = litmus ? UINT32_C(0x80000000) :
                                                  (options_.route == snn_v08::AUTO
                                                       ? 0U
                                                       : static_cast<std::uint32_t>(options_.route));
    }

    void publish(std::uint32_t sequence, int command, int start, int shift,
                 int tail, bool litmus) {
        write_mailbox_fields(command, start, shift, tail, litmus);
        std::atomic_thread_fence(std::memory_order_release);
        mailbox_in()[snn_v08::MAILBOX_SEQUENCE] = sequence;
        // One transfer publishes payload, command words, and the sequence in
        // their release order.  This is the timed doorbell sync on HP/HPC.
        sync_to_device(*input_bo_, input_layout_.bytes, 0);
    }

    void set_run_arguments(xrt::run& run, int command, int launch,
                           int route_override = -1,
                           int start_override = -1,
                           int shift_override = -1,
                           int tail_override = -1) {
        run.set_arg(0, *a_cfg_bo_);
        run.set_arg(1, *c_cfg_bo_);
        run.set_arg(2, *g_cfg_bo_);
        run.set_arg(3, *cns_cfg_bo_);
        run.set_arg(4, *scale_cfg_bo_);
        run.set_arg(5, input_bo_->address() + input_layout_.b);
        run.set_arg(6, input_bo_->address() + input_layout_.d);
        run.set_arg(7, input_bo_->address() + input_layout_.x0);
        run.set_arg(8, *a_ddr_bo_);
        run.set_arg(9, *c_ddr_bo_);
        run.set_arg(10, *ct_ddr_bo_);
        run.set_arg(11, *g_ddr_bo_);
        run.set_arg(12, output_bo_->address() + output_layout_.raw);
        run.set_arg(13, output_bo_->address() + output_layout_.telemetry);
        run.set_arg(14, input_bo_->address() + input_layout_.mailbox);
        run.set_arg(15, output_bo_->address() + output_layout_.mailbox);
        run.set_arg(16, command);
        run.set_arg(17, launch);
        run.set_arg(18, route_override < 0 ? options_.route : route_override);
        run.set_arg(19, start_override < 0 ? options_.start : start_override);
        run.set_arg(20, shift_override < 0 ? options_.shift : shift_override);
        run.set_arg(21, tail_override < 0 ? options_.tail : tail_override);
        run.set_arg(22, q_.n);
        run.set_arg(23, q_.m);
        run.set_arg(24, q_.k0);
        run.set_arg(25, q_.constraint_tol);
        run.set_arg(26, q_.iterations);
        run.set_arg(27, q_.projection_cap);
        run.set_arg(28, q_.has_lower ? 1 : 0);
        run.set_arg(29, q_.lower);
        run.set_arg(30, q_.has_upper ? 1 : 0);
        run.set_arg(31, q_.upper);
        run.set_arg(32, options_.k0_floor);
        run.set_arg(33, options_.decay_segment);
        run.set_arg(34, *blk_len_bo_);
        run.set_arg(35, *blk_lo_bo_);
        run.set_arg(36, *blk_hi_bo_);
        run.set_arg(37, *blk_total_bo_);
        run.set_arg(38, blocks_.n_blocks);
        run.set_arg(39, blocks_.n_blocks > 0 ? static_cast<int>(snn_v08::PROJ_BLOCKS)
                                             : static_cast<int>(snn_v08::PROJ_ROWS));
    }

    bool wait_done(std::uint32_t wanted, TimingRecord* timing,
                   int timeout_ms = WAIT_TIMEOUT_MS,
                   bool honor_signal = true,
                   bool allow_inflight_predecessor = false) {
        const std::uint64_t started = monotonic_raw_ns();
        const std::uint64_t deadline = started +
                                       static_cast<std::uint64_t>(timeout_ms) *
                                           UINT64_C(1000000);
        while (true) {
            if (!is_mock() && options_.poll_sync == Options::PollSync::Always)
                sync_from_device(*output_bo_, snn_v09c_host::MAILBOX_BYTES, 0);
            const volatile std::uint32_t* mailbox =
                reinterpret_cast<const volatile std::uint32_t*>(
                    output_map_ + output_layout_.mailbox);
            const std::uint32_t done = mailbox[snn_v08::OUT_DONE_SEQUENCE];
            if (done == wanted) break;
            // A serialized Session must never observe a different *new*
            // completion while waiting for the current one.  The prior value
            // is allowed (it is the normal stale mailbox value); any other
            // value is a lost/duplicated/out-of-order sequence.  All
            // arithmetic is uint32_t, so UINT32_MAX -> 0 is a valid successor.
            const std::uint32_t predecessor = wanted - UINT32_C(1);
            const bool is_inflight_predecessor =
                allow_inflight_predecessor && done == predecessor;
            if (have_completed_sequence_ && done != last_completed_sequence_ &&
                !is_inflight_predecessor) {
                std::fprintf(stderr,
                             "mailbox sequence changed unexpectedly: wanted "
                             "%u, observed %u after %u\n",
                             wanted, done, last_completed_sequence_);
                return false;
            }
            if (honor_signal && signal_requested()) {
                std::fprintf(stderr,
                             "signal %d received while waiting for sequence "
                             "%u; beginning STOP cleanup\n",
                             static_cast<int>(g_signal_number), wanted);
                return false;
            }
            if (monotonic_raw_ns() >= deadline) {
                std::fprintf(stderr, "timeout waiting for mailbox sequence %u\n",
                             wanted);
                return false;
            }
            if (options_.poll == Options::Poll::Yield) {
                std::this_thread::yield();
            } else if (options_.poll == Options::Poll::SleepUs) {
                std::this_thread::sleep_for(
                    std::chrono::microseconds(options_.poll_sleep_us));
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        last_completed_sequence_ = wanted;
        have_completed_sequence_ = true;
        if (timing != nullptr) {
            timing->mailbox_wait_ns = monotonic_raw_ns() - started;
        }
        return true;
    }

    bool wait_run_complete(int timeout_ms) {
        if (!persistent_run_) return true;
        // The mock has no scheduler, so waiting transitions its state to the
        // same terminal value used by ERT and returns immediately.
        if (is_mock()) {
            persistent_run_->wait();
            return true;
        }
        const std::uint64_t deadline =
            monotonic_raw_ns() + static_cast<std::uint64_t>(timeout_ms) *
                                     UINT64_C(1000000);
        while (true) {
            try {
                if (v09c_run_terminal(static_cast<int>(persistent_run_->state()))) {
                    persistent_run_->wait();
                    return true;
                }
            } catch (const std::exception& error) {
                std::fprintf(stderr, "ERROR: unable to query XRT run state: %s\n",
                             error.what());
                return false;
            } catch (...) {
                std::fprintf(stderr,
                             "ERROR: unable to query XRT run state (unknown error)\n");
                return false;
            }
            if (monotonic_raw_ns() >= deadline) return false;
            std::this_thread::yield();
        }
    }

    ResultRecord read_output(TimingRecord* timing) {
        const std::uint64_t started = monotonic_raw_ns();
        sync_from_device(*output_bo_, output_layout_.bytes, 0);
        ResultRecord result;
        result.raw.resize(static_cast<std::size_t>(q_.n));
        std::memcpy(result.raw.data(), output_map_ + output_layout_.raw,
                    result.raw.size() * sizeof(std::int64_t));
        std::memcpy(result.telemetry.data(), output_map_ + output_layout_.telemetry,
                    snn_v09c_host::TELEMETRY_BYTES);
        std::memcpy(result.mailbox.data(), output_map_ + output_layout_.mailbox,
                    snn_v09c_host::MAILBOX_BYTES);
        if (timing != nullptr) timing->output_sync_read_ns = monotonic_raw_ns() - started;
        return result;
    }

    void mock_complete(std::uint32_t sequence, int command) {
        if (!is_mock()) return;
#if defined(V09C_MOCK_NATIVE_HOOK)
        if (command != snn_v08::LITMUS) {
            v09c_mock_native_invoke(
                &q_, input_map_ == nullptr
                           ? nullptr
                           : reinterpret_cast<const double*>(input_map_ +
                                                              input_layout_.b),
                input_map_ == nullptr
                    ? nullptr
                    : reinterpret_cast<const double*>(input_map_ +
                                                       input_layout_.d),
                input_map_ == nullptr
                    ? nullptr
                    : reinterpret_cast<const double*>(input_map_ +
                                                       input_layout_.x0),
                a_ddr_bo_ == nullptr
                    ? nullptr
                    : a_ddr_bo_->map<std::uint32_t*>(),
                c_ddr_bo_ == nullptr
                    ? nullptr
                    : c_ddr_bo_->map<std::uint32_t*>(),
                ct_ddr_bo_ == nullptr
                    ? nullptr
                    : ct_ddr_bo_->map<std::uint32_t*>(),
                g_ddr_bo_ == nullptr
                    ? nullptr
                    : g_ddr_bo_->map<std::uint32_t*>(),
                output_map_ == nullptr
                    ? nullptr
                    : reinterpret_cast<long long*>(output_map_ +
                                                    output_layout_.raw),
                output_map_ == nullptr
                    ? nullptr
                    : reinterpret_cast<unsigned long long*>(
                          output_map_ + output_layout_.telemetry),
                mailbox_in(), mailbox_out(), command, options_.k0_floor,
                options_.decay_segment);
            return;
        }
#endif
        std::uint32_t* mb = mailbox_out();
        mb[snn_v08::OUT_ERROR_CODE] = command == snn_v08::STOP
                                          ? snn_v08::ERR_STOPPED
                                          : snn_v08::ERR_OK;
        mb[snn_v08::OUT_STATUS] = 0;
        mb[snn_v08::OUT_SELECTED_ROUTE] =
            static_cast<std::uint32_t>(host_selected_route(q_, options_.route));
        mb[snn_v08::OUT_ITERATIONS] = static_cast<std::uint32_t>(q_.iterations);
        if (command == snn_v08::LITMUS) {
            std::int64_t* raw = reinterpret_cast<std::int64_t*>(
                output_map_ + output_layout_.raw);
            for (int i = 0; i < q_.n; ++i)
                raw[i] = static_cast<std::int64_t>(LITMUS_RAW0 |
                                                   static_cast<std::uint64_t>(i));
            std::uint64_t* telemetry = reinterpret_cast<std::uint64_t*>(
                output_map_ + output_layout_.telemetry);
            telemetry[0] = mailbox_in()[snn_v08::MAILBOX_LITMUS_INPUT];
            for (std::size_t i = 1; i < snn_v08::TELEMETRY_WORDS; ++i)
                telemetry[i] = LITMUS_META0 | i;
        } else {
            std::int64_t* raw = reinterpret_cast<std::int64_t*>(
                output_map_ + output_layout_.raw);
            std::fill(raw, raw + q_.n, 0);
            std::uint64_t* telemetry = reinterpret_cast<std::uint64_t*>(
                output_map_ + output_layout_.telemetry);
            std::fill(telemetry, telemetry + snn_v08::TELEMETRY_WORDS, 0);
            telemetry[0] = snn_v08::TELEMETRY_MAGIC;
            telemetry[2] = static_cast<std::uint64_t>(q_.iterations);
            telemetry[3] = static_cast<std::uint64_t>(q_.iterations);
            telemetry[4] = 1;
            telemetry[13] = 32;
            telemetry[14] = 8;
        }
        std::atomic_thread_fence(std::memory_order_release);
        mb[snn_v08::OUT_DONE_SEQUENCE] = sequence;
    }

    const Options& options_;
    const msrp_v05::Problem& q_;
    // A copy: the default argument is a temporary.
    const snn_v09c_blocks::BlockTable blocks_;
    const snn_v09c_host::InputLayout input_layout_;
    const snn_v09c_host::OutputLayout output_layout_;
    xrt::device device_;
    xrt::uuid uuid_;
    xrt::kernel kernel_;
    std::unique_ptr<xrt::bo> input_bo_;
    std::unique_ptr<xrt::bo> output_bo_;
    std::unique_ptr<xrt::bo> blk_len_bo_;
    std::unique_ptr<xrt::bo> blk_lo_bo_;
    std::unique_ptr<xrt::bo> blk_hi_bo_;
    std::unique_ptr<xrt::bo> blk_total_bo_;
    std::unique_ptr<xrt::bo> a_cfg_bo_;
    std::unique_ptr<xrt::bo> c_cfg_bo_;
    std::unique_ptr<xrt::bo> g_cfg_bo_;
    std::unique_ptr<xrt::bo> cns_cfg_bo_;
    std::unique_ptr<xrt::bo> scale_cfg_bo_;
    std::unique_ptr<xrt::bo> a_ddr_bo_;
    std::unique_ptr<xrt::bo> c_ddr_bo_;
    std::unique_ptr<xrt::bo> ct_ddr_bo_;
    std::unique_ptr<xrt::bo> g_ddr_bo_;
    std::unique_ptr<xrt::run> persistent_run_;
    std::uint8_t* input_map_ = nullptr;
    std::uint8_t* output_map_ = nullptr;
    std::uint32_t sequence_ = 0;
    std::uint32_t last_completed_sequence_ = 0;
    std::uint32_t last_error_code_ = snn_v08::ERR_OK;
    bool have_completed_sequence_ = false;
    bool configured_ = false;
    bool running_ = false;
    bool persistent_started_ = false;
    bool stop_sent_ = false;
    bool stop_ok_ = true;
    std::uint64_t input_syncs_ = 0;
    std::uint64_t output_syncs_ = 0;
    std::uint64_t configure_syncs_ = 0;
};

#ifndef V09C_HOST_NO_MAIN
std::string make_json(const Options& options, const msrp_v05::Problem& q,
                      int selected_route, const std::vector<TimingRecord>& timing,
                      const std::vector<ResultRecord>& results,
                      const V09bSession& session, const std::string& litmus = {}) {
    std::ostringstream json;
    json << std::setprecision(17);
    json << "{\"schema\":\"snn-qp-v09c-xrt-v1\""
         << ",\"mode\":\"" << (options.persistent ? "persistent" : "one_shot")
         << "\",\"backend\":\"" << (session.is_mock() ? "mock" : "xrt")
         << "\",\"xclbin\":\"" << options.xclbin << "\""
         << ",\"n\":" << q.n << ",\"m\":" << q.m
         << ",\"proj_mode\":" << (session.n_blocks() > 0 ? 1 : 0)
         << ",\"n_blocks\":" << session.n_blocks()
         << ",\"k0_start\":" << q.k0
         << ",\"k0_floor\":" << options.k0_floor
         << ",\"decay_segment\":" << options.decay_segment
         << ",\"decay_levels\":" << options.decay_levels
         << ",\"k0_final_effective\":" << options.final_k0
         << ",\"k0_start_effective\":" << options.start_effective
         << ",\"k0_start_quanta\":" << options.start_quanta
         << ",\"k0_floor_effective\":" << options.floor_effective
         << ",\"k0_floor_quanta\":" << options.floor_quanta
         << ",\"decay_segment_defaulted\":"
         << ((options.k0_floor > 0.0 && !options.decay_segment_explicit)
                 ? "true"
                 : "false")
         << ",\"decay_chain_quanta\":";
    append_u32_array(json, options.decay_chain_quanta);
    json << ",\"decay_chain\":";
    append_quanta_as_doubles(json, options.decay_chain_quanta);
    json << ",\"route_requested\":\"" << route_name(options.route) << '\"'
         << ",\"route_selected\":\"" << route_name(selected_route) << '\"'
         << ",\"start_mode\":\"" << start_name(options.start) << '\"'
         << ",\"shift_stride\":" << options.shift
         << ",\"tail_policy\":" << options.tail
         << ",\"poll_sync\":\"" << poll_sync_name(options.poll_sync)
         << '\"'
         << ",\"poll\":\"" << poll_name(options) << '\"'
         << ",\"warmups\":" << options.warmups
         << ",\"reps\":" << options.repetitions
         << ",\"clock\":\"CLOCK_MONOTONIC_RAW\""
         << ",\"clock_resolution_ns\":" << clock_resolution_ns();

    std::vector<std::uint64_t> payload, sync, publish, wait, doorbell, kernel,
        output, complete, sequences;
    for (const TimingRecord& item : timing) {
        payload.push_back(item.payload_write_ns);
        sync.push_back(item.sync_to_device_ns);
        publish.push_back(item.mailbox_publish_ns);
        wait.push_back(item.mailbox_wait_ns);
        doorbell.push_back(item.doorbell_to_done_ns);
        kernel.push_back(item.kernel_ns);
        output.push_back(item.output_sync_read_ns);
        complete.push_back(item.complete_ns);
        sequences.push_back(item.sequence);
    }
    json << ",\"payload_write_ns\":"; append_u64_array(json, payload);
    json << ",\"sync_to_device_ns\":"; append_u64_array(json, sync);
    json << ",\"mailbox_publish_ns\":"; append_u64_array(json, publish);
    json << ",\"mailbox_wait_ns\":"; append_u64_array(json, wait);
    json << ",\"doorbell_to_done_ns\":"; append_u64_array(json, doorbell);
    json << ",\"kernel_ns\":"; append_u64_array(json, kernel);
    json << ",\"output_sync_read_ns\":"; append_u64_array(json, output);
    json << ",\"complete_ns\":"; append_u64_array(json, complete);
    // complete_ns is the protocol total round-trip interval. Keep an
    // explicit alias for consumers that use the measurement-plan name.
    json << ",\"total_ns\":"; append_u64_array(json, complete);
    json << ",\"sequence\":"; append_u64_array(json, sequences);

    json << ",\"x_raw\":[";
    for (std::size_t r = 0; r < results.size(); ++r) {
        if (r) json << ',';
        std::vector<double> decoded(results[r].raw.size());
        for (std::size_t i = 0; i < decoded.size(); ++i)
            decoded[i] = static_cast<double>(results[r].raw[i]) /
                        static_cast<double>(FIXED_SCALE);
        append_double_array(json, decoded);
    }
    json << "]\n";
    // Remove the newline inserted above while keeping the construction easy
    // to inspect in a debugger.
    std::string line = json.str();
    if (!line.empty() && line.back() == '\n') line.pop_back();
    std::ostringstream tail;
    tail << ",\"x_raw_fixed\":[";
    for (std::size_t r = 0; r < results.size(); ++r) {
        if (r) tail << ',';
        append_i64_array(tail, results[r].raw);
    }
    tail << "]\n,\"telemetry_by_call\":[";
    for (std::size_t r = 0; r < results.size(); ++r) {
        if (r) tail << ',';
        tail << '[';
        for (std::size_t i = 0; i < snn_v08::TELEMETRY_WORDS; ++i) {
            if (i) tail << ',';
            tail << results[r].telemetry[i];
        }
        tail << ']';
    }
    tail << "]\n,\"sync_counts\":{\"configure\":"
         << session.configure_sync_count() << ",\"input\":"
         << session.input_sync_count() << ",\"output\":"
         << session.output_sync_count() << '}';
    if (!litmus.empty()) tail << ",\"litmus\":" << litmus;
    tail << '}';
    std::string suffix = tail.str();
    suffix.erase(std::remove(suffix.begin(), suffix.end(), '\n'), suffix.end());
    line += suffix;
    return line;
}
#endif  // V09C_HOST_NO_MAIN

}  // namespace

#ifndef V09C_HOST_NO_MAIN
int main(int argc, char** argv) {
    SignalGuard signal_guard;
    Options options = parse_options(argc, argv);
    msrp_v05::Problem problem;
    snn_v09c_blocks::BlockTable blocks;
    const bool block_route = snn_v09c_blocks::is_block_bundle(options.problem);
    if (block_route)
        snn_v09c_blocks::load_block_bundle(options.problem, 128, problem, blocks);
    else
        problem = msrp_v05::load_problem(options.problem, false, 1024, 1024);
    if (problem.n <= 0 || (!block_route && problem.m <= 0)) {
        std::fprintf(stderr, "v09c requires positive n and m\n");
        return 2;
    }
    configure_decay(options, problem);

    V09bSession session(options, problem, blocks);
    const int configure_error = session.configure();
    if (configure_error != snn_v08::ERR_OK) {
        std::fprintf(stderr, "CONFIGURE failed with error %d\n", configure_error);
        const bool stopped = session.stop();
        return stopped ? 3 : 5;
    }
    if (signal_requested()) {
        std::fprintf(stderr,
                     "signal %d received after CONFIGURE; beginning STOP "
                     "cleanup\n",
                     static_cast<int>(g_signal_number));
        const bool stopped = session.stop();
        return stopped ? 130 : 5;
    }

    std::string litmus_json;
    if (options.litmus) {
        std::ostringstream litmus;
        const bool passed = session.run_litmus(litmus);
        litmus_json = litmus.str();
        const bool stopped = session.stop();
        std::ostringstream wrapped;
        wrapped << "{\"schema\":\"snn-qp-v09c-coherency-litmus-v1\"," 
                << "\"mode\":\""
                << (options.persistent ? "persistent" : "one_shot")
                << "\",\"poll_sync\":\""
                << poll_sync_name(options.poll_sync)
                << "\",\"poll\":\"" << poll_name(options)
                << "\",\"result\":" << litmus_json << '}';
        const std::string line = wrapped.str();
        if (!options.json_out.empty()) {
            std::FILE* file = std::fopen(options.json_out.c_str(), "w");
            if (!file) {
                std::perror("--json-out");
                return 2;
            }
            std::fwrite(line.data(), 1, line.size(), file);
            std::fputc('\n', file);
            std::fclose(file);
        }
        std::printf("%s\n", line.c_str());
        return passed && stopped ? 0 : (passed ? 5 : 4);
    }

    std::vector<TimingRecord> timing;
    std::vector<ResultRecord> results;
    for (int i = 0; i < options.warmups; ++i) {
        TimingRecord ignored;
        const ResultRecord warmup =
            session.solve(problem.b, problem.d, problem.x0, &ignored);
        if (warmup.mailbox[snn_v08::OUT_ERROR_CODE] != snn_v08::ERR_OK) {
            std::fprintf(stderr, "warmup sequence %u failed with error %u\n",
                         ignored.sequence,
                         warmup.mailbox[snn_v08::OUT_ERROR_CODE]);
            const bool stopped = session.stop();
            return stopped ? 3 : 5;
        }
        if (signal_requested()) {
            const bool stopped = session.stop();
            return stopped ? 130 : 5;
        }
    }
    timing.reserve(static_cast<std::size_t>(options.repetitions));
    results.reserve(static_cast<std::size_t>(options.repetitions));
    for (int i = 0; i < options.repetitions; ++i) {
        TimingRecord item;
        ResultRecord result = session.solve(problem.b, problem.d, problem.x0, &item);
        if (result.mailbox[snn_v08::OUT_ERROR_CODE] != snn_v08::ERR_OK) {
            std::fprintf(stderr, "SOLVE sequence %u failed with error %u\n",
                         item.sequence,
                         result.mailbox[snn_v08::OUT_ERROR_CODE]);
            const bool stopped_now = session.stop();
            return stopped_now ? 3 : 5;
        }
        if (signal_requested()) {
            const bool stopped_now = session.stop();
            return stopped_now ? 130 : 5;
        }
        timing.push_back(item);
        results.push_back(std::move(result));
    }
    const int selected_route = results.empty()
                                   ? options.route
                                   : static_cast<int>(results.back().mailbox[
                                         snn_v08::OUT_SELECTED_ROUTE]);
    const bool stopped = session.stop();

    if (!results.empty()) {
        std::array<std::uint64_t, snn_v08::TELEMETRY_WORDS> telemetry =
            results.back().telemetry;
        std::vector<std::int64_t> raw = results.back().raw;
        msrp_v05::write_fixed_output(options.output, problem.n, raw, telemetry);
    }
    const std::string line = make_json(options, problem, selected_route, timing,
                                       results, session);
    if (!options.json_out.empty()) {
        std::FILE* file = std::fopen(options.json_out.c_str(), "w");
        if (!file) {
            std::perror("--json-out");
            return 2;
        }
        std::fwrite(line.data(), 1, line.size(), file);
        std::fputc('\n', file);
        std::fclose(file);
    }
    std::printf("%s\n", line.c_str());
    return stopped ? 0 : 5;
}
#endif  // V09C_HOST_NO_MAIN
