// Exchange pack / join kernels (src/xport/exchange_join_hip.hpp) on one GPU, no transport, against the host reference
// (src/xport/exchange_format.hpp pack_exchange / exchange_peer_sum and src/xport/row_fold.hpp fold_rows):
//   1. every format, lengths 64 .. 4096 (block formats also 65 and 200): the device pack writes the host wire bytes,
//      the device join is the host sum bit for bit, and rank 0 and rank 1 (operands swapped) hold the same bits.
//      The partials include a zero group, signed zeros and a subnormal-scale group (decode in units of 2^-149);
//   2. the recorded contraction witness: code 124 of i8b64 at scale word 0x000108d5 decodes to 0x00010294 (a fused
//      multiply-subtract would give 0x00010293);
//   3. a folded block-format message of 65 values: the f32 join of the fold slot reads exactly 65 values and equals
//      the host fold; the value after the slot's last one is never read or written;
//   4. a split frame packed as head and tail segments is the unsplit message's bytes, and the join of the frame with
//      its head equals the unsplit join;
//   5. the invalid-value counter: a NaN in a block format is counted (and encoded 0); a packed format without a
//      counter is refused at launch.
#include <hip/hip_runtime.h>

#include "xport/exchange_join_hip.hpp"
#include "xport/row_fold.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace x = strix::xport;
namespace bp = strix::dist::block_partials;
using Format = x::ExchangeFormat;

namespace {

int failures = 0;
void require(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}
void hk(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}
std::uint32_t bits(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}
float from(std::uint32_t u) {
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

template<class T>
struct Dev {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Dev(std::size_t count) : n(count == 0 ? 1 : count) {
        hk(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "device alloc");
        hk(hipMemset(p, 0, n * sizeof(T)), "device clear");
    }
    ~Dev() { (void)hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const T* host, std::size_t count) { hk(hipMemcpy(p, host, count * sizeof(T), hipMemcpyHostToDevice), "upload"); }
    void get(T* host, std::size_t count) const { hk(hipMemcpy(host, p, count * sizeof(T), hipMemcpyDeviceToHost), "download"); }
};

struct Random {
    std::uint64_t z = 0x243f6a8885a308d3ULL;
    std::uint64_t next() {
        z ^= z << 13U;
        z ^= z >> 7U;
        z ^= z << 17U;
        return z;
    }
    float unit() { return static_cast<float>(static_cast<std::int32_t>(next() >> 32U)) * 0x1p-31F; }
};

std::vector<float> partial(Random& rng, std::size_t elems, Format f) {
    const bool half = f == Format::f16;
    std::vector<float> v(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        float value = rng.unit() * 4.0F;
        switch ((i / bp::kValues) % 4U) {
        case 1: value = 0.0F; break;
        case 2: value = half ? value * 0x1p-20F : from(static_cast<std::uint32_t>(rng.next()) & 0x807fffffU); break;
        case 3: value = i % 2U == 0 ? -0.0F : value; break;
        default: break;
        }
        v[i] = value;
    }
    return v;
}

// Device pack of `values` into one segment; returns the wire bytes and adds the kernel's invalid count to `invalid`.
std::vector<std::byte> device_pack(Format f, const std::vector<float>& values, unsigned& invalid) {
    const std::size_t bytes = x::exchange_segment_bytes(f, values.size());
    Dev<float> src(values.size());
    Dev<std::byte> wire(bytes);
    Dev<unsigned> count(1);
    src.put(values.data(), values.size());
    x::hip::PackArgs a;
    a.wire = wire.p;
    a.source = src.p;
    a.elems = values.size();
    a.invalid = count.p;
    hk(x::hip::enqueue_pack(f, nullptr, a), "pack launch");
    hk(hipDeviceSynchronize(), "pack");
    std::vector<std::byte> out(bytes);
    wire.get(out.data(), bytes);
    unsigned c = 0;
    count.get(&c, 1);
    invalid += c;
    return out;
}

// Device join: out = rank0 + rank1 (or the folded slot when rank1 is empty).
std::vector<float> device_join(Format f, const std::vector<std::byte>& rank0, const std::vector<std::byte>& rank1,
                               std::size_t elems, std::size_t head_elems = 0) {
    Dev<std::byte> r0(rank0.size()), r1(rank1.size());
    Dev<float> out(elems + 1U);
    r0.put(rank0.data(), rank0.size());
    if (!rank1.empty()) r1.put(rank1.data(), rank1.size());
    const float sentinel = from(0x7fc0beefU);
    hk(hipMemcpy(out.p + elems, &sentinel, sizeof(float), hipMemcpyHostToDevice), "sentinel");
    x::hip::PeerSumArgs a;
    a.rank0 = r0.p;
    a.rank1 = rank1.empty() ? nullptr : r1.p;
    a.out = out.p;
    a.elems = elems;
    a.head_elems = head_elems;
    a.head_bytes = x::exchange_segment_bytes(f, head_elems);
    hk(x::hip::enqueue_peer_sum(f, nullptr, a), "join launch");
    hk(hipDeviceSynchronize(), "join");
    std::vector<float> host(elems + 1U);
    out.get(host.data(), elems + 1U);
    require(bits(host[elems]) == 0x7fc0beefU, "join wrote past its last value");
    host.resize(elems);
    return host;
}

std::size_t differences(const std::vector<float>& got, const std::vector<float>& want) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < want.size(); ++i) bad += bits(got[i]) != bits(want[i]) ? 1U : 0U;
    return bad;
}

void formats_and_lengths() {
    Random rng;
    for (const Format f : {Format::f32, Format::f16, Format::bf16, Format::i8b64, Format::i6b64, Format::i4b64}) {
        for (const std::size_t elems : {std::size_t{64}, std::size_t{65}, std::size_t{200}, std::size_t{256}, std::size_t{4096}}) {
            if (!x::exchange_elems_admitted(f, elems)) continue;
            const std::string where = std::string(x::exchange_format_name(f)) + " elems " + std::to_string(elems);
            const auto p0 = partial(rng, elems, f), p1 = partial(rng, elems, f);
            std::vector<std::byte> h0(x::exchange_payload_bytes(f, 1, elems)), h1(h0.size());
            require(x::pack_exchange(f, p0, h0) && x::pack_exchange(f, p1, h1), "host pack " + where);
            unsigned invalid = 0;
            const auto d0 = device_pack(f, p0, invalid), d1 = device_pack(f, p1, invalid);
            require(d0 == h0 && d1 == h1 && invalid == 0, "device pack bytes " + where);
            std::vector<float> want(elems);
            x::exchange_peer_sum(f, h0, h1, want);
            require(differences(device_join(f, h0, h1, elems), want) == 0, "device join " + where);
            // The other rank's view: the same two payloads, rank 0's first (peer_order), so the same bits.
            const auto order = x::peer_order<const std::vector<std::byte>*>(&h1, &h0, 1U);
            require(differences(device_join(f, *order.rank0, *order.rank1, elems), want) == 0, "rank 1 join " + where);
        }
    }
}

void subnormal_witness() {
    constexpr std::uint32_t scale = 0x000108d5U, code = 124U, plain = 0x00010294U;
    const std::size_t bytes = x::exchange_payload_bytes(Format::i8b64, 1, bp::kValues);
    std::vector<std::byte> w0(bytes), w1(bytes);
    bp::write_word<4>(w0.data(), scale);
    bp::write_word<4>(w1.data(), scale);
    for (std::size_t i = bp::kScaleBytes; i < bytes; ++i) w0[i] = static_cast<std::byte>(code);
    const auto got = device_join(Format::i8b64, w0, w1, bp::kValues);
    std::size_t bad = 0;
    for (const float v : got) bad += bits(v) != plain ? 1U : 0U;
    require(bad == 0, "subnormal-scale witness decodes to 0x00010294 on the device");
}

void folded_short_packet() {
    Random rng;
    for (const Format f : {Format::i8b64, Format::i6b64, Format::i4b64}) {
        constexpr std::size_t elems = 65;
        const auto p0 = partial(rng, elems, f), p1 = partial(rng, elems, f);
        std::vector<std::byte> h0(x::exchange_payload_bytes(f, 1, elems)), h1(h0.size());
        require(x::pack_exchange(f, p0, h0) && x::pack_exchange(f, p1, h1), "host pack (folded)");
        std::vector<float> slot(elems);
        x::fold_rows(x::row_fold_for(f), slot.data(), h0.data(), h1.data(), x::RowFoldShape{elems, 0});
        std::vector<std::byte> slot_bytes(elems * sizeof(float));
        std::memcpy(slot_bytes.data(), slot.data(), slot_bytes.size());
        // join_packed's folded branch: admitted by the wire format, read as one FP32 segment of exactly elems values.
        require(x::exchange_elems_admitted(f, elems), "folded join admitted by the wire format");
        require(differences(device_join(Format::f32, slot_bytes, {}, elems), slot) == 0,
                std::string("folded join of 65 values ") + x::exchange_format_name(f));
    }
}

void split_frames() {
    Random rng;
    for (const Format f : {Format::f32, Format::bf16, Format::i8b64, Format::i4b64}) {
        constexpr std::size_t elems = 4096, head = 2048;
        const auto p0 = partial(rng, elems, f), p1 = partial(rng, elems, f);
        unsigned invalid = 0;
        const auto whole0 = device_pack(f, p0, invalid), whole1 = device_pack(f, p1, invalid);
        auto frame0 = device_pack(f, std::vector<float>(p0.begin(), p0.begin() + head), invalid);
        const auto tail0 = device_pack(f, std::vector<float>(p0.begin() + head, p0.end()), invalid);
        frame0.insert(frame0.end(), tail0.begin(), tail0.end());
        require(frame0 == whole0 && invalid == 0, std::string("split pack is the unsplit message ") + x::exchange_format_name(f));
        require(differences(device_join(f, frame0, whole1, elems, head), device_join(f, whole0, whole1, elems)) == 0,
                std::string("split join equals the unsplit join ") + x::exchange_format_name(f));
    }
}

void invalid_counter() {
    std::vector<float> values(bp::kValues, 1.0F);
    values[5] = from(0x7fc00000U);
    unsigned invalid = 0;
    const auto wire = device_pack(Format::i8b64, values, invalid);
    require(invalid != 0, "a NaN in a block format is counted");
    require(static_cast<unsigned>(wire[bp::kScaleBytes + 5]) == 0U, "and encoded as code 0");
    x::hip::PackArgs a;
    a.elems = bp::kValues;
    bool refused = false;
    try {
        (void)x::hip::enqueue_pack(Format::i8b64, nullptr, a);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a packed format without an invalid-value counter is refused");
}

}  // namespace

int main() {
    formats_and_lengths();
    subnormal_witness();
    folded_short_packet();
    split_frames();
    invalid_counter();
    if (failures != 0) {
        std::printf("FAIL: %d exchange join checks\n", failures);
        return 1;
    }
    std::printf("PASS exchange join kernels: pack bytes, joins, rank parity, subnormal witness, folded 65, split frames, counter\n");
    return 0;
}
