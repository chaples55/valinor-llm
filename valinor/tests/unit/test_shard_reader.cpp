#include <doctest.h>

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/shard_reader.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace valinor::core;

namespace {

std::filesystem::path make_temp_shard_dir(const char* tag) {
    const auto dir = std::filesystem::temp_directory_path() / (std::string("valinor_shard_reader_") + tag);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t x = seed;
    for (size_t i = 0u; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        out[i] = static_cast<uint8_t>((x >> 24u) ^ (i & 0xFFu));
    }
    return out;
}

} // namespace

TEST_CASE("v1.3.2 AlignedReadBuffer: 4 KiB alignment, reuse without reallocation, move & release") {
    AlignedReadBuffer buf;
    CHECK_FALSE(buf.valid());
    CHECK(buf.capacity() == 0u);
    CHECK(buf.reserve(0u).ok());

    REQUIRE(buf.reserve(100u).ok());
    REQUIRE(buf.valid());
    CHECK(buf.capacity() == 4096u);
    CHECK((reinterpret_cast<uintptr_t>(buf.data()) % AlignedReadBuffer::kAlignment) == 0u);

    // Sentinel byte survives smaller reserve (verifies zero-memset reuse!)
    uint8_t* ptr0 = buf.data();
    ptr0[77] = 0xA5u;
    REQUIRE(buf.reserve(2048u).ok());
    CHECK(buf.data() == ptr0);
    CHECK(buf.data()[77] == 0xA5u);

    // Grow allocates larger aligned buffer
    REQUIRE(buf.reserve(12000u).ok());
    CHECK(buf.capacity() == 12288u);
    CHECK((reinterpret_cast<uintptr_t>(buf.data()) % AlignedReadBuffer::kAlignment) == 0u);

    // Move semantics
    uint8_t* ptr1 = buf.data();
    AlignedReadBuffer moved(std::move(buf));
    CHECK_FALSE(buf.valid());
    CHECK(moved.data() == ptr1);
    CHECK(moved.capacity() == 12288u);

    AlignedReadBuffer moved2;
    moved2 = std::move(moved);
    CHECK_FALSE(moved.valid());
    CHECK(moved2.data() == ptr1);

    moved2.release();
    CHECK_FALSE(moved2.valid());
    CHECK(moved2.capacity() == 0u);
}

TEST_CASE("v1.3.2 DirectShardReader: multi-QD overlapped direct I/O, unaligned offsets, buffered fallback & errors") {
    const auto dir = make_temp_shard_dir("direct_and_buffered");
    const auto p0  = dir / "shard0.bin";
    const auto p1  = dir / "shard1.bin";

    // Create a ~10.2 MiB file with non-sector-aligned tail so chunk_bytes=1MiB exercises QD=8 + EOF tail!
    const size_t n0 = 10u * 1024u * 1024u + 137u;
    const size_t n1 = 9001u;
    const auto data0 = make_pattern(n0, 0x12345678u);
    const auto data1 = make_pattern(n1, 0x9ABCDEF0u);

    RealFileSystem fs;
    REQUIRE(fs.write_all(p0, data0).ok());
    REQUIRE(fs.write_all(p1, data1).ok());

    for (bool force_buf : {false, true}) {
        DirectShardReaderOptions opts{};
        opts.queue_depth    = 8u;
        opts.chunk_bytes    = 1u * 1024u * 1024u; // 10 chunks -> exercises full QD=8 refill loop!
        opts.force_buffered = force_buf;

        DirectShardReader reader({p0, p1}, opts);
        CHECK(reader.shard_count() == 2u);
        AlignedReadBuffer buf;

        // 0-byte read
        auto z = reader.read_range_view(0u, 123u, 0u, buf);
        REQUIRE(z.ok());
        CHECK(z.value().empty());

        // Multi-QD full-file read from unaligned start across unaligned EOF tail
        const uint64_t off_big = 37u;
        const size_t   sz_big  = n0 - static_cast<size_t>(off_big);
        auto big = reader.read_range_view(0u, off_big, sz_big, buf);
        REQUIRE(big.ok());
        REQUIRE(big.value().size() == sz_big);
        CHECK(crc32_ieee(big.value()) == crc32_ieee(std::span<const uint8_t>(data0.data() + off_big, sz_big)));

        // Unaligned sub-sector reads across 4 KiB boundaries
        const std::vector<std::pair<uint64_t, size_t>> slices = {
            {0u, 1u},
            {4095u, 2u},
            {4096u, 4096u},
            {4097u, 8195u},
            {n0 - 513u, 513u},
        };
        for (const auto& [off, len] : slices) {
            auto r = reader.read_range_view(0u, off, len, buf);
            REQUIRE(r.ok());
            REQUIRE(r.value().size() == len);
            CHECK(std::memcmp(r.value().data(), data0.data() + off, len) == 0);
        }

        // Second shard via read_range_into
        std::vector<uint8_t> vec;
        REQUIRE(reader.read_range_into(1u, 123u, n1 - 123u, vec).ok());
        REQUIRE(vec.size() == n1 - 123u);
        CHECK(std::memcmp(vec.data(), data1.data() + 123u, n1 - 123u) == 0);

        // Error paths: out-of-range shard, read past EOF, FaultInjector
        CHECK(reader.read_range_view(5u, 0u, 16u, buf).error_code() == ErrorCode::CorruptFormat);
        CHECK(reader.read_range_view(1u, n1 - 10u, 64u, buf).error_code() == ErrorCode::IoError);
        CHECK(reader.read_range_view(1u, n1 + 4096u, 64u, buf).error_code() == ErrorCode::IoError);
        {
            ScopedFault rf(kFaultIoReadFail, Status::Error(ErrorCode::IoError, "injected shard read fault"));
            CHECK(reader.read_range_view(0u, 0u, 64u, buf).error_code() == ErrorCode::IoError);
        }
    }

    // Missing file returns NotFound
    {
        DirectShardReader bad_reader({dir / "nonexistent.bin"});
        AlignedReadBuffer buf;
        CHECK(bad_reader.read_range_view(0u, 0u, 16u, buf).error_code() == ErrorCode::NotFound);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("v1.3.2 TensorPrefetchQueue: bounded ring ordering, buffer recycling, early stop & error propagation") {
    const auto dir = make_temp_shard_dir("prefetch_queue");
    const auto p0  = dir / "model.bin";
    const size_t n = 4u * 1024u * 1024u + 777u;
    const auto data = make_pattern(n, 0xCAFEBABEu);

    RealFileSystem fs;
    REQUIRE(fs.write_all(p0, data).ok());

    const std::vector<PrefetchRange> ranges = {
        {0u, 0u, 128u},
        {0u, 4095u, 1024u * 1024u + 13u},
        {0u, 1u * 1024u * 1024u + 77u, 1500000u},
        {0u, n - 4099u, 4099u},
    };

    // 1. Normal full consumption with recycling & byte-exact CRC verification
    {
        DirectShardReaderOptions opts{};
        opts.queue_depth = 4u;
        opts.chunk_bytes = 512u * 1024u;
        TensorPrefetchQueue q({p0}, ranges, /*max_inflight_bytes=*/64u * 1024u * 1024u, opts);

        for (size_t i = 0u; i < ranges.size(); ++i) {
            auto item_res = q.pop_next();
            REQUIRE(item_res.ok());
            auto item = std::move(item_res.value());
            REQUIRE(item.view().size() == ranges[i].size);
            CHECK(crc32_ieee(item.view()) ==
                  crc32_ieee(std::span<const uint8_t>(data.data() + ranges[i].offset, ranges[i].size)));
            q.recycle(std::move(item));
        }
        CHECK(q.pop_next().error_code() == ErrorCode::NotFound);
        q.wait_io_done();
        CHECK(q.total_stall_ms() == 0u);
    }

    // 1b. recommended_prefetch_inflight_bytes() returns bounded sane value
    {
        const size_t rec = recommended_prefetch_inflight_bytes();
        CHECK(rec >= size_t{768} * 1024u * 1024u);
        CHECK(rec <= size_t{4096} * 1024u * 1024u);
    }

    // 2. Early stop cancels cleanly without hanging or leaking
    {
        TensorPrefetchQueue q({p0}, ranges, 64u * 1024u * 1024u);
        auto first = q.pop_next();
        REQUIRE(first.ok());
        q.stop();
    }

    // 3. Error item propagates cleanly to consumer
    {
        std::vector<PrefetchRange> bad_ranges = {
            {0u, 0u, 64u},
            {0u, n + 1024u, 64u}, // Past EOF
        };
        TensorPrefetchQueue q({p0}, bad_ranges, 64u * 1024u * 1024u);
        CHECK(q.pop_next().ok());
        CHECK(q.pop_next().error_code() == ErrorCode::IoError);
    }

    // 4. Empty queue returns NotFound immediately
    {
        TensorPrefetchQueue empty_q({p0}, {});
        CHECK(empty_q.pop_next().error_code() == ErrorCode::NotFound);
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
