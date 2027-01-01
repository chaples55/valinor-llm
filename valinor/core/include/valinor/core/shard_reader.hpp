#pragma once

#include "valinor/core/result.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace valinor::core {

// 4 KiB-aligned RAII host byte buffer suitable for Win32 FILE_FLAG_NO_BUFFERING
// direct DMA reads and POSIX pread without std::vector::resize() zero-fill overhead.
class AlignedReadBuffer {
public:
    static constexpr size_t kAlignment = 4096u;

    AlignedReadBuffer() noexcept = default;
    ~AlignedReadBuffer() noexcept;

    AlignedReadBuffer(const AlignedReadBuffer&)            = delete;
    AlignedReadBuffer& operator=(const AlignedReadBuffer&) = delete;

    AlignedReadBuffer(AlignedReadBuffer&& other) noexcept;
    AlignedReadBuffer& operator=(AlignedReadBuffer&& other) noexcept;

    // Ensures at least min_bytes of 4 KiB-aligned backing memory are allocated.
    // Does NOT zero-initialize bytes when reusing existing capacity.
    [[nodiscard]] Status reserve(size_t min_bytes);

    // Releases backing allocation back to the OS immediately.
    void release() noexcept;

    [[nodiscard]] uint8_t* data() noexcept { return data_; }
    [[nodiscard]] const uint8_t* data() const noexcept { return data_; }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool valid() const noexcept { return data_ != nullptr && capacity_ > 0u; }

private:
    uint8_t* data_     = nullptr;
    size_t   capacity_ = 0u;
};

struct DirectShardReaderOptions {
    // Queue depth for Win32 overlapped unbuffered I/O (clamped to [1, 16]).
    uint32_t queue_depth = 8u;
    // Per-request transfer size in bytes (must be a multiple of 4096).
    size_t chunk_bytes = 4u * 1024u * 1024u;
    // When true, skips unbuffered direct I/O and opens shards in buffered sequential mode.
    bool force_buffered = false;
};

// Persistent OS-level per-shard reader optimized for streaming large GGUF tensors:
// - Windows: Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED multi-QD DMA directly into
//   caller's 4 KiB-aligned AlignedReadBuffer (zero bounce memcpy, zero OS file-cache pressure,
//   automatic fallback to FILE_FLAG_SEQUENTIAL_SCAN if unbuffered alignment is unsupported).
// - Linux/POSIX: persistent O_RDONLY fd + POSIX_FADV_SEQUENTIAL + pread() directly into buffer.
class DirectShardReader {
public:
    explicit DirectShardReader(
        std::vector<std::filesystem::path> shard_paths,
        DirectShardReaderOptions opts = {});
    ~DirectShardReader() noexcept;

    DirectShardReader(const DirectShardReader&)            = delete;
    DirectShardReader& operator=(const DirectShardReader&) = delete;

    // Reads [offset, offset + size) from shard_index into buf and returns a view into buf.
    // The returned span remains valid until buf is modified, released, or destroyed.
    [[nodiscard]] Result<std::span<const uint8_t>> read_range_view(
        uint32_t shard_index,
        uint64_t offset,
        size_t size,
        AlignedReadBuffer& buf);

    // Convenience helper copying into a std::vector<uint8_t>.
    [[nodiscard]] Status read_range_into(
        uint32_t shard_index,
        uint64_t offset,
        size_t size,
        std::vector<uint8_t>& out);

    [[nodiscard]] size_t shard_count() const noexcept { return paths_.size(); }
    [[nodiscard]] bool is_unbuffered_active(uint32_t shard_index) const noexcept;

private:
    std::vector<std::filesystem::path> paths_;
    DirectShardReaderOptions           opts_{};
    AlignedReadBuffer                  scratch_buf_{};
#if defined(_WIN32)
    std::vector<void*> handles_;
    std::vector<bool>  unbuffered_;
    std::vector<void*> events_;
    // Small-tensor sequential read-ahead window (256 KiB) coalesces clusters of adjacent
    // norm/bias/SSM metadata tensors into a single direct-I/O read without inflating read bytes.
    AlignedReadBuffer  small_cache_buf_{};
    uint32_t           small_cache_shard_ = UINT32_MAX;
    uint64_t           small_cache_off_   = 0ull;
    size_t             small_cache_len_   = 0u;
#else
    std::vector<int> fds_;
#endif
};

struct PrefetchRange {
    uint32_t shard_index = 0u;
    uint64_t offset      = 0ull;
    size_t   size        = 0u;
};

struct PrefetchedBuffer {
    AlignedReadBuffer buf{};
    size_t            data_offset = 0u;
    size_t            data_size   = 0u;

    [[nodiscard]] std::span<const uint8_t> view() const noexcept {
        if (data_size == 0u || !buf.valid()) {
            return {};
        }
        return std::span<const uint8_t>(buf.data() + data_offset, data_size);
    }
};

// Bounded single-producer / single-consumer background tensor prefetcher.
// Overlaps NVMe direct-I/O reads with GPU allocation, kernel preloading, CPU repacking, and async H2D.
class TensorPrefetchQueue {
public:
    TensorPrefetchQueue(
        std::vector<std::filesystem::path> shard_paths,
        std::vector<PrefetchRange> items,
        size_t max_inflight_bytes = 768u * 1024u * 1024u,
        DirectShardReaderOptions reader_opts = {});
    ~TensorPrefetchQueue() noexcept;

    TensorPrefetchQueue(const TensorPrefetchQueue&)            = delete;
    TensorPrefetchQueue& operator=(const TensorPrefetchQueue&) = delete;

    // Pops the next prefetched item in exact submission order.
    // Returns NotFound once all items have been consumed.
    [[nodiscard]] Result<PrefetchedBuffer> pop_next();

    // Returns a previously popped buffer to the internal pool to avoid OS reallocation.
    void recycle(PrefetchedBuffer&& item) noexcept;

    // Cancels pending background reads and joins the worker thread cleanly.
    void stop() noexcept;

    // Blocks until the producer thread has finished all scheduled I/O reads (or stopped).
    // Safe to call concurrently from another thread (e.g. to sequence a second file on the same SSD).
    void wait_io_done() noexcept;

    [[nodiscard]] uint64_t total_io_ms() const noexcept {
        return total_io_ns_.load(std::memory_order_relaxed) / 1000000ull;
    }

    [[nodiscard]] uint64_t total_stall_ms() const noexcept {
        return total_stall_ns_.load(std::memory_order_relaxed) / 1000000ull;
    }

private:
    void worker_main();
    AlignedReadBuffer acquire_buffer_locked(size_t needed_bytes);

    struct ReadyEntry {
        Status           status = Status::Ok();
        PrefetchedBuffer payload{};
        size_t           accounted_bytes = 0u;
    };

    std::vector<std::filesystem::path> paths_;
    std::vector<PrefetchRange>         items_;
    size_t                             max_inflight_bytes_ = 0u;
    DirectShardReaderOptions           reader_opts_{};

    std::mutex                     mu_;
    std::condition_variable        cv_producer_;
    std::condition_variable        cv_consumer_;
    std::deque<ReadyEntry>         ready_;
    std::vector<AlignedReadBuffer> free_pool_;
    size_t                         inflight_bytes_ = 0u;
    bool                           stop_requested_ = false;
    bool                           producer_done_  = false;
    std::atomic<uint64_t>          total_io_ns_{0ull};
    std::atomic<uint64_t>          total_stall_ns_{0ull};
    std::thread                    worker_;
};

// Computes a smooth RAM-aware in-flight prefetch ring budget (25% of currently available OS RAM,
// clamped to [768 MiB, 4096 MiB]) so background NVMe reads never stall during GPU/arena init
// while minimizing VirtualAlloc zero-page fault overhead and host RAM pressure.
[[nodiscard]] size_t recommended_prefetch_inflight_bytes() noexcept;

} // namespace valinor::core
