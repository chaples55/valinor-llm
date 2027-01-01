#include "valinor/core/shard_reader.hpp"
#include "valinor/core/fault_injector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace valinor::core {

namespace {

inline size_t align_up_4k(size_t v) noexcept {
    constexpr size_t kMask = AlignedReadBuffer::kAlignment - 1u;
    return (v + kMask) & ~kMask;
}

#if defined(_WIN32)
constexpr uint32_t kMaxQueueDepth = 16u;

inline HANDLE to_handle(void* p) noexcept {
    return reinterpret_cast<HANDLE>(p);
}

inline void* from_handle(HANDLE h) noexcept {
    return reinterpret_cast<void*>(h);
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// AlignedReadBuffer
// ---------------------------------------------------------------------------
AlignedReadBuffer::~AlignedReadBuffer() noexcept {
    release();
}

AlignedReadBuffer::AlignedReadBuffer(AlignedReadBuffer&& other) noexcept
    : data_(other.data_), capacity_(other.capacity_) {
    other.data_     = nullptr;
    other.capacity_ = 0u;
}

AlignedReadBuffer& AlignedReadBuffer::operator=(AlignedReadBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_           = other.data_;
        capacity_       = other.capacity_;
        other.data_     = nullptr;
        other.capacity_ = 0u;
    }
    return *this;
}

Status AlignedReadBuffer::reserve(size_t min_bytes) {
    if (min_bytes == 0u) {
        return Status::Ok();
    }
    const size_t alloc_bytes = align_up_4k(min_bytes);
    if (alloc_bytes < min_bytes) {
        return Status::Error(ErrorCode::OutOfMemory, "AlignedReadBuffer: size overflow");
    }
    if (data_ != nullptr && capacity_ >= alloc_bytes) {
        return Status::Ok();
    }
    uint8_t* next_ptr = nullptr;
#if defined(_WIN32)
    next_ptr = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, alloc_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
    void* raw = nullptr;
    if (::posix_memalign(&raw, kAlignment, alloc_bytes) == 0) {
        next_ptr = static_cast<uint8_t*>(raw);
    }
#endif
    if (next_ptr == nullptr) {
        return Status::Error(
            ErrorCode::OutOfMemory,
            "AlignedReadBuffer: failed allocating " + std::to_string(alloc_bytes) + " bytes");
    }
    release();
    data_     = next_ptr;
    capacity_ = alloc_bytes;
    return Status::Ok();
}

void AlignedReadBuffer::release() noexcept {
    if (data_ != nullptr) {
#if defined(_WIN32)
        VirtualFree(data_, 0, MEM_RELEASE);
#else
        std::free(data_);
#endif
        data_     = nullptr;
        capacity_ = 0u;
    }
}

// ---------------------------------------------------------------------------
// DirectShardReader
// ---------------------------------------------------------------------------
DirectShardReader::DirectShardReader(
    std::vector<std::filesystem::path> shard_paths,
    DirectShardReaderOptions opts)
    : paths_(std::move(shard_paths)), opts_(opts) {
    if (opts_.queue_depth == 0u) {
        opts_.queue_depth = 1u;
    } else if (opts_.queue_depth > 16u) {
        opts_.queue_depth = 16u;
    }
    if (opts_.chunk_bytes < AlignedReadBuffer::kAlignment) {
        opts_.chunk_bytes = AlignedReadBuffer::kAlignment;
    } else {
        opts_.chunk_bytes = align_up_4k(opts_.chunk_bytes);
    }
#if defined(_WIN32)
    handles_.assign(paths_.size(), from_handle(INVALID_HANDLE_VALUE));
    unbuffered_.assign(paths_.size(), false);
#else
    fds_.assign(paths_.size(), -1);
#endif
}

DirectShardReader::~DirectShardReader() noexcept {
#if defined(_WIN32)
    for (void* raw_h : handles_) {
        HANDLE h = to_handle(raw_h);
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
    }
    for (void* raw_e : events_) {
        HANDLE ev = to_handle(raw_e);
        if (ev != nullptr && ev != INVALID_HANDLE_VALUE) {
            CloseHandle(ev);
        }
    }
#else
    for (int fd : fds_) {
        if (fd >= 0) {
            ::close(fd);
        }
    }
#endif
}

bool DirectShardReader::is_unbuffered_active(uint32_t shard_index) const noexcept {
#if defined(_WIN32)
    return shard_index < unbuffered_.size() && unbuffered_[shard_index];
#else
    (void)shard_index;
    return false;
#endif
}

Result<std::span<const uint8_t>> DirectShardReader::read_range_view(
    uint32_t shard_index,
    uint64_t offset,
    size_t size,
    AlignedReadBuffer& buf) {
    if (Status fault = FaultInjector::instance().check(kFaultIoReadFail); !fault.ok()) {
        return fault;
    }
    if (shard_index >= paths_.size()) {
        return Status::Error(ErrorCode::CorruptFormat, "DirectShardReader: shard_index out of range");
    }
    if (size == 0u) {
        return std::span<const uint8_t>{};
    }

#if defined(_WIN32)
    HANDLE h = to_handle(handles_[shard_index]);
    if (h == INVALID_HANDLE_VALUE) {
        const std::wstring wpath = paths_[shard_index].wstring();
        if (!opts_.force_buffered) {
            h = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                unbuffered_[shard_index] = true;
            }
        }
        if (h == INVALID_HANDLE_VALUE) {
            h = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_SEQUENTIAL_SCAN,
                nullptr);
            unbuffered_[shard_index] = false;
        }
        if (h == INVALID_HANDLE_VALUE) {
            return Status::Error(
                ErrorCode::NotFound,
                "failed to open shard for read: " + paths_[shard_index].string());
        }
        handles_[shard_index] = from_handle(h);
    }

    if (unbuffered_[shard_index]) {
        constexpr uint64_t kSectorMask    = AlignedReadBuffer::kAlignment - 1u;
        constexpr size_t   kSmallMaxBytes = 256u * 1024u;
        if (size <= kSmallMaxBytes) {
            if (small_cache_shard_ == shard_index &&
                offset >= small_cache_off_ &&
                (offset - small_cache_off_) + size <= small_cache_len_) {
                if (Status st = buf.reserve(size); !st.ok()) {
                    return st;
                }
                const size_t rel = static_cast<size_t>(offset - small_cache_off_);
                std::memcpy(buf.data(), small_cache_buf_.data() + rel, size);
                return std::span<const uint8_t>(buf.data(), size);
            }
            const uint64_t aligned_off = offset & ~kSectorMask;
            const size_t   head_skip   = static_cast<size_t>(offset - aligned_off);
            const size_t   want_win    = std::max<size_t>(kSmallMaxBytes, align_up_4k(head_skip + size));
            if (Status st = small_cache_buf_.reserve(want_win); !st.ok()) {
                return st;
            }
            if (events_.empty()) {
                HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (ev == nullptr) {
                    return Status::Error(ErrorCode::IoError, "DirectShardReader: CreateEventW failed");
                }
                events_.push_back(from_handle(ev));
            }
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>((aligned_off >> 32u) & 0xFFFFFFFFull);
            ov.hEvent     = to_handle(events_[0]);
            ResetEvent(ov.hEvent);
            DWORD got = 0u;
            BOOL ok = ReadFile(h, small_cache_buf_.data(), static_cast<DWORD>(want_win), nullptr, &ov);
            if (!ok && GetLastError() == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(h, &ov, &got, TRUE);
            } else if (ok) {
                ok = GetOverlappedResult(h, &ov, &got, TRUE);
            }
            if (ok && static_cast<size_t>(got) >= head_skip + size) {
                small_cache_shard_ = shard_index;
                small_cache_off_   = aligned_off;
                small_cache_len_   = static_cast<size_t>(got);
                if (Status st = buf.reserve(size); !st.ok()) {
                    return st;
                }
                std::memcpy(buf.data(), small_cache_buf_.data() + head_skip, size);
                return std::span<const uint8_t>(buf.data(), size);
            }
            small_cache_shard_ = UINT32_MAX;
            small_cache_len_   = 0u;
            // Fall through to full error/fallback handling below
        }

        const uint64_t aligned_off = offset & ~kSectorMask;
        const size_t   head_skip   = static_cast<size_t>(offset - aligned_off);
        const size_t   total_need  = head_skip + size;
        const size_t   aligned_len = align_up_4k(total_need);
        if (aligned_len < total_need) {
            return Status::Error(ErrorCode::OutOfMemory, "DirectShardReader: read size overflow");
        }
        if (Status st = buf.reserve(aligned_len); !st.ok()) {
            return st;
        }

        const uint32_t qd = std::min<uint32_t>(
            opts_.queue_depth,
            std::max<uint32_t>(1u, static_cast<uint32_t>((aligned_len + opts_.chunk_bytes - 1u) / opts_.chunk_bytes)));
        while (events_.size() < qd) {
            HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ev == nullptr) {
                return Status::Error(ErrorCode::IoError, "DirectShardReader: CreateEventW failed");
            }
            events_.push_back(from_handle(ev));
        }

        struct IoSlot {
            OVERLAPPED ov{};
            size_t     rel_off   = 0u;
            DWORD      req_bytes = 0u;
            bool       active    = false;
        };
        std::array<IoSlot, kMaxQueueDepth> slots{};
        uint32_t active_count  = 0u;
        size_t   next_rel      = 0u;
        bool     any_completed = false;
        bool     need_fallback = false;
        Status   io_err        = Status::Ok();

        auto cancel_and_drain = [&]() {
            if (active_count == 0u) {
                return;
            }
            (void)CancelIoEx(h, nullptr);
            for (uint32_t i = 0u; i < qd; ++i) {
                if (slots[i].active) {
                    DWORD dummy = 0u;
                    (void)GetOverlappedResult(h, &slots[i].ov, &dummy, TRUE);
                    slots[i].active = false;
                }
            }
            active_count = 0u;
        };

        auto validate_completed = [&](size_t rel_off, DWORD req_bytes, DWORD got) -> bool {
            const size_t want_valid = (rel_off < total_need)
                ? std::min<size_t>(static_cast<size_t>(req_bytes), total_need - rel_off)
                : 0u;
            return static_cast<size_t>(got) >= want_valid;
        };

        auto submit_slot = [&](uint32_t idx) -> bool {
            while (next_rel < aligned_len) {
                const size_t   rel      = next_rel;
                const uint64_t file_off = aligned_off + static_cast<uint64_t>(rel);
                const DWORD    req      = static_cast<DWORD>(std::min<size_t>(opts_.chunk_bytes, aligned_len - rel));
                next_rel += static_cast<size_t>(req);

                auto& sl = slots[idx];
                std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
                sl.ov.Offset     = static_cast<DWORD>(file_off & 0xFFFFFFFFull);
                sl.ov.OffsetHigh = static_cast<DWORD>((file_off >> 32u) & 0xFFFFFFFFull);
                sl.ov.hEvent     = to_handle(events_[idx]);
                sl.rel_off       = rel;
                sl.req_bytes     = req;
                ResetEvent(sl.ov.hEvent);

                const BOOL ok = ReadFile(h, buf.data() + rel, req, nullptr, &sl.ov);
                if (ok) {
                    DWORD got = 0u;
                    if (!GetOverlappedResult(h, &sl.ov, &got, TRUE)) {
                        io_err = Status::Error(
                            ErrorCode::IoError,
                            "GetOverlappedResult failed on shard: " + paths_[shard_index].string());
                        return false;
                    }
                    if (!validate_completed(rel, req, got)) {
                        io_err = Status::Error(
                            ErrorCode::IoError,
                            "unexpected EOF on shard: " + paths_[shard_index].string());
                        return false;
                    }
                    any_completed = true;
                    continue; // Completed synchronously: immediately issue next chunk into this slot!
                }
                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    sl.active = true;
                    ++active_count;
                    return true;
                }
                if (err == ERROR_INVALID_PARAMETER && !any_completed && active_count == 0u) {
                    need_fallback = true;
                    return false;
                }
                io_err = Status::Error(
                    ErrorCode::IoError,
                    (err == ERROR_HANDLE_EOF)
                        ? ("unexpected EOF on shard: " + paths_[shard_index].string())
                        : ("overlapped ReadFile failed on shard: " + paths_[shard_index].string()));
                return false;
            }
            return true;
        };

        for (uint32_t i = 0u; i < qd && next_rel < aligned_len; ++i) {
            if (!submit_slot(i)) {
                cancel_and_drain();
                break;
            }
        }

        while (active_count > 0u && io_err.ok() && !need_fallback) {
            std::array<HANDLE, kMaxQueueDepth>   wait_handles{};
            std::array<uint32_t, kMaxQueueDepth> wait_slots{};
            DWORD n_wait = 0u;
            for (uint32_t i = 0u; i < qd; ++i) {
                if (slots[i].active) {
                    wait_handles[n_wait] = slots[i].ov.hEvent;
                    wait_slots[n_wait]   = i;
                    ++n_wait;
                }
            }
            const DWORD wr = WaitForMultipleObjects(n_wait, wait_handles.data(), FALSE, INFINITE);
            if (wr < WAIT_OBJECT_0 || wr >= WAIT_OBJECT_0 + n_wait) {
                io_err = Status::Error(
                    ErrorCode::IoError,
                    "WaitForMultipleObjects failed on shard: " + paths_[shard_index].string());
                cancel_and_drain();
                break;
            }
            const uint32_t done_idx = wait_slots[wr - WAIT_OBJECT_0];
            DWORD got = 0u;
            const BOOL ok = GetOverlappedResult(h, &slots[done_idx].ov, &got, FALSE);
            slots[done_idx].active = false;
            --active_count;
            if (!ok) {
                const DWORD err = GetLastError();
                if (err == ERROR_INVALID_PARAMETER && !any_completed) {
                    need_fallback = true;
                } else {
                    io_err = Status::Error(
                        ErrorCode::IoError,
                        (err == ERROR_HANDLE_EOF)
                            ? ("unexpected EOF on shard: " + paths_[shard_index].string())
                            : ("overlapped completion failed on shard: " + paths_[shard_index].string()));
                }
                cancel_and_drain();
                break;
            }
            if (!validate_completed(slots[done_idx].rel_off, slots[done_idx].req_bytes, got)) {
                io_err = Status::Error(
                    ErrorCode::IoError,
                    "short range read on shard: " + paths_[shard_index].string());
                cancel_and_drain();
                break;
            }
            any_completed = true;
            if (next_rel < aligned_len) {
                if (!submit_slot(done_idx)) {
                    cancel_and_drain();
                    break;
                }
            }
        }

        if (!need_fallback) {
            if (!io_err.ok()) {
                return io_err;
            }
            return std::span<const uint8_t>(buf.data() + head_skip, size);
        }

        // Volume rejected 4 KiB unbuffered alignment -> reopen buffered sequential handle cleanly
        CloseHandle(h);
        h = CreateFileW(
            paths_[shard_index].wstring().c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        handles_[shard_index]    = from_handle(h);
        unbuffered_[shard_index] = false;
        if (h == INVALID_HANDLE_VALUE) {
            return Status::Error(
                ErrorCode::NotFound,
                "failed to reopen shard for buffered read: " + paths_[shard_index].string());
        }
    }

    // Buffered Win32 FILE_FLAG_SEQUENTIAL_SCAN path
    if (Status st = buf.reserve(size); !st.ok()) {
        return st;
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        return Status::Error(ErrorCode::IoError, "seek failed on shard: " + paths_[shard_index].string());
    }
    size_t dst_pos = 0u;
    while (dst_pos < size) {
        const DWORD want = static_cast<DWORD>(std::min<size_t>(opts_.chunk_bytes, size - dst_pos));
        DWORD got = 0u;
        if (!ReadFile(h, buf.data() + dst_pos, want, &got, nullptr) || got == 0u) {
            return Status::Error(
                ErrorCode::IoError,
                "short range read on shard: " + paths_[shard_index].string());
        }
        dst_pos += static_cast<size_t>(got);
    }
    return std::span<const uint8_t>(buf.data(), size);
#else
    int& fd = fds_[shard_index];
    if (fd < 0) {
        fd = ::open(paths_[shard_index].c_str(), O_RDONLY);
        if (fd < 0) {
            return Status::Error(
                ErrorCode::NotFound,
                "failed to open shard for read: " + paths_[shard_index].string());
        }
#if defined(POSIX_FADV_SEQUENTIAL)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    }
    if (Status st = buf.reserve(size); !st.ok()) {
        return st;
    }
    size_t dst_pos = 0u;
    while (dst_pos < size) {
        const size_t  want = std::min<size_t>(opts_.chunk_bytes, size - dst_pos);
        const ssize_t got  = ::pread(
            fd,
            buf.data() + dst_pos,
            want,
            static_cast<off_t>(offset + dst_pos));
        if (got < 0) {
            if (errno == EINTR) continue;
            return Status::Error(
                ErrorCode::IoError,
                "pread failed on shard: " + paths_[shard_index].string());
        }
        if (got == 0) {
            return Status::Error(
                ErrorCode::IoError,
                "short range read on shard: " + paths_[shard_index].string());
        }
        dst_pos += static_cast<size_t>(got);
    }
    return std::span<const uint8_t>(buf.data(), size);
#endif
}

Status DirectShardReader::read_range_into(
    uint32_t shard_index,
    uint64_t offset,
    size_t size,
    std::vector<uint8_t>& out) {
    auto view_res = read_range_view(shard_index, offset, size, scratch_buf_);
    if (!view_res.ok()) {
        return view_res.status();
    }
    const auto view = view_res.value();
    out.resize(view.size());
    if (!view.empty()) {
        std::memcpy(out.data(), view.data(), view.size());
    }
    return Status::Ok();
}

// ---------------------------------------------------------------------------
// TensorPrefetchQueue
// ---------------------------------------------------------------------------
TensorPrefetchQueue::TensorPrefetchQueue(
    std::vector<std::filesystem::path> shard_paths,
    std::vector<PrefetchRange> items,
    size_t max_inflight_bytes,
    DirectShardReaderOptions reader_opts)
    : paths_(std::move(shard_paths)),
      items_(std::move(items)),
      max_inflight_bytes_(std::max<size_t>(64u * 1024u * 1024u, max_inflight_bytes)),
      reader_opts_(reader_opts) {
    if (items_.empty()) {
        producer_done_ = true;
        return;
    }
    worker_ = std::thread([this]() { worker_main(); });
}

TensorPrefetchQueue::~TensorPrefetchQueue() noexcept {
    stop();
}

void TensorPrefetchQueue::stop() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_requested_ = true;
    }
    cv_producer_.notify_all();
    cv_consumer_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    std::lock_guard<std::mutex> lk(mu_);
    producer_done_  = true;
    ready_.clear();
    free_pool_.clear();
    inflight_bytes_ = 0u;
    cv_consumer_.notify_all();
}

void TensorPrefetchQueue::wait_io_done() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    cv_consumer_.wait(lk, [&]() { return producer_done_ || stop_requested_; });
}

AlignedReadBuffer TensorPrefetchQueue::acquire_buffer_locked(size_t needed_bytes) {
    if (free_pool_.empty()) {
        return AlignedReadBuffer{};
    }
    // Prefer the smallest buffer that already satisfies needed_bytes to avoid re-allocating
    // large buffers for small norm/bias tensors while keeping large buffers reusable for MoE.
    size_t best_fit = free_pool_.size();
    for (size_t i = 0u; i < free_pool_.size(); ++i) {
        if (free_pool_[i].capacity() >= needed_bytes) {
            if (best_fit == free_pool_.size() || free_pool_[i].capacity() < free_pool_[best_fit].capacity()) {
                best_fit = i;
            }
        }
    }
    if (best_fit != free_pool_.size()) {
        AlignedReadBuffer out = std::move(free_pool_[best_fit]);
        free_pool_.erase(free_pool_.begin() + static_cast<std::ptrdiff_t>(best_fit));
        return out;
    }
    // Otherwise grow the smallest pooled buffer so we don't churn multiple giant buffers.
    size_t smallest = 0u;
    for (size_t i = 1u; i < free_pool_.size(); ++i) {
        if (free_pool_[i].capacity() < free_pool_[smallest].capacity()) {
            smallest = i;
        }
    }
    AlignedReadBuffer out = std::move(free_pool_[smallest]);
    free_pool_.erase(free_pool_.begin() + static_cast<std::ptrdiff_t>(smallest));
    return out;
}

void TensorPrefetchQueue::worker_main() {
    DirectShardReader reader(paths_, reader_opts_);
    constexpr size_t kMaxReadyItems = 1024u;

    for (const auto& item : items_) {
        AlignedReadBuffer buf;
        const size_t est_bytes = std::max<size_t>(AlignedReadBuffer::kAlignment, align_up_4k(item.size + 4096u));
        {
            std::unique_lock<std::mutex> lk(mu_);
            const auto can_proceed = [&]() {
                if (stop_requested_) {
                    return true;
                }
                if (ready_.empty()) {
                    return true; // Always allow at least 1 in-flight item even if item > budget
                }
                return ready_.size() < kMaxReadyItems && (inflight_bytes_ + est_bytes <= max_inflight_bytes_);
            };
            if (!can_proceed()) {
                const auto ts0 = std::chrono::steady_clock::now();
                cv_producer_.wait(lk, can_proceed);
                const auto st_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - ts0).count());
                total_stall_ns_.fetch_add(st_ns, std::memory_order_relaxed);
            }
            if (stop_requested_) {
                break;
            }
            buf = acquire_buffer_locked(est_bytes);
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto res = reader.read_range_view(item.shard_index, item.offset, item.size, buf);
        const auto dt_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        total_io_ns_.fetch_add(dt_ns, std::memory_order_relaxed);

        ReadyEntry entry{};
        if (!res.ok()) {
            entry.status = res.status();
        } else {
            const auto span = res.value();
            entry.payload.data_size   = span.size();
            entry.payload.data_offset = (!span.empty() && buf.valid())
                ? static_cast<size_t>(span.data() - buf.data())
                : 0u;
            entry.payload.buf         = std::move(buf);
            entry.accounted_bytes     = entry.payload.buf.capacity();
        }

        const bool failed = !entry.status.ok();
        {
            std::lock_guard<std::mutex> lk(mu_);
            inflight_bytes_ += entry.accounted_bytes;
            ready_.push_back(std::move(entry));
        }
        cv_consumer_.notify_one();
        if (failed) {
            break;
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        producer_done_ = true;
    }
    cv_consumer_.notify_all();
}

Result<PrefetchedBuffer> TensorPrefetchQueue::pop_next() {
    ReadyEntry entry{};
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_consumer_.wait(lk, [&]() { return !ready_.empty() || producer_done_; });
        if (ready_.empty()) {
            return Status::Error(ErrorCode::NotFound, "TensorPrefetchQueue: end of stream");
        }
        entry = std::move(ready_.front());
        ready_.pop_front();
        if (inflight_bytes_ >= entry.accounted_bytes) {
            inflight_bytes_ -= entry.accounted_bytes;
        } else {
            inflight_bytes_ = 0u;
        }
    }
    cv_producer_.notify_one();
    if (!entry.status.ok()) {
        return entry.status;
    }
    return std::move(entry.payload);
}

void TensorPrefetchQueue::recycle(PrefetchedBuffer&& item) noexcept {
    if (!item.buf.valid()) {
        return;
    }
    AlignedReadBuffer drop_buf;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Cap retained pool to 6 buffers so excess startup-burst buffers are freed progressively
        // during streaming instead of creating a VirtualFree TLB-shootdown spike at stop().
        if (!stop_requested_ && free_pool_.size() < 10u) {
            free_pool_.push_back(std::move(item.buf));
        } else {
            drop_buf = std::move(item.buf);
        }
    }
    cv_producer_.notify_one();
}

size_t recommended_prefetch_inflight_bytes() noexcept {
    constexpr size_t kMiB      = size_t{1024} * size_t{1024};
    constexpr size_t kMinBytes = size_t{768} * kMiB;
    constexpr size_t kMaxBytes = size_t{4096} * kMiB;
    uint64_t avail_bytes = 0ull;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        avail_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    }
#else
    const long pages = ::sysconf(_SC_AVPHYS_PAGES);
    const long ps    = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && ps > 0) {
        avail_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(ps);
    }
#endif
    if (avail_bytes == 0ull) {
        return size_t{1024} * kMiB;
    }
    const uint64_t quarter = avail_bytes / 4ull;
    if (quarter <= kMinBytes) {
        return kMinBytes;
    }
    if (quarter >= kMaxBytes) {
        return kMaxBytes;
    }
    return static_cast<size_t>(quarter);
}

} // namespace valinor::core
