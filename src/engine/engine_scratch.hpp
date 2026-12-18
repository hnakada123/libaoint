// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified per-Workspace / per-thread engine scratch directory (`EngineScratch`),
// 64-byte-aligned segmented bump-pointer arena (`ScratchArena`, `ScratchArenaScope`,
// `SmallScratchBuffer`), 64-byte-aligned typed buffer (`AlignedBuffer64`), and
// RAII thread-binding scope (`ScratchScope`).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace libaoint::engine {

inline constexpr std::size_t kScratchAlignment = 64u;

template <class T>
class AlignedBuffer64 {
    static_assert(std::is_trivially_copyable_v<T>,
                  "AlignedBuffer64<T> requires a trivially copyable element type");
    static_assert(alignof(T) <= kScratchAlignment,
                  "AlignedBuffer64<T> alignment exceeds 64 bytes");

public:
    AlignedBuffer64() noexcept = default;
    AlignedBuffer64(const AlignedBuffer64&) = delete;
    AlignedBuffer64& operator=(const AlignedBuffer64&) = delete;

    AlignedBuffer64(AlignedBuffer64&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0u)),
          cap_(std::exchange(other.cap_, 0u))
    {
    }

    AlignedBuffer64& operator=(AlignedBuffer64&& other) noexcept
    {
        if (this != &other) {
            release();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0u);
            cap_ = std::exchange(other.cap_, 0u);
        }
        return *this;
    }

    ~AlignedBuffer64() { release(); }

    void ensure(std::size_t count)
    {
        if (count > cap_) {
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
                throw std::overflow_error("libaoint::engine::AlignedBuffer64: size overflow");
            }
            const std::size_t grown =
                (cap_ <= (std::numeric_limits<std::size_t>::max() / (2u * sizeof(T))))
                    ? (cap_ * 2u)
                    : count;
            const std::size_t next_cap = std::max(count, grown);
            auto* next_ptr = static_cast<T*>(
                ::operator new(next_cap * sizeof(T), std::align_val_t{kScratchAlignment}));
            if (data_ != nullptr) {
                if (size_ > 0) {
                    std::memcpy(next_ptr, data_, size_ * sizeof(T));
                }
                ::operator delete(data_, std::align_val_t{kScratchAlignment});
            }
            data_ = next_ptr;
            cap_ = next_cap;
        }
        size_ = count;
    }

    void release() noexcept
    {
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{kScratchAlignment});
            data_ = nullptr;
            size_ = 0u;
            cap_ = 0u;
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return cap_; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0u;
    std::size_t cap_ = 0u;
};

// Segmented 64-byte-aligned bump-pointer scratch arena for transient per-kernel
// working buffers. Steady-state allocations cost a single pointer bump with
// zero heap traffic and zero strict-aliasing casts.
class ScratchArena {
public:
    struct Mark {
        std::size_t seg_idx = 0u;
        std::size_t offset = 0u;
    };

    ScratchArena() = default;
    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;

    ScratchArena(ScratchArena&& other) noexcept
        : segments_(std::move(other.segments_)),
          cur_seg_(std::exchange(other.cur_seg_, 0u)),
          cur_off_(std::exchange(other.cur_off_, 0u))
    {
    }

    ScratchArena& operator=(ScratchArena&& other) noexcept
    {
        if (this != &other) {
            release();
            segments_ = std::move(other.segments_);
            cur_seg_ = std::exchange(other.cur_seg_, 0u);
            cur_off_ = std::exchange(other.cur_off_, 0u);
        }
        return *this;
    }

    ~ScratchArena() { release(); }

    Mark mark() const noexcept { return Mark{cur_seg_, cur_off_}; }

    void rewind(Mark m) noexcept
    {
        cur_seg_ = m.seg_idx;
        cur_off_ = m.offset;
    }

    void* alloc_bytes(std::size_t bytes)
    {
        if (bytes == 0u) return nullptr;
        if (bytes > std::numeric_limits<std::size_t>::max() - (kScratchAlignment - 1u)) {
            throw std::overflow_error("libaoint::engine::ScratchArena: allocation overflow");
        }
        const std::size_t aligned =
            (bytes + (kScratchAlignment - 1u)) & ~(kScratchAlignment - 1u);

        while (cur_seg_ < segments_.size()) {
            Segment& seg = segments_[cur_seg_];
            if (aligned <= seg.cap - cur_off_) {
                void* p = seg.ptr + cur_off_;
                cur_off_ += aligned;
                return p;
            }
            ++cur_seg_;
            cur_off_ = 0u;
        }

        static constexpr std::size_t kMinSegBytes = 64u * 1024u;
        std::size_t next_cap = std::max(kMinSegBytes, aligned);
        if (!segments_.empty()) {
            const std::size_t prev_cap = segments_.back().cap;
            if (prev_cap <= std::numeric_limits<std::size_t>::max() / 2u) {
                next_cap = std::max(next_cap, prev_cap * 2u);
            }
        }
        auto* mem = static_cast<std::byte*>(
            ::operator new(next_cap, std::align_val_t{kScratchAlignment}));
        segments_.push_back(Segment{mem, next_cap});
        cur_seg_ = segments_.size() - 1u;
        cur_off_ = aligned;
        return mem;
    }

    template <class T>
    T* alloc_uninit(std::size_t count)
    {
        static_assert(std::is_trivially_destructible_v<T>,
                      "ScratchArena::alloc_uninit<T> requires trivially destructible T");
        static_assert(alignof(T) <= kScratchAlignment,
                      "ScratchArena::alloc_uninit<T> alignment exceeds 64 bytes");
        if (count == 0u) return nullptr;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("libaoint::engine::ScratchArena: element count overflow");
        }
        void* raw = alloc_bytes(count * sizeof(T));
        return static_cast<T*>(raw);
    }

    template <class T>
    T* alloc_zeroed(std::size_t count)
    {
        T* ptr = alloc_uninit<T>(count);
        if (ptr != nullptr) {
            std::fill_n(ptr, count, T{});
        }
        return ptr;
    }

    void release() noexcept
    {
        for (Segment& seg : segments_) {
            if (seg.ptr != nullptr) {
                ::operator delete(seg.ptr, std::align_val_t{kScratchAlignment});
            }
        }
        segments_.clear();
        cur_seg_ = 0u;
        cur_off_ = 0u;
    }

private:
    struct Segment {
        std::byte* ptr = nullptr;
        std::size_t cap = 0u;
    };

    std::vector<Segment> segments_;
    std::size_t cur_seg_ = 0u;
    std::size_t cur_off_ = 0u;
};

template <class T>
inline const void* scratch_type_tag() noexcept
{
    static const char kTag = 0;
    return &kTag;
}

enum class ScratchSlot : std::size_t {
    AxisTransformWork = 0,
    AxisRotationHeap,
    PhmdTn,
    PhmdWork,
    EriQuartet,
    EriDeriv,
    DirectRys,
    RysDeriv,
    PhmdPairCache,
    RysPairCache,
    TwoBodyYukawa,
    TwoBodyCore,
    Df2cMultiSp,
    Df3c,
    MdGeneral,
    Md1e,
    Md1eNuclear,
    Md1eOpVop,
    OneElectronPair,
    GridPotential,
    Overlap3c,
    Count,
};

class EngineScratch {
public:
    EngineScratch() = default;
    EngineScratch(const EngineScratch&) = delete;
    EngineScratch& operator=(const EngineScratch&) = delete;

    EngineScratch(EngineScratch&& other) noexcept
        : slots_(other.slots_), arena_(std::move(other.arena_))
    {
        other.slots_.fill(Slot{});
    }

    EngineScratch& operator=(EngineScratch&& other) noexcept
    {
        if (this != &other) {
            release();
            slots_ = other.slots_;
            other.slots_.fill(Slot{});
            arena_ = std::move(other.arena_);
        }
        return *this;
    }

    ~EngineScratch() { release(); }

    ScratchArena& arena() noexcept { return arena_; }

    template <ScratchSlot Id, class T>
    T& get()
    {
        Slot& s = slots_[static_cast<std::size_t>(Id)];
        const void* const tag = scratch_type_tag<T>();
        if (s.ptr == nullptr) [[unlikely]] {
            s.ptr = new T();
            s.destroy = [](void* p) noexcept { delete static_cast<T*>(p); };
            s.type_tag = tag;
        } else if (s.type_tag != tag) [[unlikely]] {
            throw std::logic_error(
                "libaoint::engine::EngineScratch: ScratchSlot type mismatch");
        }
        return *static_cast<T*>(s.ptr);
    }

    template <ScratchSlot Id, class T>
    T* try_get() noexcept
    {
        const Slot& s = slots_[static_cast<std::size_t>(Id)];
        if (s.ptr == nullptr || s.type_tag != scratch_type_tag<T>()) {
            return nullptr;
        }
        return static_cast<T*>(s.ptr);
    }

    void release() noexcept
    {
        for (Slot& s : slots_) {
            if (s.ptr != nullptr) {
                s.destroy(s.ptr);
                s.ptr = nullptr;
                s.destroy = nullptr;
                s.type_tag = nullptr;
            }
        }
        arena_.release();
    }

private:
    struct Slot {
        void* ptr = nullptr;
        void (*destroy)(void*) noexcept = nullptr;
        const void* type_tag = nullptr;
    };

    std::array<Slot, static_cast<std::size_t>(ScratchSlot::Count)> slots_{};
    ScratchArena arena_;
};

extern thread_local EngineScratch* g_bound_engine_scratch;
EngineScratch& default_thread_engine_scratch() noexcept;
void release_thread_engine_scratch() noexcept;

inline EngineScratch& active_engine_scratch() noexcept
{
    EngineScratch* p = g_bound_engine_scratch;
    return (p != nullptr) ? *p : default_thread_engine_scratch();
}

template <ScratchSlot Id, class T>
inline T& engine_scratch_slot()
{
    return active_engine_scratch().get<Id, T>();
}

class ScratchArenaScope {
public:
    explicit ScratchArenaScope(ScratchArena& arena = active_engine_scratch().arena()) noexcept
        : arena_(arena), mark_(arena.mark())
    {
    }
    ScratchArenaScope(const ScratchArenaScope&) = delete;
    ScratchArenaScope& operator=(const ScratchArenaScope&) = delete;
    ~ScratchArenaScope() noexcept { arena_.rewind(mark_); }

    ScratchArena& arena() noexcept { return arena_; }

    template <class T>
    T* alloc_uninit(std::size_t count)
    {
        return arena_.alloc_uninit<T>(count);
    }

    template <class T>
    T* alloc_zeroed(std::size_t count)
    {
        return arena_.alloc_zeroed<T>(count);
    }

private:
    ScratchArena& arena_;
    ScratchArena::Mark mark_;
};

template <class T, std::size_t InlineCap>
class SmallScratchBuffer {
    static_assert(std::is_trivially_destructible_v<T>,
                  "SmallScratchBuffer<T> requires trivially destructible T");
    static_assert(alignof(T) <= kScratchAlignment,
                  "SmallScratchBuffer<T> alignment exceeds 64 bytes");

public:
    SmallScratchBuffer() noexcept = default;
    SmallScratchBuffer(const SmallScratchBuffer&) = delete;
    SmallScratchBuffer& operator=(const SmallScratchBuffer&) = delete;

    explicit SmallScratchBuffer(std::size_t count, ScratchArena& arena)
    {
        resize(count, arena);
    }

    void resize(std::size_t count, ScratchArena& arena)
    {
        size_ = count;
        if (count <= InlineCap) {
            data_ = inline_buf_;
        } else {
            data_ = arena.alloc_uninit<T>(count);
        }
    }

    T* acquire(std::size_t count, ScratchArena& arena)
    {
        resize(count, arena);
        return data_;
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    T& operator[](std::size_t i) noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    std::size_t size_ = 0u;
    T* data_ = inline_buf_;
    alignas(kScratchAlignment) T inline_buf_[InlineCap > 0u ? InlineCap : 1u];
};

class ScratchScope {
public:
    explicit ScratchScope(EngineScratch& scratch) noexcept
        : prev_(g_bound_engine_scratch)
    {
        g_bound_engine_scratch = &scratch;
    }
    ScratchScope(const ScratchScope&) = delete;
    ScratchScope& operator=(const ScratchScope&) = delete;
    ~ScratchScope() noexcept { g_bound_engine_scratch = prev_; }

private:
    EngineScratch* prev_;
};

}  // namespace libaoint::engine
