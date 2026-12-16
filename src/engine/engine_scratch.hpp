// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified per-Workspace / per-thread engine scratch directory (`EngineScratch`)
// and RAII thread-binding scope (`ScratchScope`).
//
// Consolidates all per-thread scratch buffers and primitive-pair caches across
// the integral engine behind a single fixed-slot directory so:
//   1. Each `libaoint::Workspace` owns its own `EngineScratch` and reclaims 100%
//      of its memory when destroyed, while keeping individual engine TUs'
//      internal scratch structs private to their `.cpp` files;
//   2. Direct `Engine` / C-API / internal calls fall back to a single
//      per-thread `default_thread_engine_scratch()` that can be reclaimed on
//      the calling thread via `release_thread_engine_scratch()` (invoked by
//      `libaoint::finalize()`).

#include <array>
#include <cstddef>
#include <stdexcept>

namespace libaoint::engine {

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

    EngineScratch(EngineScratch&& other) noexcept : slots_(other.slots_)
    {
        other.slots_.fill(Slot{});
    }

    EngineScratch& operator=(EngineScratch&& other) noexcept
    {
        if (this != &other) {
            release();
            slots_ = other.slots_;
            other.slots_.fill(Slot{});
        }
        return *this;
    }

    ~EngineScratch() { release(); }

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
    }

private:
    struct Slot {
        void* ptr = nullptr;
        void (*destroy)(void*) noexcept = nullptr;
        const void* type_tag = nullptr;
    };

    std::array<Slot, static_cast<std::size_t>(ScratchSlot::Count)> slots_{};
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
