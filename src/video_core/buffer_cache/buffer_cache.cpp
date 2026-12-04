// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <magic_enum/magic_enum.hpp>
#include <xxhash.h>

#include "common/alignment.h"
#include "core/debug_state.h"
#include "core/memory/kernel.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/buffer_cache/memory_tracker.h"
#include "video_core/buffer_cache/readback_range.h"
#include "video_core/buffer_cache/region_definitions.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/texture_cache/texture_cache.h"

#include <vk_mem_alloc.h>

namespace VideoCore {

static constexpr size_t GDS_BUFFER_SIZE = 64_KB;
static constexpr size_t NULL_INDEX_BUFFER_SIZE = 16;
static constexpr size_t STREAM_BUFFER_SIZE = 128_MB;
constexpr std::optional<u32> CmaskColorExpandedValue(u32 num_samples) {
    switch (num_samples) {
    case 1:
        return 0xFFFFFFFF;
    case 2:
        return 0xDDDDDDDD;
    case 4:
        return 0xEEEEEEEE;
    case 8:
        return 0xFFFFFFFF;
    default:
        return 0;
    }
}
static_assert(CmaskColorExpandedValue(1) == 0xFFFFFFFF);
static_assert(CmaskColorExpandedValue(2) == 0xDDDDDDDD);
static_assert(CmaskColorExpandedValue(4) == 0xEEEEEEEE);
static_assert(CmaskColorExpandedValue(8) == 0xFFFFFFFF);

static constexpr auto ARENA_USAGE =
    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst |
    vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eStorageBuffer |
    vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
    vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress;

std::optional<u32> FindMemoryType(const vk::PhysicalDeviceMemoryProperties& properties,
                                  vk::MemoryPropertyFlags wanted, u32 memory_type_bits) {
    for (u32 i = 0; i < properties.memoryTypeCount; ++i) {
        if (((memory_type_bits >> i) & 1) == 0) {
            continue;
        }
        const auto flags = properties.memoryTypes[i].propertyFlags;
        if ((flags & wanted) == wanted) {
            return i;
        }
    }
    return std::nullopt;
}

BufferCache::BufferCache(const Vulkan::Instance& instance_, Vulkan::Scheduler& scheduler_,
                         Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                         TextureCache& texture_cache_, PageManager& tracker)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_},
      staging_pool{runtime_.GetStagingPool()}, liverpool{liverpool_},
      memory{Core::Memory::Instance()}, texture_cache{texture_cache_},
      memory_tracker{std::make_unique<MemoryTracker>(tracker)},
      stream_buffer{instance, scheduler, MemoryType::Stream, STREAM_BUFFER_SIZE},
      gds_buffer{instance, 0, GDS_BUFFER_SIZE, MemoryType::Stream, "GDS Buffer"},
      memory_semaphore{instance} {
    const vk::BufferCreateInfo probe_ci = {
        .flags =
            vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency,
        .size = ARENA_PAGE_SIZE,
        .usage = SupportedUsage(instance, ARENA_USAGE),
        .sharingMode = vk::SharingMode::eExclusive,
    };
    const vk::DeviceBufferMemoryRequirements req_info = {
        .pCreateInfo = &probe_ci,
    };
    const auto device = instance.GetDevice();
    const auto reqs = device.getBufferMemoryRequirements(req_info).memoryRequirements;
    block_size = Common::AlignUp(std::max<u64>(reqs.alignment, MIN_BLOCK_SIZE), reqs.alignment);
    ASSERT_MSG(std::popcount(block_size) == 1, "Sparse block size {} is not a power of 2",
               block_size);
    block_shift = std::bit_width(block_size) - 1;
    blocks_per_arena_page = ARENA_PAGE_SIZE / block_size;
    blocks_per_arena_page_shift = ARENA_PAGE_BITS - block_shift;
    arena_memory_type_index =
        FindMemoryType(instance.GetMemoryProperties(), vk::MemoryPropertyFlagBits::eDeviceLocal,
                       reqs.memoryTypeBits)
            .value();

    const u64 bda_pagetable_size =
        (blocks_per_arena_page * NUM_ARENA_PAGES) * sizeof(vk::DeviceAddress);
    fault_manager = std::make_unique<FaultManager>(instance, scheduler, *this, block_shift,
                                                   blocks_per_arena_page * NUM_ARENA_PAGES);
    bda_pagetable_buffer = std::make_unique<Buffer>(
        instance, 0, bda_pagetable_size, MemoryType::DeviceLocal, "BDA Page Table Buffer");
    runtime.FillBuffer(bda_pagetable_buffer.get(), 0u, bda_pagetable_size, 0u);
    if (!instance.IsMaintenance6Supported()) {
        null_index_buffer = std::make_unique<Buffer>(instance, 0, NULL_INDEX_BUFFER_SIZE,
                                                     MemoryType::DeviceLocal, "Null Index Buffer");
        runtime.FillBuffer(null_index_buffer.get(), 0u, NULL_INDEX_BUFFER_SIZE, 0u);
    }
}

BufferCache::~BufferCache() = default;

void BufferCache::TickFrame() {
    if (std::exchange(fault_process_pending, false)) {
        fault_manager->ProcessFaultBuffer();
    }
    ReleaseUnmappedMemory();
}

void BufferCache::MapMemory(VAddr addr, u64 size) {
    InvalidateImageReadbacks(addr, size);
    std::scoped_lock lock{unmapped_mutex};
    unmapped_ranges.Subtract(addr, size);
}

void BufferCache::UnmapMemory(VAddr addr, u64 size) {
    InvalidateImageReadbacks(addr, size);
    std::scoped_lock lock{unmapped_mutex};
    unmapped_ranges.Add(addr, size);
    release_pending = true;
}

bool BufferCache::IsFullyUnmapped(VAddr addr, u64 size) {
    std::scoped_lock lock{unmapped_mutex};
    return unmapped_ranges.Contains(addr, size);
}

void BufferCache::ReleaseUnmappedMemory() {
    {
        std::scoped_lock lock{unmapped_mutex};
        if (!release_pending) {
            return;
        }
    }

    // Retire the previous commands and callbacks before changing residency.
    // In particular, old BDA addresses may still refer to migrated arenas.
    scheduler.Finish();
    scheduler.PopPendingOperations();
    // A completed DMA-fault callback may have recorded new binds. Submit those on
    // the next normal flush before attempting to release their backing.
    if (!pending_binds.empty()) {
        return;
    }
    IntervalList<Backing> released;
    std::vector<vk::DeviceMemory> allocations;
    {
        std::scoped_lock lock{unmapped_mutex};
        release_pending = false;
        unmapped_ranges.ForEach([&](VAddr start, VAddr end) {
            const u64 first = Common::AlignUp(start, block_size) >> block_shift;
            const u64 last = end >> block_shift;
            resident_ranges.ForEachInRange(first, last, [&](const Backing& backing) {
                released.Add(backing.SubRange(std::max(first, backing.start),
                                              std::min(last, backing.end)));
            });
        });
        for (const Backing& range : released) {
            const VAddr addr = range.start << block_shift;
            const u64 size = (range.end - range.start) << block_shift;
            UnmarkRegionAsGpuModified(addr, size, true);
            resident_ranges.Subtract(range.start, range.end);
            auto it = backing_blocks.find(static_cast<VkDeviceMemory>(range.memory));
            ASSERT(it != backing_blocks.end() && it->second >= range.end - range.start);
            it->second -= range.end - range.start;
            if (it->second == 0) {
                allocations.push_back(range.memory);
                backing_blocks.erase(it);
            }
        }
    }

    if (released.Empty()) {
        return;
    }

    // No guest command is recorded until the unbind is complete. The subsequent
    // BDA clear is ordered before the next guest command on this same GPU thread.
    // Unbind every arena alias, not merely the current address_space entry. Unbinding
    // a previously unbound portion is harmless; old BDA addresses cannot survive.
    std::vector<ArenaBinds> unbinds;
    for (const auto& arena : arenas) {
        ArenaBinds entry{.arena = &arena};
        const u64 first = arena.cpu_addr >> block_shift;
        const u64 last = (arena.cpu_addr + arena.size_bytes) >> block_shift;
        released.ForEachInRange(first, last, [&](const Backing& range) {
            const u64 start = std::max(first, range.start);
            const u64 end = std::min(last, range.end);
            entry.binds.emplace_back(vk::SparseMemoryBind{
                .resourceOffset = (start - first) << block_shift,
                .size = (end - start) << block_shift,
            });
        });
        if (!entry.binds.empty()) {
            unbinds.push_back(std::move(entry));
        }
    }
    std::vector<vk::SparseBufferMemoryBindInfo> binds;
    binds.reserve(unbinds.size());
    for (const auto& entry : unbinds) {
        binds.emplace_back(vk::SparseBufferMemoryBindInfo{
            .buffer = entry.arena->Handle(),
            .bindCount = static_cast<u32>(entry.binds.size()),
            .pBinds = entry.binds.data(),
        });
    }
    const u64 tick = memory_semaphore.NextTick();
    const auto semaphore = memory_semaphore.Handle();
    const vk::TimelineSemaphoreSubmitInfo timeline{
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &tick,
    };
    const vk::BindSparseInfo info{
        .pNext = &timeline,
        .bufferBindCount = static_cast<u32>(binds.size()),
        .pBufferBinds = binds.data(),
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &semaphore,
    };
    {
        std::scoped_lock lock{Vulkan::Scheduler::submit_mutex};
        const auto result = instance.GetGraphicsQueue().bindSparse(info);
        ASSERT_MSG(result == vk::Result::eSuccess, "Sparse unbind failed");
    }
    memory_semaphore.Wait(tick);
    for (const Backing& range : released) {
        runtime.FillBuffer(bda_pagetable_buffer.get(), range.start * sizeof(vk::DeviceAddress),
                           (range.end - range.start) * sizeof(vk::DeviceAddress), 0);
    }
    for (const auto allocation : allocations) {
        instance.GetDevice().freeMemory(allocation);
    }
}

void BufferCache::InvalidateMemory(VAddr device_addr, u64 size, bool assume_locks) {
    constexpr u64 AddressLimit = u64{1} << ADDRESS_SPACE_BITS;
    if (size == 0 || device_addr >= AddressLimit || size > AddressLimit - device_addr) {
        return;
    }
    if (!memory_tracker->ReadbacksEnabled()) {
        const auto start = device_addr - device_addr % BYTES_PER_PAGE;
        const auto end = Common::AlignUp(device_addr + size, u64{BYTES_PER_PAGE});
        UnmarkRegionAsGpuModified(start, end - start, true);
        return;
    }
    memory_tracker->InvalidateRegion(device_addr, size, [this, device_addr, size, assume_locks] {
        ReadMemory(device_addr, size, true, false, assume_locks);
    });
    InvalidateImageReadbacks(device_addr, size);
}

void BufferCache::UnmarkRegionAsGpuModified(VAddr device_addr, u64 size, bool is_write) {
    constexpr u64 AddressLimit = u64{1} << ADDRESS_SPACE_BITS;
    if (size == 0 || device_addr >= AddressLimit || size > AddressLimit - device_addr) {
        return;
    }
    std::scoped_lock lock{gpu_write_mutex};
    pending_image_readbacks.Invalidate(device_addr, size);
    gpu_modified_ranges.Discard(device_addr, size);
    const auto first = device_addr - device_addr % BYTES_PER_PAGE;
    const auto last = Common::AlignUp(device_addr + size, u64{BYTES_PER_PAGE});
    // A partial image update makes its CPU bytes newer, but other bytes in
    // the same page may still be GPU-owned. Keep their read protection.
    if (is_write) {
        memory_tracker->MarkRegionAsCpuModified(first, last - first);
    }
    gpu_modified_ranges.ForEachCleanPage(first, last - first, BYTES_PER_PAGE,
        [&](VAddr start, u64 length) {
            memory_tracker->UnmarkRegionAsGpuModified(start, length, is_write);
        });
}

PendingImageReadbacks::Ticket BufferCache::BeginImageReadback(VAddr addr, u64 size) {
    std::scoped_lock lock{gpu_write_mutex};
    constexpr u64 AddressLimit = u64{1} << ADDRESS_SPACE_BITS;
    if (size == 0 || addr >= AddressLimit || size > AddressLimit - addr) {
        return {};
    }
    return pending_image_readbacks.Begin(addr, size);
}

void BufferCache::InvalidateImageReadbacks(VAddr addr, u64 size) {
    constexpr u64 AddressLimit = u64{1} << ADDRESS_SPACE_BITS;
    if (size == 0 || addr >= AddressLimit || size > AddressLimit - addr) {
        return;
    }
    std::scoped_lock lock{gpu_write_mutex};
    pending_image_readbacks.Invalidate(addr, size);
}

void BufferCache::CompleteImageReadback(const PendingImageReadbacks::Ticket& ticket,
                                        VAddr addr, const u8* data, bool discard_buffer_cache) {
    std::scoped_lock lock{gpu_write_mutex};
    RangeSet changed_pages;
    pending_image_readbacks.Complete(ticket, [&](VAddr first, VAddr last) {
        // Use page-sized copies: TryWriteBacking returns true if ANY bytes
        // were mapped, not if an entire multi-page transfer was written.
        bool written = false;
        for (VAddr start = first; start < last;) {
            const VAddr end = std::min<VAddr>(last, start + BYTES_PER_PAGE - start % BYTES_PER_PAGE);
            if (memory->TryWriteBacking(std::bit_cast<u8*>(start), data + start - addr, end - start)) {
                written = true;
                if (discard_buffer_cache) {
                    gpu_modified_ranges.Discard(start, end - start);
                    changed_pages.Add(start - start % BYTES_PER_PAGE, BYTES_PER_PAGE);
                }
            }
            start = end;
        }
        return written;
    });
    changed_pages.ForEach([&](VAddr first, VAddr last) {
        memory_tracker->MarkRegionAsCpuModified(first, last - first);
        gpu_modified_ranges.ForEachCleanPage(first, last - first, BYTES_PER_PAGE,
            [&](VAddr start, u64 size) {
                memory_tracker->UnmarkRegionAsGpuModified(start, size, true);
            });
    });
}

void BufferCache::ReadMemory(VAddr device_addr, u64 size, bool is_write, bool async,
                             bool assume_locks) {
    constexpr u64 AddressLimit = u64{1} << ADDRESS_SPACE_BITS;
    if (size == 0 || device_addr >= AddressLimit || size > AddressLimit - device_addr) {
        return;
    }
    // CPU faults need only their own pages. Let the faulting thread wait for the
    // submitted timeline value instead of stalling the command processor. Publish
    // deferred copies on the GPU thread, in the normal callback order.
    if (!assume_locks && !is_write && !async &&
        size <= BYTES_PER_PAGE - device_addr % BYTES_PER_PAGE) {
        u64 tick = 0;
        liverpool->SendCommand<true>([&] {
            if (!memory_tracker->IsRegionGpuModified(device_addr, size)) {
                return;
            }
            const auto block = device_addr >> block_shift;
            const auto* arena = GetArena(block, block);
            const auto range = GetReadbackRange(device_addr, size, arena->cpu_addr,
                                               arena->cpu_addr + arena->size_bytes, true);
            if (range.end > range.start &&
                DownloadMemory(arena, range.start, range.end - range.start, true)) {
                tick = scheduler.CurrentTick();
                scheduler.Flush();
            }
        });
        if (tick != 0) {
            // Flush above has already submitted this tick. Waiting directly on the
            // timeline cannot record or submit commands from the CPU fault thread.
            scheduler.GetWorkSemaphore()->Wait(tick);
        }
        bool still_dirty = false;
        liverpool->SendCommand<true>([&] {
            scheduler.PopPendingOperations();
            still_dirty = memory_tracker->IsRegionGpuModified(device_addr, size);
        });
        if (!still_dirty) {
            return;
        }
        // A later GPU write can supersede the snapshot while the CPU waits. Fall
        // back to a synchronous readback rather than exposing stale backing data.
    }

    const auto flush_request = [this, device_addr, size, is_write, async] {
        // RegionManager tracks dirty state at 4 KiB page granularity.
        static_assert(BYTES_PER_PAGE == 4096);
        ForEachReadbackChunk(device_addr, size, ARENA_PAGE_SIZE, u64{1} << ADDRESS_SPACE_BITS,
            [&](VAddr addr, u64 length) {
                if (!memory_tracker->IsRegionGpuModified(addr, length)) {
                    return;
                }
                const u64 block = addr >> block_shift;
                const auto* arena = GetArena(block, block);
                const auto range = GetReadbackRange(addr, length, arena->cpu_addr,
                                                    arena->cpu_addr + arena->size_bytes, async);
                if (range.end > range.start) {
                    DownloadMemory(arena, range.start, range.end - range.start, async);
                }
            });
        if (is_write) {
            memory_tracker->MarkRegionAsCpuModified(device_addr, size);
        }
    };
    if (assume_locks) {
        flush_request();
    } else {
        liverpool->SendCommand<true>(std::move(flush_request));
    }
}

bool BufferCache::DownloadMemory(const Buffer* arena, VAddr device_addr, u64 size, bool async) {
    boost::container::small_vector<vk::BufferCopy, 1> copies;
    u64 total_size_bytes = 0;
    const VAddr arena_base = arena->cpu_addr;
    u64 snapshot;
    {
        std::scoped_lock lock{gpu_write_mutex};
        snapshot = gpu_modified_ranges.Capture();
        const auto add_download = [&](VAddr start, VAddr end) {
            const u64 new_offset = start - arena_base;
            const u64 new_size = end - start;
            copies.push_back(vk::BufferCopy{
                .srcOffset = new_offset,
                .dstOffset = total_size_bytes,
                .size = new_size,
            });
            // Align up to avoid cache conflicts
            constexpr u64 align = 64ULL;
            constexpr u64 mask = ~(align - 1ULL);
            total_size_bytes += (new_size + align - 1) & mask;
        };
        gpu_modified_ranges.ForEachInRange(device_addr, size, add_download);
    }
    if (total_size_bytes == 0) {
        std::scoped_lock lock{gpu_write_mutex};
        gpu_modified_ranges.ForEachCleanPage(device_addr, size, BYTES_PER_PAGE,
            [&](VAddr start, u64 length) {
                memory_tracker->UnmarkRegionAsGpuModified(start, length, false);
            });
        return false;
    }
    const auto download =
        staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 16, async);
    for (auto& copy : copies) {
        copy.dstOffset += download.offset;
    }
    runtime.CopyBuffer(arena, download.buffer, copies);

    const auto write_data = [this, arena_base, download, async, snapshot,
                             copies = std::move(copies)] {
        download.Invalidate();
        {
            std::scoped_lock lock{gpu_write_mutex};
            RangeSet retired_pages;
            for (const auto& copy : copies) {
                const VAddr copy_start = arena_base + copy.srcOffset;
                gpu_modified_ranges.Consume(copy_start, copy.size, snapshot,
                    [&](VAddr start, VAddr end) {
                        const auto src_offset = copy.dstOffset - download.offset + start - copy_start;
                        memory->TryWriteBacking(std::bit_cast<u8*>(start),
                                                download.mapped + src_offset, end - start);
                        const auto first = start - start % BYTES_PER_PAGE;
                        const auto last = end + (BYTES_PER_PAGE - end % BYTES_PER_PAGE) % BYTES_PER_PAGE;
                        retired_pages.Add(first, last - first);
                    });
            }
            // Only pages actually retired by this readback can be unprotected. A stale
            // completion must not alter the state of an unmapped or re-mapped page.
            retired_pages.ForEach([&](VAddr first, VAddr last) {
                gpu_modified_ranges.ForEachCleanPage(first, last - first, BYTES_PER_PAGE,
                    [&](VAddr start, u64 length) {
                        memory_tracker->UnmarkRegionAsGpuModified(start, length, false);
                    });
            });
        }

        if (async) {
            staging_pool.FreeDeferred(download);
        }
    };

    if (async) {
        scheduler.DeferOperation(std::move(write_data));
    } else {
        scheduler.Finish();
        // Retire earlier deferred copies before publishing this synchronous snapshot.
        scheduler.PopPendingOperations();
        write_data();
    }
    return true;
}

std::pair<const Buffer*, u64> BufferCache::ObtainBuffer(VAddr device_addr, u32 size,
                                                        ObtainBufferFlags flags) {
    const bool is_written = True(flags & ObtainBufferFlags::IsWritten);
    const bool is_texel_buffer = True(flags & ObtainBufferFlags::IsTexelBuffer);
    const bool skip_stream_buffer = True(flags & ObtainBufferFlags::IgnoreStreamBuffer);
    // For read-only buffers use device local stream buffer to reduce renderpass breaks.
    if (!is_written && !skip_stream_buffer && size <= STREAM_THRESHOLD &&
        !IsRegionGpuModified(device_addr, size)) {
        const auto [data, offset] = stream_buffer.Map(size, instance.UniformMinAlignment());
        memory->CopySparseMemory(device_addr, data, size);
        stream_buffer.Commit();
        return {&stream_buffer, offset};
    }
    const u64 first_block = device_addr >> block_shift;
    const u64 last_block = (device_addr + size - 1) >> block_shift;
    const auto* arena = GetArena(first_block, last_block);
    EnsureResident(arena, first_block, last_block);
    if (is_written) {
        texture_cache.MarkAsMaybeGpuDirty(device_addr, size);
    }
    SynchronizeMemory(arena, device_addr, size, is_written, is_texel_buffer);
    if (is_written) {
        StampGpuWrite(device_addr, size);
    }
    return {arena, arena->Offset(device_addr)};
}

std::pair<const Buffer*, u64> BufferCache::ObtainBufferForImage(VAddr device_addr, u32 size) {
    if (IsRegionGpuModified(device_addr, size)) {
        return ObtainBuffer(device_addr, size);
    }
    const auto staging = staging_pool.Request(size, VideoCore::MemoryType::HostUncached,
                                              instance.StorageMinAlignment());
    memory->CopySparseMemory(device_addr, staging.mapped, staging.size);
    staging.Flush();
    return {staging.buffer, staging.offset};
}

bool BufferCache::IsRegionCpuModified(VAddr addr, size_t size) {
    return memory_tracker->IsRegionCpuModified(addr, size);
}

bool BufferCache::IsRegionGpuModified(VAddr addr, size_t size) {
    return memory_tracker->IsRegionGpuModified(addr, size);
}

void BufferCache::MarkRegionAsGpuModified(VAddr addr, size_t size) {
    texture_cache.MarkAsMaybeGpuDirty(addr, size);
    StampGpuWrite(addr, size);
}

void BufferCache::StampGpuWrite(VAddr addr, u64 size) {
    std::scoped_lock lock{gpu_write_mutex};
    pending_image_readbacks.Invalidate(addr, size);
    gpu_modified_ranges.Stamp(addr, size);
    memory_tracker->MarkRegionAsGpuModified(addr, size);
}

void BufferCache::ReadEdgeImagePages(const Image& image) {
    // May happen that after downloading the image and invalidating region,
    // that there were GPU modified ranges that are lost due to CPU reuploading.
    // This doesn't change tracker state and it is spected to call DownloadImageMemory after this.
    const VAddr image_addr = image.info.guest_address;
    const u64 image_size = image.info.guest_size;
    const VAddr image_end = image_addr + image_size;
    const VAddr page_start = PageManager::GetPageAddr(image_addr);
    const VAddr page_end = PageManager::GetNextPageAddr(image_end - 1);
    boost::container::small_vector<vk::BufferCopy, 2> copies;
    u64 total_size_bytes = 0;
    const auto [buffer, offset] = ObtainBuffer(page_start, page_end - page_start);
    const auto add_download = [&](VAddr start, VAddr end) {
        const u64 new_offset = start - buffer->CpuAddr();
        const u64 new_size = end - start;
        copies.push_back(vk::BufferCopy{
            .srcOffset = new_offset,
            .dstOffset = total_size_bytes,
            .size = new_size,
        });
        // Align up to avoid cache conflicts
        constexpr u64 align = 64ULL;
        constexpr u64 mask = ~(align - 1ULL);
        total_size_bytes += (new_size + align - 1) & mask;
    };
    u64 snapshot;
    {
        std::scoped_lock lock{gpu_write_mutex};
        snapshot = gpu_modified_ranges.Capture();
        gpu_modified_ranges.ForEachInRange(page_start, image_addr - page_start, add_download);
        gpu_modified_ranges.ForEachInRange(image_end, page_end - image_end, add_download);
    }
    if (total_size_bytes == 0) {
        return;
    }
    const auto download =
        staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 16, true);
    for (auto& copy : copies) {
        // Modify copies to have the staging offset in mind
        copy.dstOffset += download.offset;
    }
    scheduler.EndRendering();
    runtime.CopyBuffer(buffer, download.buffer, copies);
    scheduler.DeferOperation(
        [this, base = buffer->CpuAddr(), download, snapshot, copies = std::move(copies)]() {
            download.Invalidate();
            {
                std::scoped_lock lock{gpu_write_mutex};
                for (const auto& copy : copies) {
                    const VAddr copy_start = base + copy.srcOffset;
                    gpu_modified_ranges.Consume(copy_start, copy.size, snapshot,
                        [&](VAddr start, VAddr end) {
                            const u64 src_offset = copy.dstOffset - download.offset + start - copy_start;
                            memory->TryWriteBacking(std::bit_cast<u8*>(start),
                                                    download.mapped + src_offset, end - start);
                        });
                }
            }
            staging_pool.FreeDeferred(download);
        });
}

void BufferCache::SynchronizeDmaBuffers() {
    fault_process_pending = true;
    for (const auto& range : resident_ranges) {
        const u64 page = range.start >> (ARENA_PAGE_BITS - block_shift);
        const VAddr device_addr = range.start << block_shift;
        const u64 size = (range.end - range.start) << block_shift;
        SynchronizeMemory(address_space[page], device_addr, size, false, false);
    }
}

const Buffer* BufferCache::GetArena(u64 first_block, u64 last_block) {
    const u64 first_page = first_block >> blocks_per_arena_page_shift;
    const u64 last_page = last_block >> blocks_per_arena_page_shift;
    ASSERT_MSG(last_page - first_page <= 1,
               "Buffer request cannot span more than two VA arena pages");

    const auto* first_arena = address_space[first_page];
    const auto* last_arena = address_space[last_page];
    if (first_arena == last_arena) {
        if (!first_arena) {
            const u64 base_block = Common::AlignDownPow2<u64>(first_block, blocks_per_arena_page);
            const u64 num_pages = last_page - first_page + 1;
            const auto* new_arena =
                &arenas.emplace_back(instance, base_block << block_shift,
                                     num_pages << ARENA_PAGE_BITS, MemoryType::Sparse);
            address_space[first_page] = new_arena;
            address_space[last_page] = new_arena;
        }
        return address_space[first_page];
    }

    LOG_WARNING(Render, "Migrating arena");

    const u64 first_addr = first_arena ? first_arena->cpu_addr : (first_page << ARENA_PAGE_BITS);
    const u64 first_size = first_arena ? first_arena->size_bytes : ARENA_PAGE_SIZE;
    const u64 last_size = last_arena ? last_arena->size_bytes : ARENA_PAGE_SIZE;

    const u64 base_block = first_addr >> block_shift;
    const u64 total_size = first_size + last_size;
    const u64 end_block = (first_addr + total_size) >> block_shift;
    auto* new_arena = &arenas.emplace_back(instance, first_addr, total_size, MemoryType::Sparse);
    auto* bind = BindsForArena(new_arena);
    resident_ranges.ForEachInRange(base_block, end_block, [&](const Backing& backing) {
        const u64 start = std::max(base_block, backing.start);
        const u64 end = std::min(end_block, backing.end);
        bind->binds.push_back(vk::SparseMemoryBind{
            .resourceOffset = (start - base_block) << block_shift,
            .size = (end - start) << block_shift,
            .memory = backing.memory,
            .memoryOffset = (backing.offset + start - backing.start) << block_shift,
        });
    });

    u64 base_page = first_addr >> ARENA_PAGE_BITS;
    for (u32 page = 0; page < (first_size >> ARENA_PAGE_BITS); ++page) {
        address_space[base_page + page] = new_arena;
    }
    base_page = last_arena ? last_arena->cpu_addr >> ARENA_PAGE_BITS : last_page;
    for (u32 page = 0; page < (last_size >> ARENA_PAGE_BITS); ++page) {
        address_space[base_page + page] = new_arena;
    }
    return new_arena;
}

void BufferCache::EnsureResident(const Buffer* arena, u64 first_block, u64 last_block) {
    u32 resident_blocks{};
    IntervalList bind_ranges;
    resident_ranges.ForEachGap(first_block, last_block + 1, [&](u64 start, u64 end) {
        resident_blocks += end - start;
        bind_ranges.Add({start, end});
    });

    if (bind_ranges.Empty()) {
        return;
    }

    const bool has_bda = instance.IsBufferDeviceAddressSupported();
    const vk::MemoryAllocateFlagsInfo alloc_flags = {
        .flags = vk::MemoryAllocateFlagBits::eDeviceAddress,
    };
    const vk::MemoryAllocateInfo alloc_info = {
        .pNext = has_bda ? &alloc_flags : nullptr,
        .allocationSize = resident_blocks << block_shift,
        .memoryTypeIndex = arena_memory_type_index,
    };
    const auto device_memory = Vulkan::Check(instance.GetDevice().allocateMemory(alloc_info));
    backing_blocks.emplace(static_cast<VkDeviceMemory>(device_memory), resident_blocks);

    boost::container::small_vector<vk::BufferCopy, 8> copies;
    const auto staging =
        staging_pool.Request(resident_blocks * sizeof(vk::DeviceAddress), MemoryType::HostUncached);

    u64 memory_offset{};
    ArenaBinds* binds = BindsForArena(arena);
    auto* bda_addrs = reinterpret_cast<vk::DeviceAddress*>(staging.mapped);
    u64 offset = staging.offset;
    for (const auto& range : bind_ranges) {
        Backing backing;
        backing.start = range.start;
        backing.end = range.end;
        backing.memory = device_memory;
        backing.offset = memory_offset >> block_shift;
        resident_ranges.Add(backing);

        LOG_INFO(Render, "Making range start={}, end={} resident", backing.start, backing.end);

        const auto& bind = binds->binds.emplace_back(vk::SparseMemoryBind{
            .resourceOffset = (range.start << block_shift) - arena->cpu_addr,
            .size = (range.end - range.start) << block_shift,
            .memory = device_memory,
            .memoryOffset = memory_offset,
        });
        memory_offset += bind.size;

        if (!has_bda) {
            continue;
        }
        for (u32 block = 0; block < bind.size; block += block_size) {
            *(bda_addrs++) = arena->BufferDeviceAddress() + bind.resourceOffset + block;
        }
        const u64 copy_size = (backing.end - backing.start) * sizeof(vk::DeviceAddress);
        copies.emplace_back(offset, backing.start * sizeof(vk::DeviceAddress), copy_size);
        offset += copy_size;
    }

    if (has_bda) {
        staging.Flush();
        runtime.CopyBuffer(staging.buffer, bda_pagetable_buffer.get(), copies);
    }
}

bool BufferCache::SynchronizeMemory(const Buffer* arena, VAddr device_addr, u32 size,
                                    bool is_written, bool is_texel_buffer) {
    boost::container::small_vector<vk::BufferCopy, 4> copies;
    size_t total_size_bytes{};
    {
        std::scoped_lock lock{gpu_write_mutex};
        memory_tracker->ForEachUploadRange(device_addr, size, is_written, [&](u64 addr, u64 size) {
            gpu_modified_ranges.ForEachCpuOwnedRange(addr, size, [&](VAddr start, u64 length) {
                copies.emplace_back(total_size_bytes, start, length);
                total_size_bytes += length;
            });
        });
    }
    if (!copies.empty()) {
        const auto staging = staging_pool.Request(total_size_bytes, MemoryType::HostUncached);
        for (auto& copy : copies) {
            memory->CopySparseMemory(copy.dstOffset, staging.mapped + copy.srcOffset, copy.size);
            copy.srcOffset += staging.offset;
            copy.dstOffset -= arena->cpu_addr;
        }
        staging.Flush();
        runtime.CopyBuffer(staging.buffer, arena, copies);
    }
    if (is_texel_buffer && !is_written) {
        return SynchronizeMemoryFromImage(arena, device_addr, size);
    }
    return false;
}

bool BufferCache::SynchronizeMemoryFromImage(const Buffer* arena, VAddr device_addr, u32 size) {
    if (const auto meta = texture_cache.GetMetaInfo(device_addr)) {
        if (meta->type == TextureCache::MetaType::HTile) {
            static constexpr u32 ZmaskUncompressed = 0xf;
            runtime.FillBuffer(arena, arena->Offset(device_addr), size, ZmaskUncompressed);
            return true;
        } else if (meta->type == TextureCache::MetaType::CMask) {
            if (meta->clear_mask == -1) {
                runtime.FillBuffer(arena, arena->Offset(device_addr), size, 0);
                return true;
            }
            const auto expanded_value = CmaskColorExpandedValue(meta->num_samples);
            if (!expanded_value) {
                LOG_WARNING(Render_Vulkan,
                            "Unsupported CMask sample count: address={:#x}, size={:#x}, "
                            "samples={}, owner={}:{}",
                            device_addr, size, meta->num_samples, meta->owner_id.index,
                            meta->owner_uid);
                return false;
            }
            runtime.FillBuffer(arena, arena->Offset(device_addr), size, *expanded_value);
            return true;
        } else {
            LOG_WARNING(Render_Vulkan, "Unhandled metadata type {}",
                        magic_enum::enum_name(meta->type));
        }
    }
    const ImageId image_id = texture_cache.FindImageFromRange(device_addr, size);
    if (!image_id) {
        return false;
    }
    Image& image = texture_cache.GetImage(image_id);
    ASSERT_MSG(device_addr == image.info.guest_address,
               "Texel buffer aliases image subresources {:x} : {:x}", device_addr,
               image.info.guest_address);
    const u64 arena_offset = arena->Offset(device_addr);
    boost::container::small_vector<vk::BufferImageCopy, 8> buffer_copies;
    for (u32 mip = 0; mip < image.info.resources.levels; mip++) {
        const auto& mip_info = image.info.mips_layout[mip];
        const u32 width = std::max(image.info.size.width >> mip, 1u);
        const u32 height = std::max(image.info.size.height >> mip, 1u);
        const u32 depth = std::max(image.info.size.depth >> mip, 1u);
        if (arena_offset + mip_info.offset + mip_info.size > arena->size_bytes) {
            break;
        }
        buffer_copies.push_back(vk::BufferImageCopy{
            .bufferOffset = mip_info.offset,
            .bufferRowLength = mip_info.pitch,
            .bufferImageHeight = mip_info.height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = mip,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {width, height, depth},
        });
    }
    if (buffer_copies.empty()) {
        return false;
    }
    auto& tile_manager = texture_cache.GetTileManager();
    tile_manager.TileImage(image, buffer_copies, arena, arena_offset);
    return true;
}

void BufferCache::SubmitPendingArenaBinds(Vulkan::SubmitInfo& info) {
    if (pending_binds.empty()) {
        return;
    }

    std::vector<vk::SparseBufferMemoryBindInfo> buffer_binds;
    buffer_binds.reserve(pending_binds.size());

    for (const auto& binds : pending_binds) {
        buffer_binds.emplace_back(vk::SparseBufferMemoryBindInfo{
            .buffer = binds.arena->Handle(),
            .bindCount = static_cast<u32>(binds.binds.size()),
            .pBinds = binds.binds.data(),
        });
    }

    const u64 signal_tick = memory_semaphore.NextTick();
    const auto signal_sema = memory_semaphore.Handle();

    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .signalSemaphoreValueCount = 1u,
        .pSignalSemaphoreValues = &signal_tick,
    };

    const vk::BindSparseInfo sparse_info = {
        .pNext = &timeline_si,
        .bufferBindCount = static_cast<u32>(buffer_binds.size()),
        .pBufferBinds = buffer_binds.data(),
        .signalSemaphoreCount = 1u,
        .pSignalSemaphores = &signal_sema,
    };

    info.AddWait(signal_sema, signal_tick);
    auto submit_result = instance.GetGraphicsQueue().bindSparse(sparse_info);
    ASSERT_MSG(submit_result != vk::Result::eErrorDeviceLost, "Device lost during submit");

    pending_binds.clear();
}

} // namespace VideoCore
