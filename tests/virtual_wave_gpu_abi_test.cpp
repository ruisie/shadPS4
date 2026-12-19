// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <iostream>
#include "shader_recompiler/virtual_image_layout.h"
#include "shader_recompiler/virtual_resource_prologue.h"
#include "shader_recompiler/virtual_wave_gpu_abi.h"

using namespace Shader::Virtual;
using namespace Shader::Virtual::Gpu;

static void TestReadOnlyBatchCapacity() {
    const Word words = GroupWords(64, 0);
    const auto bytes = std::uint64_t{words} * sizeof(Word);
    const auto table = std::uint64_t{RawBufferHeader + 8} * sizeof(Word);
    assert(ReadOnlyBatchCapacity(words, 1, 8, table + bytes * 3, 16) == 3);
    assert(ReadOnlyBatchCapacity(words, 1, 8, table + bytes * 3 - 1, 16) == 2);
    assert(ReadOnlyBatchCapacity(words, 1, 8, table + bytes - 1, 16) == 0);
    assert(ReadOnlyBatchCapacity(words, 1, 0, table + bytes * 3, 16) == 0);
    assert(ReadOnlyBatchCapacity(words, MaxRawBuffers + 1, 8, table + bytes * 3, 16) == 0);
    assert(ReadOnlyBatchCapacity(words, 0, 0, bytes * 32, 16) == 16);
    RawBinding binding{{1, 2, 3, 4}, 0, 8, 0, ResourceKind::Buffer};
    assert(!ParallelReadOnlyBinding(binding));
    binding.read_only = true;
    assert(ParallelReadOnlyBinding(binding));
    binding.draw_write = true;
    assert(!ParallelReadOnlyBinding(binding));
    binding.draw_write = false;
    binding.kind = ResourceKind::ImageWriteLow;
    assert(!ParallelReadOnlyBinding(binding));
    binding.kind = ResourceKind::ImageLow;
    assert(ParallelReadOnlyBinding(binding));
}

static void TestDescriptorTable() {
    using K = ResourceKind;
    std::vector<RawBinding> table;
    for (Word i = 0; i < MaxRawBuffers; ++i) {
        // All variants intentionally reuse the same four SGPRs.
        table.push_back({{0x1000u + 4 * i, 0, 4, i}, i, 1, 0, K::Buffer,
                         false, false, true});
    }
    assert(RawBindingsFit(table, MaxRawBuffers));
    auto overflow = table;
    overflow.push_back({{0x8000, 0, 4, 0}, 0, 1, 0});
    assert(!RawBindingsFit(overflow, MaxRawBuffers));
    auto duplicate = table;
    duplicate.back().descriptor = duplicate.front().descriptor;
    assert(!RawBindingsFit(duplicate, MaxRawBuffers));
    assert(table.front().Pack()[6] == (1u << 17));
    auto illegal = table.front();
    illegal.draw_write = true;
    assert(!RawBindingsFit(std::span{&illegal, 1}, MaxRawBuffers));

    // A single slot can be reused by buffers and images. The two image
    // variants share one backing but have different full descriptors.
    const RawBinding buf{{1,2,3,4}, 0, 1, 0, K::Buffer};
    const RawBinding a_lo{{1,2,3,4}, 1, 6, 0, K::ImageLow};
    const RawBinding a_hi{{5,6,7,8}, 1, 6, 4, K::ImageHigh};
    const RawBinding b_lo{{9,10,11,12}, 1, 6, 0, K::ImageLow};
    const RawBinding b_hi{{13,14,15,16}, 1, 6, 4, K::ImageHigh};
    const std::array bindings{buf,a_lo,a_hi,b_lo,b_hi};
    assert(RawBindingsFit(bindings,7));
    assert(!RawBindingsFit(std::span{bindings}.first(2),7));
    auto invalid = bindings;
    std::swap(invalid[2],invalid[3]);
    assert(!RawBindingsFit(invalid,7));
    invalid = bindings;
    invalid[2].first++;
    assert(!RawBindingsFit(invalid,8));
    invalid = bindings;
    invalid[2].kind = K::ImageWriteHigh;
    assert(!RawBindingsFit(invalid,7));
    invalid = bindings;
    invalid[2].sgpr = 8;
    assert(!RawBindingsFit(invalid,7));
    invalid = bindings;
    invalid[3] = a_lo;
    invalid[4] = a_hi;
    invalid[3].first = invalid[4].first = 7;
    assert(!RawBindingsFit(invalid,13));
    auto valid = bindings;
    valid[3].kind = K::ImageWriteLow;
    valid[4].kind = K::ImageWriteHigh;
    assert(RawBindingsFit(valid,7));
    WorkgroupState group(1,0);
    auto state = PackWorkgroup(1,group,Status::Advanced);
    const auto size = state.size();
    std::vector<Word> storage(MaxRawBuffers,0);
    assert(AppendRawBuffers(state,table,storage));
    assert(state.size() == size + MaxRawBuffers * RawBufferHeader + storage.size());
    const auto plan = PlanComputeBatches({8,4,2}, GroupWords(1,0), MaxRawBuffers,
                                         storage.size()*sizeof(Word), 16*1024*1024);
    assert(plan && plan->groups == 64 && plan->capacity > 0);
}

static void TestDiscoveryTransactions() {
    ResourcePrologue capture{};
    const std::array<Word,4> first{1,2,3,4};
    auto second = first;
    second[0]++;
    assert(capture.CaptureBuffer({0,first,false}));
    assert(capture.CaptureBuffer({0,second,false}));
    assert(capture.CompleteBuffers(1,1));
    assert(!capture.buffers[0].written && !capture.buffers[1].written);
    assert(capture.CaptureBuffer({0,second,true}));
    assert(!capture.buffers[0].written && capture.buffers[1].written);
    assert(!capture.CaptureBuffer({125,first,false}));
    assert(!capture.CaptureBuffer({128,first,false}));
    std::array<Word,8> a{1,2,3,4,5,6,7,8},b{9,10,11,12,13,14,15,16};
    assert(capture.CaptureImage({0,a},true));
    assert(!capture.CaptureImage({0,b},false));
    assert(capture.CaptureImage({0,b},true));
    assert(capture.CaptureImage({0,b,true,true},true));
    assert(!capture.images[0].written && !capture.images[0].atomic);
    assert(capture.images[1].written && capture.images[1].atomic);
    assert(!capture.CaptureImage({124,a},true));

    const std::array<Word,4> data{10,20,30,40};
    std::map<Mask,Word> words;
    assert(CaptureScalarWords(words,0x1000,data));
    std::array<Word,4> destination{99,99,99,99};
    assert(!ReadCapturedScalarWords(words,0x1004,destination));
    assert((destination == std::array<Word,4>{99,99,99,99}));
    assert(ReadCapturedScalarWords(words,0x1000,destination));
    assert(destination==data);
    auto conflict=data;
    conflict.back()++;
    const auto before=words;
    assert(!CaptureScalarWords(words,0x1000,conflict));
    assert(words==before);
    assert(capture.SetMemory(PackScalarSnapshots(words)));
    ResourcePrologue other{};
    assert(other.CaptureBuffer({4,first,true}));
    assert(other.SetMemory({{0x100c,{40,50,60}}}));
    assert(capture.Merge(other,true));
    assert(capture.memory.size()==1 && capture.memory.front().words.size()==6);
    assert(capture.buffers.size()==3);
    other.memory[0].words[0]=41;
    const auto count=capture.BindingCount();
    assert(!capture.Merge(other,true));
    assert(capture.BindingCount()==count);
    assert(capture.memory.front().words[3]==40);

    // Exhaust the combined slot budget, rather than separate budgets for
    // buffers, images and scalar memory.
    ResourcePrologue full{};
    for(Word i=0;i<MaxRawBuffers-2;++i)
        assert(full.CaptureBuffer({0,{i,0,4,0},false}));
    assert(full.CaptureImage({0,a},true));
    assert(full.BindingCount()==MaxRawBuffers);
    assert(!full.CaptureImage({0,b},true));
    assert(!full.SetMemory({{0x1000,{1}}}));
    assert(full.CaptureBuffer({0,{0,0,4,0},true}));
    assert(full.buffers[0].written);
    assert(!full.CaptureBuffer({0,{999,0,4,0},true}));

    // Upgrade a discovered descriptor on a real write fault. A different
    // descriptor at the same slot must not inherit that permission.
    const Instruction code[]={{Op::BufferWrite32,0,0,0},{Op::ImageAtomic2D,0,0,0},{Op::Halt}};
    WorkgroupState group(1,0);
    auto& wave=group.Waves()[0];
    for(Word i=0;i<8;++i)wave.SetScalar(i,b[i]);
    auto state=PackWorkgroup(1,group,Status::ResourceUnavailable);
    auto fault=std::span{state}.subspan(HeaderWords,WaveWords);
    const auto no_memory=[](Mask,std::span<Word>){return false;};
    ResourcePrologue observed{};
    std::array<Word,4> low{9,10,11,12};
    assert(observed.CaptureBuffer({0,low,false}));
    assert(CaptureResourceFault(observed,code,fault,no_memory));
    assert(observed.buffers[0].written);
    assert(!CaptureResourceFault(observed,code,fault,no_memory));
    fault[Pc]=1;
    assert(observed.CaptureImage({0,b},true));
    assert(CaptureResourceFault(observed,code,fault,no_memory));
    assert(observed.images[0].written && observed.images[0].atomic);
    assert(!CaptureResourceFault(observed,code,fault,no_memory));
}

static void TestScalarSnapshotAliases() {
    constexpr Mask address=0x1fffffffcull;
    const Instruction code[]={{Op::ScalarMemoryRead,8,0,0,4},{Op::Halt}};
    std::array<Word,2> first{10,20},second{30,40};
    std::array<Word,2> overlap{20,30};
    const auto descriptor=[](Mask a) {
        return std::array<Word,4>{Word(a),Word(a>>32),0,0};
    };
    for(unsigned mode=0;mode<3;++mode) {
        WorkgroupState group(1,0);
        auto& wave=group.Waves()[0];
        wave.SetScalar(0,Word(address));
        wave.SetScalar(1,Word(address>>32));
        for(Word i=8;i<12;++i)wave.SetScalar(i,99);
        RawBufferView resources[]={
            {descriptor(address),first,0,ResourceKind::ScalarMemory},
            {descriptor(address+8),second,0,ResourceKind::ScalarMemory},
            {descriptor(address+4),overlap,0,ResourceKind::ScalarMemory}
        };
        overlap[1]=mode==1?31u:30u;
        std::span<RawBufferView> bindings=resources;
        if (mode==2) bindings=bindings.first(1);
        const auto status=group.Run(code,8,bindings);
        assert(status==(mode==0?Status::Halted:Status::MemoryFault));
        const std::array<Word,4> expected=mode==0?std::array<Word,4>{10,20,30,40}
                                                :std::array<Word,4>{99,99,99,99};
        assert(std::equal(expected.begin(),expected.end(),wave.sgpr.begin()+8));
    }
}

static void TestExactImagePairs() {
    const Instruction code[]={{Op::ImageLoad2D,8,0,0,1},{Op::Halt}};
    std::array<Word,6> data{1,1,11,22,33,44};
    const std::array<Word,4> a_lo{1,2,3,4},a_hi{5,6,7,8};
    const std::array<Word,4> b_lo{9,10,11,12},b_hi{13,14,15,16};
    RawBufferView resources[]={
        {a_lo,data,0,ResourceKind::ImageLow},{a_hi,data,4,ResourceKind::ImageHigh},
        {b_lo,data,0,ResourceKind::ImageLow},{b_hi,data,4,ResourceKind::ImageHigh}
    };
    for(Word combination=0;combination<4;++combination) {
        WorkgroupState group(1,0);
        auto& wave=group.Waves()[0];
        const auto& lo=combination&1?a_lo:b_lo;
        const auto& hi=combination&2?a_hi:b_hi;
        for(Word i=0;i<4;++i){wave.SetScalar(i,lo[i]);wave.SetScalar(4+i,hi[i]);}
        wave.SetVector(0,0,0);wave.SetVector(1,0,0);wave.SetVector(8,0,99);
        const bool matched=combination==0||combination==3;
        assert(group.Run(code,8,std::span{resources})==(matched?Status::Halted:Status::MemoryFault));
        assert(wave.vgpr[8][0]==(matched?11u:99u));
    }
}

static void TestComputeReplaySchedule() {
    // Resident and spilled dispatches use identical absolute group IDs,
    // while the GPU slot numbers repeat independently in each batch.
    for (Word groups : {1u,2u,7u,33u}) {
        for (Word capacity=1;capacity<=groups;++capacity) {
            for (bool backedge : {false,true}) {
                const ComputeBatchPlan plan{groups,capacity,11,0,0};
                auto schedule=ComputeReplaySchedule::Create(plan,4,backedge,groups*44u);
                assert(schedule);
                assert(schedule->Interleaved()==(backedge&&groups>1));
                assert(schedule->Spilled()==(backedge&&capacity<groups));
                assert(schedule->Remaining()==groups);
                assert(!schedule->ValidBatch({groups,1}));
                assert(!schedule->ValidBatch({0,0}));
                assert(!schedule->Issue(groups));
                assert(!schedule->Observe(0,Word(Status::Halted)));
                for (Word round=0;round<4&&!schedule->Done();++round) {
                    for (Word first=0;first<groups;) {
                        auto batch=schedule->GetBatch(first);
                        assert(schedule->ValidBatch(batch));
                        std::vector<Word> local(batch.count*plan.group_words);
                        if (schedule->Spilled()&&round) {
                            assert(schedule->Restore(batch,local));
                            for (Word k=0;k<batch.count;++k)
                                for (Word w=0;w<plan.group_words;++w)
                                    assert(local[k*plan.group_words+w]==
                                           (first+k)*1000u+w+100u*(round-1));
                        }
                        for (Word k=0;k<batch.count;++k) {
                            const Word group=first+k;
                            if (schedule->Live(group)) {
                                assert(schedule->Issue(group));
                                const auto status=round>=group%4?Status::Halted:Status::BudgetExhausted;
                                assert(schedule->Observe(group,Word(status)));
                                assert(!schedule->Observe(group,Word(status)));
                            }
                            for (Word w=0;w<plan.group_words;++w)
                                local[k*plan.group_words+w]=group*1000u+w+100u*round;
                        }
                        if (schedule->Spilled()) {
                            assert(!schedule->Save(batch,std::span{local}.first(local.size()-1)));
                            assert(schedule->Save(batch,local));
                        } else {
                            assert(!schedule->Save(batch,local));
                        }
                        first+=batch.count;
                    }
                }
                assert(schedule->Done()&&schedule->Remaining()==0);
                for (Word g=0;g<groups;++g) {
                    assert(!schedule->Live(g)&&!schedule->Exhausted(g)&&!schedule->Failed(g));
                    assert(!schedule->Issue(g));
                }
            }
        }
    }
    const ComputeBatchPlan spilled{7,2,11,0,0};
    assert(!ComputeReplaySchedule::Create(spilled,4,true,7*44u-1));
    assert(ComputeReplaySchedule::Create(spilled,4,false,0));
    assert(!ComputeReplaySchedule::Create({0,0,0,0,0},1,true));
    assert(!ComputeReplaySchedule::Create(spilled,0,true));
    assert(!ComputeReplaySchedule::Create({1,2,11,0,0},1,true));
    for (auto status:{Status::InvalidProgram,Status::UndefinedInput,Status::MemoryFault,
                     Status::ConflictingWrites,Status::BarrierMismatch,Status::ResourceUnavailable}) {
        auto schedule=ComputeReplaySchedule::Create(spilled,2,true);
        assert(schedule&&schedule->Issue(0));
        assert(schedule->Observe(0,Word(status)));
        assert(schedule->Failed(0)&&!schedule->Live(0)&&!schedule->Exhausted(0));
        assert(!schedule->Done()&&schedule->Remaining()==7);
        assert(!schedule->Issue(0));
        assert(!schedule->Observe(0,Word(Status::Halted)));
    }
    auto exhausted=ComputeReplaySchedule::Create(spilled,2,true);
    assert(exhausted&&exhausted->Issue(0));
    assert(!exhausted->Observe(0,255));
    assert(exhausted->Observe(0,Word(Status::BudgetExhausted)));
    assert(exhausted->Issue(0)&&exhausted->Observe(0,Word(Status::BudgetExhausted)));
    assert(exhausted->Exhausted(0)&&!exhausted->Live(0));
    assert(!exhausted->Issue(0));
    // A polling workgroup must yield after one in-flight slice. Its
    // budget is exhausted only once the last GPU result is observed.
    for (Word capacity : {1u, 2u, 7u}) {
        const ComputeBatchPlan plan{7,capacity,11,0,0};
        auto polling=ComputeReplaySchedule::Create(plan,2,true);
        assert(polling && polling->Interleaved());
        for (Word g=0;g<plan.groups;++g) {
            assert(polling->Issue(g));
            assert(!polling->Live(g));
            assert(!polling->Issue(g));
            assert(!polling->Exhausted(g));
        }
        for (Word g=0;g<plan.groups;++g) {
            assert(polling->Observe(g,Word(Status::BudgetExhausted)));
            assert(polling->Live(g));
            assert(polling->Issue(g));
            assert(!polling->Exhausted(g));
            assert(!polling->Issue(g));
            assert(polling->Observe(g,Word(Status::BudgetExhausted)));
            assert(polling->Exhausted(g));
            assert(!polling->Live(g));
        }
        assert(!polling->Done());
        assert(polling->Remaining()==plan.groups);
    }
    auto acyclic=ComputeReplaySchedule::Create(spilled,3,false);
    assert(acyclic&&acyclic->Issue(0)&&acyclic->Issue(0)&&acyclic->Issue(0));
    assert(acyclic->Observe(0,Word(Status::Halted)));
    assert(!acyclic->Exhausted(0));
}

static void TestInterleavedPollingWorkgroups() {
    // Producer is intentionally the last dispatched group. Consumers
    // must yield while polling the shared counter. A serial-to-completion
    // scheduler cannot execute this program with a bounded slice budget.
    constexpr Word group_count=5;
    constexpr Word producer=group_count-1;
    constexpr auto S=OperandKind::Scalar;
    constexpr auto I=OperandKind::Immediate;
    constexpr auto V=OperandKind::Vector;
    const Instruction code[]={
        {Op::ScalarCompare,0,4,producer,CompareControl(2,false,false,S,I)},
        {Op::BranchScc,0,0,0,7},
        {Op::BufferRead32,1,0,0,BufferAddress::NoVector},
        {Op::VectorCompare,0,1,1,CompareControl(2,false,false,V,I)},
        {Op::BranchVccZero,0,0,0,2},
        {Op::BufferAtomic32,1,0,0,BufferAddress::NoVector|4u|
            (Word(AtomicFunction::Add)<<13)},
        {Op::Halt},
        {Op::VImm,1,0,0,1},
        {Op::BufferWrite32,1,0,0,BufferAddress::NoVector},
        {Op::Halt},
    };
    const std::array<Word,4> descriptor{0x1000,0,8,0};
    for (Word capacity:{1u,2u,5u}) {
        std::array<Word,2> memory{0,0};
        RawBufferView buffer{descriptor,memory,0};
        std::vector<WorkgroupState> groups;
        for(Word g=0;g<group_count;++g) {
            groups.emplace_back(1,0);
            auto& wave=groups.back().Waves()[0];
            for(Word k=0;k<4;++k)wave.SetScalar(k,descriptor[k]);
            wave.SetScalar(4,g);
        }
        const ComputeBatchPlan plan{group_count,capacity,GroupWords(1,0),0,0};
        auto schedule=ComputeReplaySchedule::Create(plan,32,true);
        assert(schedule);
        for(Word round=0;round<32&&!schedule->Done();++round) {
            for(Word first=0;first<group_count;) {
                const auto batch=schedule->GetBatch(first);
                for(Word k=0;k<batch.count;++k) {
                    const Word id=first+k;
                    if(!schedule->Live(id))continue;
                    assert(schedule->Issue(id));
                    const auto status=groups[id].Run(code,2,&buffer);
                    assert(schedule->Observe(id,Word(status)));
                    assert(!schedule->Failed(id));
                }
                first+=batch.count;
            }
        }
        assert(schedule->Done());
        assert(memory[0]==1&&memory[1]==producer);
    }
}

static void TestIndependentImageSubresources() {
    using Range = ImageSubresourceRange;
    const Range full{0, 4, 0, 8};
    const Range first{0, 4, 0, 3};
    const Range last{0, 4, 3, 5};
    const Range tail{2, 2, 2, 2};
    const Range first_mip{0, 1, 0, 8};
    assert(full.Valid(4, 8));
    assert(first.Valid(4, 8) && last.Valid(4, 8));
    assert(!first.Overlaps(last));
    assert(!last.Overlaps(first));
    assert(full.Overlaps(first) && full.Overlaps(last));
    assert(tail.Overlaps(first) && tail.Overlaps(last));
    assert(!tail.Overlaps(first_mip));
    for (bool writes : {false, true}) {
        for (bool other_writes : {false, true}) {
            assert(first.CanSnapshotSeparately(last, 4, 8, writes, other_writes));
            assert(last.CanSnapshotSeparately(first, 4, 8, writes, other_writes));
            assert(first_mip.CanSnapshotSeparately(tail, 4, 8, writes, other_writes));
            assert(full.CanSnapshotSeparately(tail, 4, 8, writes, other_writes) ==
                   (!writes && !other_writes));
        }
    }
    for (const Range invalid : {Range{}, Range{4, 1, 0, 1}, Range{0, 1, 8, 1},
                                Range{3, 2, 0, 1}, Range{0, 1, 7, 2},
                                Range{1, 0xffffffffu, 0, 1},
                                Range{0, 1, 1, 0xffffffffu}}) {
        assert(!invalid.Valid(4, 8));
        assert(!full.CanSnapshotSeparately(invalid, 4, 8, false, false));
        assert(!invalid.CanSnapshotSeparately(full, 4, 8, true, true));
    }
    // Compare the interval rule to an explicit enumerated subresource set.
    std::vector<Range> views;
    constexpr Word mips = 4, layers = 5;
    for (Word m = 0; m < mips; ++m)
        for (Word mc = 1; mc <= mips - m; ++mc)
            for (Word l = 0; l < layers; ++l)
                for (Word lc = 1; lc <= layers - l; ++lc)
                    views.push_back({m, mc, l, lc});
    for (const auto& a : views) {
        for (const auto& b : views) {
            bool overlap = false;
            for (Word m = 0; m < mips; ++m) {
                for (Word l = 0; l < layers; ++l) {
                    const auto contains = [m, l](const Range& r) {
                        return m >= r.base_mip && m - r.base_mip < r.mip_count &&
                               l >= r.base_layer && l - r.base_layer < r.layer_count;
                    };
                    overlap |= contains(a) && contains(b);
                }
            }
            assert(a.Overlaps(b) == overlap);
            assert(b.Overlaps(a) == overlap);
            assert(a.CanSnapshotSeparately(b, mips, layers, true, false) == !overlap);
            assert(a.CanSnapshotSeparately(b, mips, layers, false, true) == !overlap);
            assert(a.CanSnapshotSeparately(b, mips, layers, false, false));
        }
    }
}

static void TestFlatImageDescriptorMapping() {
    using Flat = FlatImageSnapshot;
    using Layout = ImageSnapshotLayout;
    struct View {
        Flat::Descriptor descriptor;
        Flat snapshot;
        std::vector<Word> words;
    };
    // Exercise non-power-of-two extents, padded array backing and the
    // smallest mip. The reference is the explicit physical coordinate.
    for (bool one_d : {false,true}) for (bool padded : {false,true}) {
        const Word width=7, height=one_d?1u:5u, layers=padded?4u:3u;
        const auto kind=one_d?Layout::Kind::Array1D:Layout::Kind::Array2D;
        std::vector<View> views;
        for (Word bm=0;bm<3;++bm)
            for (Word bl=0;bl<layers;++bl)
                for (Word ll=bl;ll<layers;++ll) {
                    const Flat::Descriptor descriptor{0x100,0,(width-1)|((height-1)<<14),
                        ((one_d?12u:13u)<<28)|(2u<<16)|(bm<<12)|(padded?1u<<25:0),
                        2,bl|(ll<<13),0,0};
                    const auto layout=Layout::Create(std::max(1u,width>>bm),
                        std::max(1u,height>>bm),ll-bl+1,kind,3-bm);
                    assert(layout);
                    std::vector<Word> words(layout->words);
                    const auto header=layout->Header();
                    std::ranges::copy(header,words.begin());
                    const auto decoded=Flat::FromDescriptor(descriptor,words);
                    assert(decoded);
                    for (Word m=0;m<layout->levels;++m)
                        for (Word z=0;z<layout->slices;++z)
                            for (Word y=0;y<layout->Height(m);++y)
                                for (Word x=0;x<layout->Width(m);++x) {
                                    const auto at=*layout->Texel(m,x,y,z);
                                    for (Word c=0;c<4;++c)
                                        words[at+c]=100000*(m+bm)+10000*(z+bl)+1000*y+10*x+c;
                                }
                    views.push_back({descriptor,*decoded,std::move(words)});
                }
        for (const auto& a:views) for (const auto& b:views) {
            assert(Flat::BackingDescriptor(a.descriptor)==Flat::BackingDescriptor(b.descriptor));
            assert(a.snapshot.VisitOverlap(b.snapshot,[&](auto lhs,auto rhs){
                return std::ranges::equal(std::span{a.words}.subspan(lhs.first,lhs.count),
                                          std::span{b.words}.subspan(rhs.first,rhs.count));
            }));
            const auto& layout=a.snapshot.layout;
            for (Word m=0;m<layout.levels;++m)
                for (Word z=0;z<layout.slices;++z)
                    for (Word y=0;y<layout.Height(m);++y)
                        for (Word x=0;x<layout.Width(m);++x) {
                            const Word pm=m+a.snapshot.range.base_mip;
                            const Word pz=z+a.snapshot.range.base_layer;
                            const auto& r=b.snapshot.range;
                            const bool visible=pm>=r.base_mip && pm-r.base_mip<r.mip_count &&
                                pz>=r.base_layer && pz-r.base_layer<r.layer_count;
                            const auto at=a.snapshot.MapTexel(b.snapshot,m,x,y,z);
                            assert(at.has_value()==visible);
                            if (at) {
                                const auto source=*layout.Texel(m,x,y,z);
                                assert(std::ranges::equal(std::span{a.words}.subspan(source,4),
                                                          std::span{b.words}.subspan(*at,4)));
                            }
                        }
            assert(!a.snapshot.MapTexel(b.snapshot,layout.levels,0,0,0));
            assert(!a.snapshot.MapTexel(b.snapshot,0,layout.width,0,0));
            assert(!a.snapshot.MapTexel(b.snapshot,0,0,layout.height,0));
            assert(!a.snapshot.MapTexel(b.snapshot,0,0,0,layout.slices));
        }
        const auto& first=views.front();
        auto bad=first.descriptor;
        bad[3]=(bad[3]&0x0fffffffu)|(11u<<28);
        assert(!Flat::FromDescriptor(bad,first.words));
        bad=first.descriptor;
        bad[3]|=15u<<12;
        assert(!Flat::FromDescriptor(bad,first.words));
        bad=first.descriptor;
        bad[5]=7u|(7u<<13);
        assert(!Flat::FromDescriptor(bad,first.words));
        auto changed=first.words;
        changed[0]|=Layout::FixedBorder;
        assert(!Flat::FromDescriptor(first.descriptor,changed));
        changed=first.words;
        changed[0]|=Layout::Integer;
        assert(!Flat::FromDescriptor(first.descriptor,changed));
        changed=first.words;
        changed.pop_back();
        assert(!Flat::FromDescriptor(first.descriptor,changed));
    }
}

static void TestImageAliasBindingPermissions() {
    using K=ResourceKind;
    constexpr Word flag=1u<<18;
    std::array<RawBinding,2> bindings{{
        {{1,2,3,4},0,6,0,K::ImageWriteLow},
        {{5,6,7,8},0,6,4,K::ImageWriteHigh}
    }};
    assert(RawBindingsFit(bindings,6));
    bindings[0].image_alias=true;
    assert(!RawBindingsFit(bindings,6));
    bindings[1].image_alias=true;
    assert(RawBindingsFit(bindings,6));
    assert(bindings[0].Pack()[6]==(flag|(Word(K::ImageWriteLow)<<8)));
    assert(bindings[1].Pack()[6]==(flag|(Word(K::ImageWriteHigh)<<8)|4u));
    bindings[0].kind=K::ImageLow;
    bindings[1].kind=K::ImageHigh;
    assert(RawBindingsFit(bindings,6));
    assert(bindings[0].Pack()[6]==(flag|(Word(K::ImageLow)<<8)));
    assert(bindings[1].Pack()[6]==(flag|(Word(K::ImageHigh)<<8)|4u));
    bindings[1].image_alias=false;
    assert(!RawBindingsFit(bindings,6));
    RawBinding buffer{{1,2,3,4},0,6,0,K::Buffer};
    buffer.image_alias=true;
    assert(!RawBindingsFit(std::span{&buffer,1},6));
    buffer.kind=K::ScalarMemory;
    assert(!RawBindingsFit(std::span{&buffer,1},6));
}

static void TestStorageImageFormatCodec() {
    // Descriptor word 1 has the six-bit data format and four-bit numeric
    // format fields at bits 20 and 26, respectively.
    const auto describe = [](Word data, Word number) {
        return StorageImageFormat::Decode((data << 20) | (number << 26));
    };
    for (Word data : {1u,2u,3u,5u,10u,12u,9u}) {
        const auto codec = describe(data,0);
        assert(codec);
        const auto& format = codec->format;
        // Test every physical code in every component, including both
        // halves of each dword and all packed alpha values. Other fields
        // retain a different value to catch accidental cross-field writes.
        for (Word channel=0;channel<format.components;++channel) {
            const Word max=FormattedBufferLayout::FieldMask(format.FieldBits(channel));
            for (Word code=0;code<=max;++code) {
                std::array<Word,4> raw{};
                for (Word c=0;c<format.components;++c)
                    format.Store(raw,0,c,c==channel?code:
                        FormattedBufferLayout::FieldMask(format.FieldBits(c))/3u);
                std::array<std::uint8_t,16> bytes{};
                for (Word i=0;i<format.Bytes();++i)
                    bytes[i]=static_cast<std::uint8_t>(raw[i/4]>>((i%4)*8));
                const auto pixels=codec->DecodeTexel(std::span{bytes}.first(format.Bytes()));
                assert(pixels);
                assert((*pixels)[channel]==FormattedBufferLayout::Normalize(code,max));
                const auto encoded=codec->EncodeTexel(*pixels);
                assert(encoded && *encoded==bytes);
            }
        }
        const auto half=codec->Canonical(0x3f000000u,0);
        const Word max=FormattedBufferLayout::FieldMask(format.FieldBits(0));
        assert(half==FormattedBufferLayout::Normalize((max+1)/2,max));
        assert(codec->Canonical(0xbf800000u,0)==0u);
        assert(codec->Canonical(0x40000000u,0)==0x3f800000u);
        assert(!codec->Canonical(0x7f800000u,0));
        assert(!codec->Canonical(0x7fc00000u,0));
        assert(!codec->Canonical(0u,format.components));
    }

    for (Word data : {2u,5u,12u,6u}) {
        const auto codec=describe(data,7);
        assert(codec);
        const auto& format=codec->format;
        for (Word channel=0;channel<format.components;++channel) {
            const Word bits=format.FieldBits(channel);
            const Word limit=1u<<bits;
            for (Word code=0;code<limit;++code) {
                std::array<Word,4> raw{};
                format.Store(raw,0,channel,code);
                std::array<std::uint8_t,16> bytes{};
                for (Word i=0;i<format.Bytes();++i)
                    bytes[i]=static_cast<std::uint8_t>(raw[i/4]>>((i%4)*8));
                const auto value=codec->DecodeTexel(std::span{bytes}.first(format.Bytes()));
                const bool special=format.packed_format?
                    ((code>>(bits-5u))==31u):((code&0x7c00u)==0x7c00u);
                assert(value.has_value()!=special);
                if (value) {
                    const auto back=codec->EncodeTexel(*value);
                    assert(back && *back==bytes);
                }
            }
        }
        assert(codec->Canonical(0x3f800000u,0)==0x3f800000u);
        assert(codec->Canonical(0u,0)==0u);
        assert(!codec->Canonical(0x7f800000u,0));
        assert(!codec->Canonical(0x7fc01234u,0));
        if (format.packed_format)
            assert(!codec->Canonical(0xbf800000u,0));
        else {
            assert(codec->Canonical(0x80000000u,0)==0x80000000u);
            assert(codec->Canonical(0x3f801000u,0)==0x3f800000u); // midpoint, even
            assert(codec->Canonical(0x3f803000u,0)==0x3f804000u);
        }
    }

    // No silent conversion for formats whose physical encoding cannot yet
    // be reconstructed exactly or whose component order is remapped.
    for (Word number : {2u,3u,6u,9u,10u,11u,12u,13u})
        assert(!describe(10,number));
    for (Word data : {0u,4u,7u,8u,11u,13u,16u,19u,34u,35u,44u})
        assert(!describe(data,0));
    assert(!describe(1,7) && !describe(3,7) && !describe(10,7));
    const auto r8=describe(1,0);
    assert(r8);
    std::array<std::uint8_t,4> bytes{0,1,127,255}, out{};
    std::array<Word,16> words{};
    assert(r8->DecodeTexels(bytes,words));
    assert(r8->EncodeTexels(words,out) && out==bytes);
    assert(!r8->DecodeTexels(std::span{bytes}.first(3),words));
    assert(!r8->EncodeTexels(words,std::span{out}.first(3)));
    auto invalid=words;
    invalid[0]=0x3f000000u; // canonical UNORM8 cannot encode exactly 0.5
    assert(!r8->EncodeTexels(invalid,out));
    invalid=words;
    invalid[3]=0;
    assert(!r8->EncodeTexels(invalid,out));
    std::array<Word,4> values{0x3f000000u,0,0,0x3f800000u};
    const auto before=values;
    assert(!r8->Convert(values,3) && values==before);
    assert(r8->Convert(values,1));
    assert(values[0]==0x3f008081u);
    const auto rgba=describe(10,0);
    assert(rgba);
    for (const Word mask : {1u,3u,7u}) {
        values={0x3f000000u,0x3e800000u,0x3f400000u,0x3f800000u};
        const auto before_partial=values;
        assert(rgba->Convert(values,mask));
        const Word selected=static_cast<Word>(std::popcount(mask));
        for (Word channel=0;channel<4;++channel) {
            if (channel<selected)
                assert(values[channel]!=before_partial[channel]);
            else
                assert(values[channel]==before_partial[channel]);
        }
    }
    values={0x3f000000u,0x3e800000u,0x40000000u,0xbf800000u};
    const auto sparse_before=values;
    assert(!rgba->Convert(values,5) && values==sparse_before);
}

static void TestNarrowIntegerImageCodec() {
    for (Word data : {1u,2u,3u,5u,9u,10u,12u})
        for (Word number : {4u,5u}) {
            const auto codec=StorageImageFormat::Decode((data<<20)|(number<<26));
            assert(codec && codec->Integer());
            const auto& format=codec->format;
            for (Word channel=0;channel<format.components;++channel) {
                const Word bits=format.FieldBits(channel);
                const Word limit=1u<<bits, sign=limit>>1;
                for (Word code=0;code<limit;++code) {
                    std::array<Word,4> raw{};
                    format.Store(raw,0,channel,code);
                    std::array<std::uint8_t,16> bytes{};
                    for (Word i=0;i<format.Bytes();++i)
                        bytes[i]=static_cast<std::uint8_t>(raw[i/4]>>((i%4)*8));
                    const auto decoded=codec->DecodeTexel(std::span{bytes}.first(format.Bytes()));
                    assert(decoded);
                    const Word value=number==5u?(code^sign)-sign:code;
                    assert((*decoded)[channel]==value);
                    assert(codec->Canonical(value,channel)==value);
                    const auto encoded=codec->EncodeTexel(*decoded);
                    assert(encoded && *encoded==bytes);
                }
                if(number==4u) {
                    assert(!codec->Canonical(limit,channel));
                    assert(!codec->Canonical(~Word{0},channel));
                } else {
                    assert(!codec->Canonical(sign,channel));
                    assert(!codec->Canonical(0u-sign-1u,channel));
                    assert(codec->Canonical(0u-sign,channel)==0u-sign);
                    assert(codec->Canonical(sign-1u,channel)==sign-1u);
                }
            }
            auto pixels=std::array<Word,4>{0,0,0,format.components==4?0u:1u};
            assert(codec->EncodeTexel(pixels));
            const auto before=pixels;
            pixels[format.components-1]=0x40000000u;
            const auto malformed=pixels;
            assert(!codec->Convert(pixels,(1u<<format.components)-1u));
            assert(pixels==malformed);
            pixels=before;
            if(format.components<4) {
                pixels[3]=0x3f800000u;
                assert(!codec->EncodeTexel(pixels));
            }
        }
    for (Word number : {0u, 1u, 4u, 5u}) {
        const auto codec = StorageImageFormat::Decode((14u << 20) | (number << 26));
        assert(codec && codec->format.component_bytes == 4 && codec->format.components == 4);
        const std::array<Word, 5> codes = number == 1
            ? std::array<Word, 5>{0u, 0x40000000u, 0x80000001u, 0xc0000000u, 0xffffffffu}
            : std::array<Word, 5>{0u, 1u, 0x40000000u, 0x80000000u, 0xffffffffu};
        for (const Word code : codes) {
            std::array<Word, 4> raw{};
            for (Word channel = 0; channel < 4; ++channel)
                codec->format.Store(raw, 0, channel, code);
            std::array<std::uint8_t, 16> bytes{};
            for (Word i = 0; i < bytes.size(); ++i)
                bytes[i] = static_cast<std::uint8_t>(raw[i / 4] >> ((i % 4) * 8));
            const auto decoded = codec->DecodeTexel(bytes);
            assert(decoded);
            const auto encoded = codec->EncodeTexel(*decoded);
            assert(encoded && *encoded == bytes);
            for (Word channel = 0; channel < 4; ++channel)
                assert(codec->Canonical((*decoded)[channel], channel) == (*decoded)[channel]);
        }
    }
}

static void TestRaw32ImageBackingKeys() {
    using Flat=FlatImageSnapshot;
    using K=ResourceKind;
    const auto descriptor=[](Word data,Word number,Word base_mip=0,Word layer=0) {
        return Flat::Descriptor{0x100u,(data<<20)|(number<<26),3u|(3u<<14),
            (13u<<28)|(2u<<16)|(base_mip<<12),3u,layer|(layer<<13),0u,0u};
    };
    for(Word data=0;data<64;++data)for(Word number=0;number<16;++number) {
        const auto d=descriptor(data,number);
        const Word expected=(number==4||number==5||number==7)?
            (data==4?1u:data==11?2u:data==14?4u:0u):0u;
        assert(Flat::Raw32Components(d)==expected);
        const auto key=Flat::RawBackingDescriptor(d);
        assert(Flat::RawBackingDescriptor(key)==key);
        if(expected) {
            for(Word other:{4u,5u,7u})
                assert(key==Flat::RawBackingDescriptor(descriptor(data,other,2,3)));
            for(Word other:{0u,1u,2u,3u,6u,8u,9u,10u,11u,12u,13u,14u,15u})
                assert(key!=Flat::RawBackingDescriptor(descriptor(data,other)));
        } else {
            assert(key==Flat::BackingDescriptor(d));
        }
    }
    for(Word a:{4u,11u,14u})for(Word b:{4u,11u,14u})
        assert((Flat::RawBackingDescriptor(descriptor(a,4))==
                Flat::RawBackingDescriptor(descriptor(b,7)))==(a==b));
    auto base=descriptor(14,7);
    const auto key=Flat::RawBackingDescriptor(base);
    for(Word word=0;word<8;++word) {
        // Non-view bits (address, extent, swizzle, pitch, metadata and
        // reserved fields) remain part of the backing identity.
        const Word bit=word==1?0u:word==3?0u:word==5?31u:0u;
        auto altered=base;
        altered[word]^=1u<<bit;
        assert(key!=Flat::RawBackingDescriptor(altered));
    }

    const auto a=descriptor(4,4);
    const auto b=descriptor(4,7,1);
    const auto pair=[](const Flat::Descriptor& descriptor,Word first,Word count,Word sgpr,
                       bool write) {
        std::array<Word,4> low{},high{};
        std::copy_n(descriptor.begin(),4,low.begin());
        std::copy_n(descriptor.begin()+4,4,high.begin());
        std::array<RawBinding,2> result{{
            {low,first,count,sgpr,write?K::ImageWriteLow:K::ImageLow},
            {high,first,count,sgpr+4,write?K::ImageWriteHigh:K::ImageHigh},
        }};
        result[0].image_alias=true;
        result[1].image_alias=true;
        return result;
    };
    for(bool reverse:{false,true}) {
        const auto first=pair(a,0,64,0,true);
        for(Word offset:{0u,1u,63u,64u,65u}) {
            const auto second=pair(b,offset,32,8,false);
            const auto table=reverse?
                std::array<RawBinding,4>{second[0],second[1],first[0],first[1]}:
                std::array<RawBinding,4>{first[0],first[1],second[0],second[1]};
            assert(RawBindingsFit(table,128)==(offset>=64u));
        }
        for(Word offset:{0u,64u}) {
            const auto duplicate=pair(a,offset,64,8,false);
            const auto table=reverse?
                std::array<RawBinding,4>{duplicate[0],duplicate[1],first[0],first[1]}:
                std::array<RawBinding,4>{first[0],first[1],duplicate[0],duplicate[1]};
            assert(RawBindingsFit(table,128)==(offset==0u));
        }
    }
}

static void TestCoherentImageTexelCodecs() {
    using Flat = FlatImageSnapshot;
    struct FormatCase {
        Word data;
        Word number;
        Word bytes;
    };
    // The physical codec does not depend on the shader's numerical
    // interpretation, channel count or normalization.
    std::vector<FormatCase> cases;
    for (const auto [data, bytes] : std::array<std::array<Word,2>,7>{{
             {1,1},{2,2},{3,2},{5,4},{9,4},{10,4},{12,8}}})
        for (Word number : {0u,4u,5u})
            cases.push_back({data,number,bytes});
    for (const auto [data, bytes] : std::array<std::array<Word,2>,2>{{{4,4},{11,8}}})
        for (Word number : {4u,5u,7u})
            cases.push_back({data,number,bytes});
    for (Word number : {0u,1u,4u,5u,7u})
        cases.push_back({14u,number,16u});
    const auto word = [](FormatCase f) { return (f.data << 20u) | (f.number << 26u); };
    const auto descriptor = [&](FormatCase f) {
        return Flat::Descriptor{0x100u,word(f),3u|(3u<<14u),
            (13u<<28u)|(2u<<16u),2u,2u<<13u,0u,0u};
    };

    for (const auto& a : cases) {
        const auto from = CoherentImageCodec::Decode(word(a));
        assert(from && from->Bytes()==a.bytes);
        const auto key = Flat::CoherentBackingDescriptor(descriptor(a));
        assert(Flat::CoherentBackingDescriptor(key)==key);
        for (const auto& b : cases) {
            const bool compatible = a.bytes == b.bytes;
            const auto to = CoherentImageCodec::Decode(word(b));
            const auto transfer = CoherentImageTransfer::Describe(word(a),word(b));
            assert(to && transfer.has_value()==compatible);
            assert((key==Flat::CoherentBackingDescriptor(descriptor(b)))==compatible);
            if (!compatible)
                continue;
            // Enumerate every 8-bit value, then exercise every bit
            // independently and combined across the entire physical texel.
            const auto check = [&](const std::array<std::uint8_t,16>& physical) {
                const auto raw = std::span{physical}.first(a.bytes);
                const auto av = from->Decode(raw);
                const auto bv = to->Decode(raw);
                assert(av && bv);
                assert(from->Encode(*av)==physical);
                assert(to->Encode(*bv)==physical);
                assert(transfer->Texel(*av)==bv);
                assert(transfer->Equal(*av,*bv));
                std::array<Word,4> copy{};
                assert(transfer->Valid(*av));
                transfer->CopyValidated(*av,copy);
                assert(copy==*bv);
                auto changed=*bv;
                changed[0]^=1u;
                assert(!transfer->Equal(*av,changed));
                assert(!transfer->Equal(std::span{*av}.first(3),*bv));
                assert(!transfer->Valid(std::span{*av}.first(3)));
            };
            for (Word bit=0;bit<a.bytes*8;++bit) {
                std::array<std::uint8_t,16> physical{};
                physical[bit/8]=static_cast<std::uint8_t>(1u<<(bit%8));
                check(physical);
                for (Word k=0;k<a.bytes;++k)physical[k]^=255u;
                check(physical);
            }
            for (Word pattern=0;pattern<256;++pattern) {
                std::array<std::uint8_t,16> physical{};
                for (Word k=0;k<a.bytes;++k)
                    physical[k]=static_cast<std::uint8_t>(pattern+37u*k);
                check(physical);
            }
        }
    }

    // Independent, explicit physical values: these are not floating
    // numeric casts. R32 bits become four adjacent 8-bit components.
    const auto rgba = CoherentImageTransfer::Describe(4u<<20u|4u<<26u,10u<<20u);
    assert(rgba);
    const std::array<Word,4> bits{0xff800100u,0,0,1};
    const auto normalized = rgba->Texel(bits);
    assert(normalized && (*normalized)[0]==0 && (*normalized)[1]==0x3b808081u &&
           (*normalized)[2]==0x3f008081u && (*normalized)[3]==0x3f800000u);
    const auto signed8 = CoherentImageTransfer::Describe(4u<<20u|4u<<26u,10u<<20u|5u<<26u);
    assert(signed8);
    const std::array<Word,4> signed_expected{0,1,0xffffff80u,0xffffffffu};
    assert(signed8->Texel(bits)==signed_expected);
    const auto reversed = CoherentImageTransfer::Describe(10u<<20u|5u<<26u,4u<<20u|7u<<26u);
    assert(reversed && reversed->Texel(signed_expected)==bits);
    // Reject a noncanonical normalized component and nonphysical padding.
    auto malformed=*normalized;
    malformed[1]=0x3f000000u;
    const auto back = CoherentImageTransfer::Describe(10u<<20u,4u<<20u|4u<<26u);
    assert(back && !back->Texel(malformed));
    auto wrong_padding=bits;
    wrong_padding[3]=0x3f800000u;
    assert(!rgba->Texel(wrong_padding));

    // Different physical layouts with the same number of bytes are not
    // admitted unless every possible code can be preserved.
    for (Word unsupported : {1u<<20u|7u<<26u,4u<<20u|1u<<26u,
                             7u<<20u|7u<<26u,8u<<20u,
                             10u<<20u|9u<<26u,35u<<20u})
        assert(!CoherentImageCodec::Decode(unsupported));
    for (Word data=0;data<64;++data)for (Word number=0;number<16;++number) {
        const Word w=(data<<20u)|(number<<26u);
        const auto expected=std::ranges::find_if(cases,[&](const auto& f) {
            return f.data==data && f.number==number;
        });
        assert(Flat::ReinterpretableBytes(w)==(expected==cases.end()?0u:expected->bytes));
    }
}

static void TestPartialImageCodecs() {
    using Flat=FlatImageSnapshot;
    for (Word data : {1u,2u,3u,5u,9u,10u,12u}) {
        const Word word=(data<<20u)|(1u<<26u);
        const auto codec=CoherentImageCodec::Decode(word);
        assert(codec && !codec->raw32);
        assert(!Flat::ReinterpretableBytes(word) && Flat::CoherentBytes(word)==codec->Bytes());
        const auto& format=codec->codec.format;
        for (Word channel=0;channel<format.components;++channel) {
            const Word bits=format.FieldBits(channel),limit=1u<<bits,sign=limit>>1u;
            for (Word code=0;code<limit;++code) {
                std::array<Word,4> raw{};
                format.Store(raw,0,channel,code);
                std::array<std::uint8_t,16> bytes{};
                for (Word i=0;i<codec->Bytes();++i)
                    bytes[i]=static_cast<std::uint8_t>(raw[i/4]>>((i%4)*8));
                const auto decoded=codec->Decode(std::span{bytes}.first(codec->Bytes()));
                // The most negative code and the next code both represent
                // -1. Only the canonical latter code is reversible.
                assert(bool(decoded)==(code!=sign));
                if(decoded) {
                    assert(codec->Encode(*decoded)==bytes);
                    const auto canonical=codec->codec.Canonical((*decoded)[channel],channel);
                    assert(canonical==(*decoded)[channel]);
                }
            }
            assert(codec->codec.Canonical(0xc0000000u,channel)==0xbf800000u);
            assert(codec->codec.Canonical(0x40000000u,channel)==0x3f800000u);
            assert(codec->codec.Canonical(0x80000000u,channel)==0u);
            assert(!codec->codec.Canonical(0x7fc00000u,channel));
        }
    }
    // Raw UINT and partial codecs may share a physical allocation only
    // if the particular texel has a unique representation in both.
    const auto to_half=CoherentImageTransfer::Describe(4u<<20u|4u<<26u,5u<<20u|7u<<26u);
    const auto from_half=CoherentImageTransfer::Describe(5u<<20u|7u<<26u,4u<<20u|4u<<26u);
    assert(to_half && from_half);
    const std::array<Word,4> half_bits{0x80003c00u,0,0,1};
    const std::array<Word,4> expected{0x3f800000u,0x80000000u,0,0x3f800000u};
    assert(to_half->Texel(half_bits)==expected);
    assert(from_half->Texel(expected)==half_bits);
    for (Word raw:{0x7c00u,0x7c01u,0x7e00u,0xfc00u,0xffffu}) {
        const std::array<Word,4> low{raw,0,0,1};
        const std::array<Word,4> high{raw<<16u,0,0,1};
        assert(!to_half->Texel(low));
        assert(!to_half->Texel(high));
    }
    const auto to_snorm=CoherentImageTransfer::Describe(4u<<20u|4u<<26u,10u<<20u|1u<<26u);
    assert(to_snorm);
    for (Word c=0;c<4;++c) {
        const std::array<Word,4> invalid{0x80u<<(8u*c),0,0,1};
        assert(!to_snorm->Texel(invalid));
        const std::array<Word,4> valid{0x81u<<(8u*c),0,0,1};
        const auto normalized=to_snorm->Texel(valid);
        assert(normalized && (*normalized)[c]==0xbf800000u);
    }
    const auto packed=CoherentImageTransfer::Describe(4u<<20u|4u<<26u,6u<<20u|7u<<26u);
    assert(packed);
    const std::array<Word,4> ones{(15u<<6u)|(15u<<17u)|(15u<<27u),0,0,1};
    assert((packed->Texel(ones)==std::array<Word,4>{0x3f800000u,0x3f800000u,0x3f800000u,0x3f800000u}));
    for(Word invalid:{31u<<6u,31u<<17u,31u<<27u}) {
        const std::array<Word,4> bits{invalid,0,0,1};
        assert(!packed->Texel(bits));
    }
}

static void TestCoherentImageDestinationSelections() {
    using Flat=FlatImageSnapshot;
    const auto descriptor=[](Word data,Word number,Word selection) {
        return Flat::Descriptor{0x100u,(data<<20u)|(number<<26u),3u|(3u<<14u),
                                (13u<<28u)|(2u<<16u)|selection,2u,2u<<13u,0,0};
    };
    const std::pair<Word,Word> formats[]={{1,0},{2,7},{3,4},{4,5},{5,1},{6,7},
                                         {9,0},{10,5},{11,7},{12,0},{14,7}};
    for(const auto& [data,number]:formats) {
        const auto full=descriptor(data,number,0xfacu);
        const auto key=Flat::CoherentBackingDescriptor(full);
        const Word count=Flat::CoherentComponents(full[1]);
        assert(count>=1&&count<=4);
        const Word used=(1u<<(3u*count))-1u;
        for(Word selection=0;selection<4096;++selection) {
            const auto view=descriptor(data,number,selection);
            const bool identity=(selection&used)==(0xfacu&used);
            assert(Flat::IdentityPhysicalSelection(view[1],view[3])==identity);
            assert((Flat::CoherentBackingDescriptor(view)==key)==identity);
        }
    }
    // Missing components may differ, but a physical channel swap may not.
    const auto single=descriptor(4,4,4u|(1u<<9u));
    const auto four=descriptor(10,0,0xfacu);
    assert(Flat::CoherentBackingDescriptor(single)==Flat::CoherentBackingDescriptor(four));
    auto remapped=four;
    remapped[3]=(remapped[3]&~63u)|5u|(4u<<3u);
    assert(Flat::CoherentBackingDescriptor(single)!=Flat::CoherentBackingDescriptor(remapped));
    auto address=single;
    address[0]++;
    assert(Flat::CoherentBackingDescriptor(address)!=Flat::CoherentBackingDescriptor(four));
    auto pitch=single;
    pitch[4]^=1u<<13u;
    assert(Flat::CoherentBackingDescriptor(pitch)!=Flat::CoherentBackingDescriptor(four));
}

int main() {
    TestCoherentImageDestinationSelections();
    TestPartialImageCodecs();
    TestCoherentImageTexelCodecs();
    TestRaw32ImageBackingKeys();
    TestNarrowIntegerImageCodec();
    TestStorageImageFormatCodec();
    TestFlatImageDescriptorMapping();
    TestImageAliasBindingPermissions();
    TestIndependentImageSubresources();
    TestComputeReplaySchedule();
    TestInterleavedPollingWorkgroups();
    TestReadOnlyBatchCapacity();
    TestDescriptorTable();
    TestDiscoveryTransactions();
    TestScalarSnapshotAliases();
    TestExactImagePairs();
    using namespace Shader::Virtual;
    using namespace Shader::Virtual::Gpu;
    assert(GroupWords(0, 0) == 0);
    assert(GroupWords(1025, 0) == 0);
    assert(GroupWords(1, 16385) == 0);
    const Instruction op{Op::WriteLane, 5, 6, 7, 0x0123456789abcdefull};
    const auto packed = PackInstruction(op);
    assert(packed[0] == 12 && packed[1] == 5 && packed[2] == 6 && packed[3] == 7);
    assert(packed[4] == 0x89abcdefu && packed[5] == 0x01234567u);
    WorkgroupState group(65, 4);
    auto waves = group.Waves();
    waves[0].SetScalar(127, 77);
    waves[0].SetVector(255, 63, 99);
    waves[0].exec = LaneBit(63);
    waves[1].SetVector(1, 0, 123);
    const LdsWord lds[] = {{456, 15}};
    auto state = PackInitialGroup(65, waves, lds);
    assert(state.size() == GroupWords(65, 1));
    assert(state[HeaderWords + Exec] == 0 && state[HeaderWords + Exec + 1] == 0x80000000u);
    assert(state[HeaderWords + Sgpr + 127] == 77);
    assert(state[HeaderWords + SgprDefined + 127] == 1);
    assert(state[HeaderWords + Vgpr + 255 * Width + 63] == 99);
    assert(state[HeaderWords + VgprDefined + 255 * 2 + 1] == 0x80000000u);
    assert(state[HeaderWords + WaveWords + Exec] == 1);
    assert(state[HeaderWords + WaveWords + Vgpr + Width] == 123);
    assert(state[state.size() - 2] == 456 && state.back() == 15);
    assert(PackInitialGroup(64, waves, lds).empty());
    assert(!ReadExport(state, 65, 1, 0, 12, 0));
    const Instruction export_code[] = {
        {Op::VImm, 0, 0, 0, 0x12345678u}, {Op::Export, 12, 1, 1, 0}, {Op::Halt},
    };
    WorkgroupState stage(65, 0);
    assert(stage.Run(export_code, 10) == Status::Halted);
    state = PackWorkgroup(65, stage, Status::Halted);
    for (Word i = 0; i < 65; ++i) {
        assert(ReadExport(state, 65, 0, i, 12, 0) == 0x12345678u);
        assert(!ReadExport(state, 65, 0, i, 12, 1));
    }
    assert(!ReadExport(state, 65, 0, 65, 12, 0));
    assert(state[HeaderWords + ExportDone] == 1);
    assert(state[HeaderWords + WaveWords + ExportDone] == 1);
    std::cout << "virtual GPU ABI checks passed\n";
}
