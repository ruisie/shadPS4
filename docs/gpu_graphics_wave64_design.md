# Graphics wave64 legalization: detailed design and decision record

Baseline: 8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1. No implementation or GPU execution is claimed by this document.

## Normative boundary and feasibility decision
Vulkan shader execution scopes: https://docs.vulkan.org/spec/latest/chapters/shaders.html (Workgroup, Subgroup, Group Operations, Helper Invocations).
- Ordinary vertex, tessellation, geometry and fragment stages do not have compute-style workgroups. Subgroup collectives communicate only within a physical subgroup. Storage-buffer visibility, memory barriers, interlock and atomic polling do not create a general cross-subgroup execution rendezvous or guarantee forward progress.
- Required subgroup size is stage-specific, not simply a device maximum: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceSubgroupSizeControlProperties.html and https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineShaderStageCreateInfo.html. Check enabled features, supported stages/operations and effective size, including variable-size stages.
- Fragment helper invocations, coverage, implicit derivatives, sample frequency and discard constrain alternatives; helper invocations cannot generally publish storage-buffer values. See https://docs.vulkan.org/spec/latest/chapters/fragops.html.
- Graphics invocation grouping can be implementation dependent. A draw ID or vertex index divided by 64 is not evidence of the PS4 physical wave composition. Even native subgroup64 is not sufficient for an operation depending on a different guest grouping. AMD public GCN manuals https://gpuopen.com/amd-gpu-architecture-programming-documentation/ are references, not proof of PS4-specific scheduling.
- There is no general portable lowering of arbitrary GCN wave64 communication to ordinary wave32 graphics shaders. A different execution/pipeline strategy is necessary for the residual cases. This is a design constraint, not an assumption that the game needs every residual case.

## Existing source evidence
- frontend/translate/data_share.cpp:104-121 translates READFIRSTLANE, READLANE and WRITELANE into IR; 329-359 constructs swizzle using lane identity, quad or 32-lane partition.
- frontend/translate/vector_alu.cpp:757-760 constructs MaskedBitCount; comparisons around 1256-1387 use Ballot and EXEC; carry around 1653 and 1984-1992 uses Ballot/VCC. Thus scalar-looking arithmetic can depend on guest wave masks.
- frontend/translate/translate.cpp:448-459 and 816 read EXEC using Ballot, 1119 writes EXEC via InverseBallot.
- ir/passes/readlane_elimination_pass.cpp resolves immediate lane read/write chains and some Phi graphs; does not implement general cross-half communication. Review immediate values, Phi cycles, lane normalization, dominance and control conditions.
- ir/passes/lower_hardware_intrinsics.cpp lowers MaskedBitCount to physical SubgroupLtMask and FPCmpClass for limited class masks; also replaces residual PackedAncillary value with zero after recognized extracts. Review any residual uses before replacing.
- ir/passes/lower_wave64_pass.cpp skips graphics, native64 and groups <=32; warnings on divergent cases do not prove semantic legalization. Its original worklist collects some readlane/ballot/mbcnt uses, not all guest collectives.
- backend/spirv/emit_spirv_warp.cpp uses physical subgroup builtins, asserts native64 for WaveId, returns zero for WriteLane. Remove assumptions only after replacing with equivalent paths.

## Wave opcode obligations
All rows are proposed semantic/implementation contracts requiring validation against the relevant PS4 GCN variant. They do not certify current code.
| Opcode | Required semantic information | Wave32 graphics strategy |
|---|---|---|
| LaneId | guest lane identity 0..63, topology | use physical identity only with proof of equivalence or observed relevant bits; otherwise explicit modeled lane |
| WaveId | guest wave identity, stage definition | resolve only with known guest topology; otherwise unsupported |
| SubgroupId | physical subgroup identity (host-only) | do not expose as guest wave identity |
| QuadBroadcast | logical 4-lane quad, target validity | native quad only with verified mapping and stage/active rules |
| Shuffle | target lane expression, valid source | same proven partition or reconstruct source; otherwise alternate execution |
| ShuffleXor | XOR mask and target lane | prove target remains within matched physical partition; otherwise alternate execution |
| ReadFirstLane | guest EXEC/first eligible lane and empty-mask rule | uniform or proven same selected lane; otherwise alternate execution |
| ReadLane | guest register value at selected lane, including lane normalization and inactive-lane semantics | uniform, static dataflow or safe replay; physical read only if source is in same mapped subgroup |
| WriteLane | only targeted guest VGPR lane changes; check EXEC exception rules | logical-lane select, independent of native EXEC only if old and new values and lane identity are represented; eliminate if proven dead |
| Ballot | full 64-bit guest predicate mask and eligible lane set | eliminate mask roundtrip if exact; full live mask cannot be substituted with a local 32-bit mask |
| BallotFindLsb | first set bit of 64-bit mask incl. empty behavior | pure integer operation on full mask, independent of physical subgroup |
| InverseBallot | test bit at guest logical lane | explicit logical lane and full mask; eliminate proven roundtrip |
| DataAppend | guest GDS/LDS counter, ordering and return semantics | resource/atomic strategy; verify actual address and synchronization, not just wave |
| DataConsume | corresponding decrement/counter behavior | as above; not a generic subgroup operation |
| GroupAny | any over eligible guest lanes | local subgroup only if equivalence proven, or independent full-wave execution |
Related: MaskedBitCount32 requires guest lane ID and both halves of guest mask; Get/SetExec, Get/SetVcc and scalar branches must preserve guest scope and active-lane semantics. Do not infer guest-wide uniformity from physical subgroup uniformity.

## Selected lowering strategies, in order
G0: no observable wave dependence. Pure lane-local operations and guest-mask bookkeeping reduced to per-invocation conditions where proof holds. Preserve scalar side effects, mask observations and defined inactive-lane state.
G1: native64. Require stage capability, guaranteed effective 64, relevant topology/active-lane equivalence. Use only supported subgroup operations; verify before emission.
G2: proven local or eliminated dependency. Analyze SSA value graph and control flow, including Phi edge predicates and cycles. Classify each value by scope (constant, per-dispatch, per-draw, guest-wave, guest-quad, guest-lane, unknown; not a simple total order). A value uniform per host subgroup is not necessarily uniform across guest wave. For immutable inputs, require correct binding lifetime and no aliasing/writes. A read of a lane expression may be substituted with a recomputation only if all its leaves can be reconstructed for that target, exact guest control path and mask behavior are known, and the slice has no side effects, volatile/atomic loads, clocks, derivatives or unknown operations. Bound recursion and code expansion; failure is not equivalence.
G3: restricted vertex compute prepass. Not a universal fallback. Eligibility: supported draw topology and known guest vertex-to-lane mapping; vertex inputs reconstructible; no unreproduced side effects, tessellation/geometry interactions, transform feedback, unknown primitive restart or dynamic ordering. In particular, do not assume VertexIndex modulo 64 establishes guest grouping. Use explicit draw-derived invocation table (draw, instance, guest lane, input index, validity). Execute 64 logical lanes per group (or verified virtual wave strategy) and export clip position and all required varyings/clip/cull distances to temporary storage. Use a passthrough vertex shader to fetch by validated invocation key; preserve index/instance/base offsets, primitive topology, interpolation qualifiers and provoking vertex rules. Distinguish indexed reuse and repeated vertex execution; reject when equivalence is unproved. Insert compute-write to vertex-read synchronization and manage transient buffer lifetime/aliasing. Compare with reference output and final render on native64 vs wave32. Initially restrict to synthetic controlled draws; eligibility does not claim PS4 guest grouping knowledge.
G4: restricted fragment alternative. No ordinary fragment prepass using a storage-buffer spin rendezvous. Explore controlled two-pass capture and compute only for shaders with reconstructible coverage, sample/quad/helper mapping, no unknown derivatives/implicit LOD, side effects, depth/stencil/discard dependencies or blending order changes; an input-only fragment capture may not capture helper state. For general case, a software/compute rasterization pipeline with explicit guest wave scheduling is a separate renderer research task, not a small IR transform. Requires guest rasterization/grouping model and validation against real behavior. Do not mark as solved.
G5: structured unsupported result. If all applicable strategies fail, return diagnostic with guest PC, shader hash, stage, opcode, failed proof, capability profile. No modulo32 mapping of arbitrary 63, zero stub, local min substituted for global min, or silent approximate draw. No invalid GPU dispatch. Unsupported is not correct rendering.

## Interfaces and invariants
Add one wave scope field or distinct named guest/physical operations to existing IR, not a second IR. Add GuestWaveRequirements analysis and per-stage WaveLoweringPlan {strategy, effective size, scope proof, dependencies, required resources, failure reason}. Plan must be passed through pipeline cache, shader compilation and render scheduling; cache key includes effective capabilities and version. Resource changes in G3/G4 are renderer-level plans, not emitter-only substitutions.
For every remaining guest operation either prove a transformation, lower it with explicit guest state, or reject. Never select strategy using vendor name alone. Validate stage legal feature usage and no unresolved guest collective before SPIR-V emission. Use diagnostics to prioritize actual encountered unsupported shaders, not game-specific patches.

## Counterexamples and tests
- For a guest array x[0..63], x[31]=7 and x[63]=99, a Wave32 local read of lane31 on lower half cannot return 99 for readlane(63). Modulo32 is incorrect in general. A minimum of two half-wave minima is not equivalent to either local minimum unless all observable uses establish equivalence.
- Full Ballot with predicate true on lanes 0 and 63 has bits 0 and 63 set; physical subgroup ballot returns only its local bits. A compare->ballot->EXEC roundtrip may simplify to a local predicate only with proof that mask has no other observation and guest scalar control is preserved.
- Cross-subgroup communication without a guaranteed execution rendezvous can hang when producer invocations are not scheduled; visibility barriers alone do not solve execution ordering.
- Unit tests: lane-local versus cross-half reads; uniform constants; divergent Phi; dynamic lane; inactive/partial masks; quad boundary; full ballot, mask carry and scalar branch; indexed/instanced vertex draws; fragment derivative/helper and discard negative cases. For G3/G4 add negative eligibility cases. Compare CPU semantic oracle, native wave64 and real wave32 output on defined cases. Use SPIR-V validation as an additional check, not proof of equivalence.

## Implementation decision
G0/G1/G2 are preferred native strategies. G3 is a restricted optimization; G4 is a whole-draw virtual execution candidate with cross-layer contracts specified in [detailed design](gpu_shader_detailed_design.md). G5 is an explicit unsupported result, not successful rendering. Before any production implementation, close the preimplementation design review gates in the detailed design, including graphics feasibility. Generic graphics wave64 equivalence remains open.
