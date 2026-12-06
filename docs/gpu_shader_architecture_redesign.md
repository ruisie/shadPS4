# GPU shader architecture redesign

Status: native lowering and virtual Compute admission are integrated with
regular dispatch. Restricted Graphics replay is available through explicit opt-in.
General Graphics Wave64 equivalence and hardware verification remain open.
See the [current implementation status](gpu_shader_implementation_status.md)
for executable subsets and remaining gates.
Baseline: 8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1 (main). Existing integration/compatibility-20261202 is a reference, not a dependency.

## Goals
Preserve the observable PS4 GCN semantics across host GPUs; retain a single existing typed SSA IR and Vulkan/SPIR-V; separate guest decoding/analysis from host capability-dependent lowering. Do not add a second full IR, vendor-specific compiler forks, or title-specific shader patches. Unsupported paths must be diagnosed before invalid GPU submission. Strict mode is the default; any explicitly optional approximations must be separately identified, keyed and tested.

## Baseline audit
Source inventory: root CMakeLists.txt, tests/CMakeLists.txt, shader_recompiler frontend, recompiler.cpp, profile.h, ir/opcodes.inc, ir/program.h, ir/passes/ir_passes.h, targeted pass and SPIR-V emitters, Vulkan pipeline cache and instance, existing GCN test runner. All 424 declared IR opcodes are inventoried below; their individual semantics have not yet been exhaustively verified. Findings are static observations, not reproduced runtime defects.

| ID | Evidence on baseline | Disposition |
|---|---|---|
| A01 | frontend/translate/vector_alu.cpp: V_CVT_F16_F32 and V_CVT_F32_F16 branch on profile.support_float16 | retain guest conversion semantics; move native vs packed realization to lowering |
| A02 | frontend/translate/translate.cpp and vector_interpolation.cpp consult barycentric features and needs_manual_interpolation | represent guest interpolation/export semantics first; lower against stage features |
| A03 | ir/passes/lower_wave64_pass.cpp: LowerWave64BallotPass returns for non-compute, wave64 or workgroup size <=32 | stage-aware wave strategy; no blind subgroup substitution |
| A04 | same pass: immediate ReadLane, certain Ballot users and MaskedBitCount32; warnings for divergent flow; scratch calculation and lane masks assume a restricted topology | prove mapping, convergence, scratch bounds and coverage |
| A05 | backend/spirv/emit_spirv_warp.cpp: EmitWriteLane returns zero; EmitReadLane uses physical subgroup broadcast; EmitWaveId asserts size64 | define guest read/write behavior and require all remaining physical subgroup operations to be legalized |
| A06 | recompiler.cpp calls LowerFp64ToFp32 when unsupported | reject or implement equivalent precision; never silently narrow in strict mode |
| A07 | ir/passes/shared_memory_to_storage_pass.cpp mixes 32/64-bit atomics in spill switch; IR opcode list lacks several corresponding 64-bit buffer operations | preserve width, old value, ordering, address domain; select equivalent backing before emission |
| A08 | ir/passes/shader_info_collection_pass.cpp clears DMA and readconst flags if disabled or BDA unsupported | resolve addresses with proven alternative or report unsupported; metadata alone cannot legalize operations |
| A09 | profile.h and vk_pipeline_cache.cpp combine device features, driver workarounds, user settings | separate capabilities, workarounds, policy and effective stage configuration |
| A10 | tests/gcn/translator.cpp uses profile.subgroup_size=32, 1x1x1 compute, direct Translator and ResourceTrackingPassStub; tests do not exercise complete production pipeline | extend existing Vulkan runner and add CPU oracle, production-pipeline tests |

## Design and ownership
1. Decode and lift: frontend/decode.*, frontend/translate/*. Accept guest code and guest RuntimeInfo. No host capability decisions. Preserve guest PC provenance, register widths, scalar/vector distinctions, EXEC/VCC/SCC, memory space, operands, flags and observable side effects. Unsupported decoded instructions produce structured diagnostics.
2. Shared IR and analysis: retain IR::Program, SSA and CFG/ASL representations. Define opcode semantic contracts (guest or host scope, type, active-lane rules, memory scope/order, side effects, required stage, defined/undefined result). Add explicit guest vs physical subgroup operation names or metadata within the same IR where meanings differ. No unqualified ReadLane or Ballot surviving legalization. Keep guest optimization independent of device; use conservative uniformity lattice (constant, guest-wave uniform, workgroup uniform, divergent/unknown; scope relationships explicitly represented). Never infer uniformity from absence of one known divergent input.
3. Host lowering: backend/spirv/lowering/ owns stage-specific legalization and required resource/synchronization decisions; can transform CFG, IR, resources and metadata before emit. Existing pass implementations can be relocated incrementally, not rewritten merely to rename. Separate shared transformation rules, wave, memory, atomics, numeric, resources, graphics and driver workarounds. Dependency order matters: analyze guest semantics; choose stage execution and wave strategy; plan resource layout/LDS/scratch and address strategy jointly; lower operations and control flow; repair SSA and bindings; finalize metadata; verify. Do not assume all rewrites can occur at final per-instruction emission.
4. SPIR-V emission: shared emitter for legalized operations. No implicit guest wave interpretation or semantic fallback. Feature selection must agree with enabled Vulkan features and effective pipeline stage size. Generate SPIR-V and metadata from same lowering plan; validate before module creation.
5. Vulkan runtime: query actual device features and stage supportedOperations, supportedStages, min/max subgroup size, requiredSubgroupSizeStages, workgroup size limits, shared memory, integer/atomic types, memory model, graphics feature support, formats, descriptor limits. Separate device facts, driver workaround policy and explicit user policy; include effective stage size, plan, policies and compiler semantic version in cache keys; invalidate incompatible serialized shaders.

### Proposed interfaces (illustrative C++, no ABI commitment)
```cpp
DecodeResult DecodeGuest(code, GuestShaderInfo);
Result<IR::Program, CompileDiagnostic> LiftGuest(decoded, guest_runtime);
Result<GuestAnalysis, CompileDiagnostic> AnalyzeGuest(IR::Program&);
Result<LoweringPlan, CompileDiagnostic> PlanLowering(const IR::Program&, const GuestAnalysis&,
                                                    const HostCapabilities&, const DriverWorkarounds&,
                                                    const CompilePolicy&, ShaderStage);
Result<void, CompileDiagnostic> LowerForSpirv(IR::Program&, const LoweringPlan&);
Result<void, CompileDiagnostic> VerifyLowered(const IR::Program&, const LoweringPlan&);
Result<SpirvModule, CompileDiagnostic> EmitSpirv(const IR::Program&, const LoweringPlan&);
```
Actual signatures must fit existing Info ownership, pools, RuntimeInfo, bindings and caching. LoweringPlan is configuration, not another IR. CompileDiagnostic includes guest PC/opcode, IR opcode, stage, shader hash, missing capability and failed invariant. Failure must propagate to pipeline/rasterizer without invalid submission or false success; do not claim unsupported draws render correctly.

### Wave design
Guest wave is 64 lanes. Define lane identity, valid lane set, EXEC, VCC, scalar state, inactive and partial-wave behavior using GCN semantics; distinguish physical invocations from guest lanes. Select native64 only if fixed/effective subgroup size, required operations, stage, invocation mapping and active-lane behavior are established. Native size alone is insufficient.
Compute non-native strategy: use guest local invocation mapping, not an assumed correspondence between subgroup ID and guest wave ID. Plan a per-logical-wave scratch array and explicit bounds; for collectives write each live value/valid bit, synchronize all participating workgroup invocations, read target within the same logical wave, synchronize before reuse. Keep inactive/tail slots and guest EXEC distinct. Barrier-based paths require convergence at each dynamic barrier; use proven predication/structured state machine only if guest side effects and workgroup barrier rendezvous remain equivalent. If not proven, reject. Test 1/31/32/33/63/64/65/96/128 invocations, multidimensional groups, masked and divergent branches/loops, multiple logical waves, dynamic read/write lanes, ballot/first lane, shuffle, wave ID, masked bit count. Other host subgroup widths use only validated mapping rules.
Graphics: native64 when verified; otherwise eliminate communication using proven guest-wide uniformity or safe recomputation; quad-local lowering requires verified guest/host quad mapping. Never replace a wave64 aggregate by a wave32 aggregate unless observational equivalence is proved. Arbitrary cross-subgroup communication in ordinary vertex/fragment shaders is not guaranteed by Vulkan. Vertex compute prepass is a research path requiring preservation of invocation topology, indexing, instancing, side effects and pipeline state. Fragment alternative requires rasterization coverage, derivatives, helper invocations, depth/stencil, discard, blending and side effects. Do not mark general graphics wave64-on-wave32 solved; fail explicitly for unlowerable operations.

### Memory, atomics, SRT, numeric
Plan guest LDS and compiler scratch together; alignment, overflow-safe size math, per-workgroup isolation, lifetime, dispatch synchronization and buffer limits are mandatory. Storage backing must preserve guest address aliasing and barrier semantics. Use native equivalent atomics when supported; alternative storage or CAS only where scope, width, ordering, return value, aliasing and progress are equivalent. A 32-bit atomic pair is not a 64-bit atomic; a spinlock is not automatically safe on SIMT hardware. No narrowing.
Separate guest resource/address expressions from Vulkan descriptor/binding resolution. Resolve constant SRT accesses by sound data-flow analysis; dynamic access uses an equivalent validated address path, with bounds, alignment, permissions and lifetime. BDA/DMA disabled must not imply a fabricated result; use an equivalent descriptor/storage path where proven, otherwise report unsupported.
Preserve FP bit widths, rounding, denormals, NaNs and signed zero per guest instruction; packed FP16 and FP64 software paths need dedicated tests. Do not assume fast math is exact. Keep memory scope/order and execution scope separate in synchronization. Driver workarounds scoped to verified driver conditions; feature-specific lowering reused across vendors.

## Test and acceptance plan
Reuse tests/gcn and GTest Vulkan runner; add tests for full TranslateProgram/production pipeline, capability selection and negative cases. Existing single-lane tests retained. Add an independently implemented CPU GCN semantic reference for supported instruction subsets (not a full game renderer), anchored in AMD ISA documentation and, when available, PS4 hardware observations. Compare register values, masks, memory and shader outputs, including permitted undefined behavior and floating-point tolerances only where specified. Do not derive oracle from the same lowering implementation.
Per-opcode contract ledger: semantic definition, guest source mapping, required features, native/emulated path, legal stages, test IDs and status; unknown is not pass. Verify all IR instructions are classified, types/SSA/dominance/CFG valid, no unresolved guest operations, no unsupported capabilities or out-of-range physical subgroup reads, legal synchronization, resources consistent, total scratch/guest LDS within limits, no lossy fallback in strict mode. Run spirv-val for the actual Vulkan target, Vulkan validation and execution tests on representative real wave32 and wave64 devices. Synthetic profiles prove selection/code generation only, not actual GPU behavior. Include negative cases and compare baseline vs candidate. Game tests (including Ghost of Tsushima) are downstream regression tests, not correctness proof.
After preimplementation design gates close, order of implementation: inventory semantic contracts and tests; split capabilities/policy and frontend dependencies; establish legalization/verification API; wave compute with reference tests; LDS/atomic/address/numeric; graphics proven cases and explicit unsupported path; audit integration commits and selectively reuse proven fixes; build and regression. No claim of arbitrary graphics wave64 support until demonstrated.

References:
- Baseline source: https://github.com/ruisie/shadPS4/tree/8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1/src/shader_recompiler
- Vulkan subgroup capabilities: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceSubgroupProperties.html
- Required subgroup size: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceSubgroupSizeControlProperties.html
- Vulkan shader rules: https://docs.vulkan.org/spec/latest/chapters/shaders.html
- Vulkan pipeline constraints: https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineShaderStageCreateInfo.html

## Appendix: complete opcode inventory
Generated from baseline opcodes.inc. Group counts are declaration inventory, not semantic verification. Individual correctness status remains unverified unless explicitly tested.

### Core IR (3)

`Phi`, `Void`, `ConditionRef`

### Special operations (5)

`Prologue`, `Epilogue`, `Discard`, `DiscardCond`, `DebugPrint`

### Constant memory operations (2)

`ReadConst`, `ReadConstBuffer`

### Barriers (4)

`Barrier`, `WorkgroupMemoryBarrier`, `DeviceMemoryBarrier`, `SubgroupBarrier`

### Geometry shader specific (2)

`EmitVertex`, `EmitPrimitive`

### Shared memory operations (6)

`LoadSharedU16`, `LoadSharedU32`, `LoadSharedU64`, `WriteSharedU16`, `WriteSharedU32`, `WriteSharedU64`

### Shared atomic operations (26)

`SharedAtomicIAdd32`, `SharedAtomicIAdd64`, `SharedAtomicISub32`, `SharedAtomicISub64`, `SharedAtomicSMin32`, `SharedAtomicSMin64`, `SharedAtomicUMin32`, `SharedAtomicUMin64`, `SharedAtomicSMax32`, `SharedAtomicSMax64`, `SharedAtomicUMax32`, `SharedAtomicUMax64`, `SharedAtomicFMax32`, `SharedAtomicFMin32`, `SharedAtomicInc32`, `SharedAtomicInc64`, `SharedAtomicDec32`, `SharedAtomicDec64`, `SharedAtomicAnd32`, `SharedAtomicAnd64`, `SharedAtomicOr32`, `SharedAtomicOr64`, `SharedAtomicXor32`, `SharedAtomicXor64`, `SharedAtomicCmpSwap32`, `SharedAtomicCmpSwap64`

### Context getters/setters (21)

`GetUserData`, `GetScalarRegister`, `SetScalarRegister`, `GetVectorRegister`, `SetVectorRegister`, `VMovRelS`, `VMovRelD`, `GetVirtualRegister`, `SetVirtualRegister`, `GetGotoVariable`, `SetGotoVariable`, `GetAttribute`, `GetAttributeU1`, `GetAttributeU32`, `SetAttribute`, `GetPatch`, `SetPatch`, `GetTessGenericAttribute`, `SetTcsGenericAttribute`, `ReadTcsGenericOuputAttribute`, `GetPcLo`

### Flags (12)

`GetScc`, `GetExec`, `GetVcc`, `GetVccLo`, `GetVccHi`, `GetM0`, `SetScc`, `SetExec`, `SetVcc`, `SetVccLo`, `SetVccHi`, `SetM0`

### Undefined (10)

`UndefU1`, `UndefU8`, `UndefU16`, `UndefU32`, `UndefU32x2`, `UndefU32x3`, `UndefU32x4`, `UndefF32`, `UndefF32x2`, `UndefU64`

### Buffer operations (24)

`LoadBufferU8`, `LoadBufferU16`, `LoadBufferU32`, `LoadBufferU32x2`, `LoadBufferU32x3`, `LoadBufferU32x4`, `LoadBufferU64`, `LoadBufferF32`, `LoadBufferF32x2`, `LoadBufferF32x3`, `LoadBufferF32x4`, `LoadBufferFormatF32`, `StoreBufferU8`, `StoreBufferU16`, `StoreBufferU32`, `StoreBufferU32x2`, `StoreBufferU32x3`, `StoreBufferU32x4`, `StoreBufferU64`, `StoreBufferF32`, `StoreBufferF32x2`, `StoreBufferF32x3`, `StoreBufferF32x4`, `StoreBufferFormatF32`

### Buffer atomic operations (21)

`BufferAtomicIAdd32`, `BufferAtomicIAdd64`, `BufferAtomicISub32`, `BufferAtomicSMin32`, `BufferAtomicSMin64`, `BufferAtomicUMin32`, `BufferAtomicUMin64`, `BufferAtomicFMin32`, `BufferAtomicSMax32`, `BufferAtomicSMax64`, `BufferAtomicUMax32`, `BufferAtomicUMax64`, `BufferAtomicFMax32`, `BufferAtomicInc32`, `BufferAtomicDec32`, `BufferAtomicAnd32`, `BufferAtomicOr32`, `BufferAtomicXor32`, `BufferAtomicSwap32`, `BufferAtomicCmpSwap32`, `BufferAtomicFCmpSwap32`

### Vector utility (26)

`CompositeConstructU32x2`, `CompositeConstructU32x3`, `CompositeConstructU32x4`, `CompositeConstructU32x2x2`, `CompositeExtractU32x2`, `CompositeExtractU32x3`, `CompositeExtractU32x4`, `CompositeInsertU32x2`, `CompositeInsertU32x3`, `CompositeInsertU32x4`, `CompositeShuffleU32x2`, `CompositeShuffleU32x3`, `CompositeShuffleU32x4`, `CompositeConstructF32x2`, `CompositeConstructF32x3`, `CompositeConstructF32x4`, `CompositeConstructF32x2x2`, `CompositeExtractF32x2`, `CompositeExtractF32x3`, `CompositeExtractF32x4`, `CompositeInsertF32x2`, `CompositeInsertF32x3`, `CompositeInsertF32x4`, `CompositeShuffleF32x2`, `CompositeShuffleF32x3`, `CompositeShuffleF32x4`

### Select operations (4)

`SelectU1`, `SelectU32`, `SelectF32`, `SelectU64`

### Bitwise conversions (36)

`BitCastU16F16`, `BitCastU32F32`, `BitCastF16U16`, `BitCastF32U32`, `PackUint2x32`, `UnpackUint2x32`, `PackDouble2x32`, `UnpackDouble2x32`, `PackUnorm2x16`, `UnpackUnorm2x16`, `PackSnorm2x16`, `UnpackSnorm2x16`, `PackUint2x16`, `UnpackUint2x16`, `PackSint2x16`, `UnpackSint2x16`, `PackHalf2x16`, `UnpackHalf2x16`, `PackUnorm4x8`, `UnpackUnorm4x8`, `PackSnorm4x8`, `UnpackSnorm4x8`, `PackUint4x8`, `UnpackUint4x8`, `PackSint4x8`, `UnpackSint4x8`, `PackUfloat10_11_11`, `UnpackUfloat10_11_11`, `PackUnorm2_10_10_10`, `UnpackUnorm2_10_10_10`, `PackSnorm2_10_10_10`, `UnpackSnorm2_10_10_10`, `PackUint2_10_10_10`, `UnpackUint2_10_10_10`, `PackSint2_10_10_10`, `UnpackSint2_10_10_10`

### Floating-point operations (78)

`FPAbs32`, `FPAbs64`, `FPAdd32`, `FPAdd64`, `FPSub32`, `FPFma32`, `FPFma64`, `FPMax32`, `FPMax64`, `FPMin32`, `FPMin64`, `FPMinTri32`, `FPMaxTri32`, `FPMedTri32`, `FPMul32`, `FPMul64`, `FPDiv32`, `FPDiv64`, `FPNeg32`, `FPNeg64`, `FPRecip32`, `FPRecip64`, `FPRecipSqrt32`, `FPRecipSqrt64`, `FPSqrt`, `FPSin`, `FPExp2`, `FPPow`, `FPLdexp`, `FPCos`, `FPLog2`, `FPSaturate32`, `FPSaturate64`, `FPClamp32`, `FPClamp64`, `FPRoundEven32`, `FPRoundEven64`, `FPFloor32`, `FPFloor64`, `FPCeil32`, `FPCeil64`, `FPTrunc32`, `FPTrunc64`, `FPFract32`, `FPFract64`, `FPFrexpSig32`, `FPFrexpSig64`, `FPFrexpExp32`, `FPFrexpExp64`, `FPOrdEqual32`, `FPOrdEqual64`, `FPUnordEqual32`, `FPUnordEqual64`, `FPOrdNotEqual32`, `FPOrdNotEqual64`, `FPUnordNotEqual32`, `FPUnordNotEqual64`, `FPOrdLessThan32`, `FPOrdLessThan64`, `FPUnordLessThan32`, `FPUnordLessThan64`, `FPOrdGreaterThan32`, `FPOrdGreaterThan64`, `FPUnordGreaterThan32`, `FPUnordGreaterThan64`, `FPOrdLessThanEqual32`, `FPOrdLessThanEqual64`, `FPUnordLessThanEqual32`, `FPUnordLessThanEqual64`, `FPOrdGreaterThanEqual32`, `FPOrdGreaterThanEqual64`, `FPUnordGreaterThanEqual32`, `FPUnordGreaterThanEqual64`, `FPIsNan32`, `FPIsNan64`, `FPIsInf32`, `FPIsInf64`, `FPCmpClass32`

### Integer operations (74)

`IAdd32`, `IAdd64`, `ISub32`, `ISub64`, `IMul32`, `IMul64`, `SMulHi`, `UMulHi`, `SDiv32`, `UDiv32`, `SMod32`, `UMod32`, `INeg32`, `INeg64`, `IAbs32`, `ShiftLeftLogical32`, `ShiftLeftLogical64`, `ShiftRightLogical32`, `ShiftRightLogical64`, `ShiftRightArithmetic32`, `ShiftRightArithmetic64`, `BitwiseAnd32`, `BitwiseAnd64`, `BitwiseOr32`, `BitwiseOr64`, `BitwiseXor32`, `BitwiseXor64`, `BitFieldInsert32`, `BitFieldInsert64`, `BitFieldSExtract`, `BitFieldUExtract`, `BitReverse32`, `BitCount32`, `BitCount64`, `BitwiseNot32`, `BitwiseNot64`, `MaskedBitCount32`, `FindSMsb32`, `FindUMsb32`, `FindUMsb64`, `FindILsb32`, `FindILsb64`, `SMin32`, `UMin32`, `SMax32`, `UMax32`, `SMinTri32`, `UMinTri32`, `SMaxTri32`, `UMaxTri32`, `SMedTri32`, `UMedTri32`, `SClamp32`, `UClamp32`, `SLessThan32`, `SLessThan64`, `ULessThan32`, `ULessThan64`, `IEqual32`, `IEqual64`, `SLessThanEqual32`, `SLessThanEqual64`, `ULessThanEqual32`, `ULessThanEqual64`, `SGreaterThan32`, `SGreaterThan64`, `UGreaterThan32`, `UGreaterThan64`, `INotEqual32`, `INotEqual64`, `SGreaterThanEqual32`, `SGreaterThanEqual64`, `UGreaterThanEqual32`, `UGreaterThanEqual64`

### Logical operations (4)

`LogicalOr`, `LogicalAnd`, `LogicalXor`, `LogicalNot`

### Conversion operations (19)

`ConvertS32F32`, `ConvertS32F64`, `ConvertU32F32`, `ConvertF16F32`, `ConvertF32F16`, `ConvertF32F64`, `ConvertF64F32`, `ConvertF32S32`, `ConvertF32U32`, `ConvertF64S32`, `ConvertF64U32`, `ConvertF32U16`, `ConvertU16U32`, `ConvertU32U16`, `ConvertU64U32`, `ConvertU8U32`, `ConvertU32U8`, `ConvertS32S8`, `ConvertS32S16`

### Image operations (13)

`ImageHandle`, `ImageSampleRaw`, `ImageSampleImplicitLod`, `ImageSampleExplicitLod`, `ImageSampleDrefImplicitLod`, `ImageSampleDrefExplicitLod`, `ImageGather`, `ImageGatherDref`, `ImageQueryDimensions`, `ImageQueryLod`, `ImageGradient`, `ImageRead`, `ImageWrite`

### Image atomic operations (14)

`ImageAtomicIAdd32`, `ImageAtomicSMin32`, `ImageAtomicUMin32`, `ImageAtomicSMax32`, `ImageAtomicUMax32`, `ImageAtomicFMax32`, `ImageAtomicFMin32`, `ImageAtomicInc32`, `ImageAtomicDec32`, `ImageAtomicAnd32`, `ImageAtomicOr32`, `ImageAtomicXor32`, `ImageAtomicExchange32`, `ImageAtomicCmpSwap32`

### Cube operations - optional, usable if profile.supports_native_cube_calc (4)

`CubeFaceIndex`, `CubeFaceCoordS`, `CubeFaceCoordT`, `CubeFaceMajorAxis`

### Warp operations (15)

`LaneId`, `WaveId`, `SubgroupId`, `QuadBroadcast`, `Shuffle`, `ShuffleXor`, `ReadFirstLane`, `ReadLane`, `WriteLane`, `Ballot`, `BallotFindLsb`, `InverseBallot`, `DataAppend`, `DataConsume`, `GroupAny`

### Time operations (1)

`Memtime`

## Follow-up audit and graphics decision (2026-12-04)
- [Opcode audit ledger](gpu_ir_opcode_audit.csv): 424 declarations, textual emitter matches for all 424, literal IR builder references for 411, selected pass references for 299, candidate frontend origins for 326. These are source-reference candidates from static scanning, not exhaustive reachability or semantic proofs. The guarded/trap triage includes intended eliminations and may include neighboring code or call-site matches. Every semantic and execution status remains unverified/not run pending individual validation. Do not interpret the counts as coverage of correct execution.
- [Graphics wave64 detailed design](gpu_graphics_wave64_design.md): accepted strategy ordering G0-G5 and explicit per-wave-op obligations. Native64, proved eliminations and local operations are the preferred native execution strategies, subject to the preimplementation design gate. Restricted vertex compute prepass requires a validated guest invocation mapping; general fragment virtual-wave execution is unresolved. Unsupported is not a successful rendering fallback. No production code or GPU tests changed by this documentation work.

## Detailed design revision
[Shader compiler detailed design](gpu_shader_detailed_design.md) specifies single-IR phases, unified compiler/runtime ExecutionPlan, virtual-wave compute scheduler, all hardware/software stages, whole-draw virtual renderer candidate, resource/atomic/synchronization contracts and explicit preimplementation gates. It supersedes earlier parallel implementation suggestions. Production implementation remains blocked; design-level feasibility experiments are allowed, but do not certify GCN/GPU semantics. No production code changes.

## Integrated remaining-workstream design (2026-12-04)
[Integrated detailed design](gpu_remaining_detailed_design.md) specifies candidate tessellation geometry for all four partition modes, reference traversal/FIFO14/patch-isolated wave packing, native/fallback plans for all 424 baseline IR declarations in the expanded ledger, virtual-wave state machine and synchronization, renderer scheduling/ABI, and layered verification. The reference traversal is the default candidate; section traversal is experimental. 6000 virtual mapping cases, 512 barrier sequences, 512 reuse traces, 2144 illustrative edge samples and six negative checks executed successfully. Candidate hardware profile assumptions are unverified; individual guest ISA verification, actual graphics shader proof, GPU and PS4 tests and remaining validation gates are not closed. No production code change. This record supersedes inconsistent earlier candidate choices and any suggestion that synthetic model counts establish PS4 equivalence.
