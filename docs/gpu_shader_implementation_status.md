# GPU shader implementation status

Updated 2026-12-20 on `refactor/gpu-shader-architecture`.

## Opcode inventory

- [GCN opcode audit](gpu_gcn_opcode_audit.csv) lists all 929 normalized opcode declarations, including encoding aliases. Of these, 927 have a format-table row and 726 have an explicit case in `CompileVirtualProgram`; six previously accepted scheduler/debug instructions are now explicit rejects rather than no-ops. Counts are by declaration, so aliases with the same encoding and value count separately.
- The native and virtual columns record source cases. Each case still needs review for operand restrictions, modifiers, stage admission, and lowering. A blank native column leaves range and table dispatch for manual review. A blank decoder category identifies a declaration with no format row at its primary encoding. The test column records enum references and does not include tests written as raw instruction words.
- The [IR opcode audit](gpu_ir_opcode_audit.csv) and [IR operation contracts](gpu_ir_operation_contracts.csv) cover all 459 declared IR opcodes, including the native-width `FPLdexp64` and `FPSqrt64` operations. This is declaration coverage. The pending guest-origin and execution checks remain open.
- Run `python3 scripts/audit_gpu_opcodes.py --check` to check the inventories against the current source. Run it without `--check` to regenerate the GCN CSV after a dispatch change.

## Implemented; validation pending

- FMask decompression promotion now requires equal coverage and fragment counts, disjoint source/destination color ranges, a source FMASK range disjoint from both color ranges, and no destination FMASK, CMASK, DCC, fast-clear, or compressed color-buffer state before using the ordinary resolve path. EQAA maps with repeated fragment indices can no longer silently resolve with different sample weights or discard compressed metadata. Full FMask materialization and raw writeback remain unimplemented. No build or runtime checks were run.
- Virtual `MODE.LOD_CLAMPED` is now backed by sticky per-wave state in CPU Workgroup and Vulkan Wave execution. Sampled texture LOD is recorded only when sampler min/max, shader minimum LOD, or available mip count changes the requested value; `IMAGE_GET_LOD` does not set the bit. Q8 LOD bias addition saturates before signed overflow in both executors. `S_GETREG` reads bit10 or bit10–11; exact bit-10 `S_SETREG` can set/clear the sticky state. The GPU wave ABI is version 186. No build, shader/SPIR-V validation, CPU/Vulkan differential, or game check was run.
- E5B9G9R9 color output now has a shared CPU/Vulkan merger representation and physical dword codec. The original packed word survives unchanged texels; modified RGB is re-quantized once at attachment commit. Renderer admission requires full RGB COPY with blending/logic disabled. Multisample packed-RGB transfer now requires a bidirectionally compatible R32_UINT view and storage-image support; no hardware/game check confirms E5 resources meet those gates. EQAA resolve averages decoded RGB in linear space and packs once. Clear values use the sampled-image decoder's exponent bias. Only source diff checks were run; no build, shader/SPIR-V validation, test, CPU/Vulkan differential, or game check was performed.
- A2B10G10R10 SNORM color attachments now use a dedicated packed format code in the CPU/GPU merger ABI. All four fields are independently sign-decoded, including the 2-bit alpha, and re-encoded with signed-normalized clamping; the redundant most-negative code decodes as -1. Renderer mapping uses the guest 2_10_10_10 SNORM surface format and existing raw-dword multisample transfer. No build, shader/SPIR-V validation, test, differential or game check was performed.
- Packed RGB565/RGB5551/RGBA5551/RGBA4444 UNORM targets now use the generic ordered blend path, which decodes fields, applies the configured equation, then quantizes once at sample commit. RGB565, 1:5:5:5, 5:5:5:1 and 4:4:4:4 UINT/SINT now keep packed fields as raw integer exports through CPU and Vulkan merger staging. Exports outside each field's signed or unsigned range reject, and blending is prohibited. Fragment-merger ABI version is 12. No build, SPIR-V validation, tests, CPU/Vulkan differential, or game check was run.
- Virtual image snapshots now decode and write back 5:6:5, 1:5:5:5, 5:5:5:1 and 4:4:4:4 two-byte texels with matching CPU/Vulkan field layouts. UNORM/SNORM, UINT/SINT storage operations use the same field widths, physical bit offsets, per-pixel halfword selection, and exact-format validation; sampled UINT/SINT descriptors reinterpret only the corresponding Vulkan packed UNORM view and retain the guest swizzle. Validated typed and raw 32-bit codecs now accept component dmask stores and preserve untouched fields; formats without a validated codec still require full-texel replacement. Other packed image formats remain gated. No build, shader/SPIR-V validation, tests, CPU/Vulkan differential, or game check was run.
- Packed `Format11_11_10` FLOAT storage images now use the existing raw 32-bit snapshot and guest-specific 10/11/11 field codec despite the Vulkan `B10G11R11` host view. The admission check requires the exact host format, guest remap, three-component identity view, and FLOAT number format; stores retain fields outside the component mask. No build, SPIR-V validation, CPU/Vulkan differential, or game check was run.
- Virtual depth sampling now admits 1D and 3D depth images alongside the existing 2D/array/cube paths. Comparison taps are evaluated before filtering, including border values outside the 1D/3D extent. CPU and Vulkan validators accept depth-tagged snapshots for these layouts. This is an inferred path; no build, shader/SPIR-V validation, test, differential, or game check was run.
- Native `V_PK_FMA_F16` routes to the virtual FP16 evaluator because FP32 fused rounding followed by a pack cannot establish the guest's single final FP16 rounding. The virtual CPU and Vulkan evaluators now handle FP16 FMA NaNs, infinity×zero, opposite-signed infinite addends, and signed infinities before finite fused arithmetic; signaling-NaN priority and exceptional outputs remain unverified against PS4. No build, SPIR-V validation, test, differential, or game check was run.
- Virtual FP32↔FP64 conversions now admit NaNs and map their sign and upper payload bits across the width while quieting signaling inputs. Infinity stays infinity; FP64-to-integer admission remains finite-only. Guest payload selection and exception behavior have not been checked against PS4. No build, SPIR-V validation, test, differential, or game check was run.
- Virtual FP32 and FP64 add/subtract/multiply now admit NaNs and infinities, quiet signaling NaNs, return a quiet NaN for opposite infinities or zero×infinity, and preserve signed infinity results. CPU and Vulkan reference execution use the same candidate rules; guest NaN priority and exception behavior have not been checked against PS4. No build, SPIR-V validation, test, differential, or game check was run.
- Virtual FP32/FP64 truncation and directed/nearest integer rounding now return infinities unchanged and quiet NaN inputs in both CPU and Vulkan Wave execution. No PS4 rounding or signaling-exception comparison was run.
- Virtual FP16 add/subtract/multiply now admit NaNs and infinities and return matching quiet-NaN, signed-infinity, and invalid zero×infinity results in CPU and Vulkan Wave execution. PS4 payload/exception behavior remains unverified.
- CPU Wave now advances the guest PC before halting on `S_SETHALT 1` and non-geometry `S_SENDMSGHALT`, matching the Vulkan Wave executor's next-PC state. No runtime or game check was run.
- Virtual FP16/FP32/FP64 LDEXP now preserves signed zero and infinity and quiets NaN inputs instead of rejecting them or normalizing their bit patterns as finite values. CPU and Vulkan paths match; guest NaN payload behavior remains unverified.
- Virtual FP32/FP64 FRACT now quiets NaN payloads and returns a quiet NaN for either infinity, consistently in CPU and Vulkan Wave execution. No PS4 exceptional-value comparison was run.
- Virtual `V_CLREXCP` now clears the represented `TRAPSTS.EXCP[8:0]` wave state, and `S_GETREG_B32` can read fields wholly inside those nine bits. FP and memory operations currently invalidate the exception snapshot because their individual exception sources are not tracked; vector operations with empty EXEC do not. A read after an eligible operation fails closed until clear re-establishes known zero. `S_MOV_FED_B32` and `V_MOV_FED_B32` remain rejected. This is a conservative public-ISA model, not PS4 validation. No build, test, SPIR-V validation, differential, or game check was run.
- Ordinary non-debug native and virtual execution now lowers valid `S_TRAP` IDs to NOP, matching the public ISA rule for `STATUS.TRAP_EN=0`. `S_GETREG_B32` also returns known zero for retail `STATUS.PRIV`, `TRAP_EN` and conditional-debug fields; dynamic SCC/EXEC/VCC/VALID fields retain their existing backing. Trap ID zero, reserved upper immediate bits and handler-enabled execution remain unsupported. No build, tests or runtime comparison were run.
- With the same retail profile, `MODE.DEBUG` and `STATUS.TTRACE_EN` read as zero; valid `S_TTRACEDATA` is now a NOP as required when thread trace is disabled. No build, tests or runtime comparison were run.
- `S_GETREG_B32` also reads the public `STATUS.IN_BARRIER`, `HALT` and `TRAP` bits as zero while a wave is executing, matching the normal non-handler execution state. No build or runtime check was run.
- Virtual CPU/Vulkan `S_GETREG_B32` now reports `STATUS.IN_TG` from the guest workgroup's Wave64 invocation count. Native translation routes that field to Virtual Wave rather than deriving it from the host subgroup. No build or runtime check was run.
- Virtual `S_GETREG_B32` now also reads `STATUS.WAVE_PRIO` from the wave priority set by `S_SETPRIO`; native routes this stateful field to Virtual Wave. No build or runtime check was run.
- Virtual GS `S_SENDMSG` keeps the encoded stream selector for streams 0–3. Renderer replay now uses the selected stream's `VGT_GS_VERT_ITEMSIZE` and `VGT_GS_OUT_PRIM_TYPE`, so one-hot `RAST_STREAM`/`RAST_STREAM_MASK` can rasterize a configured point, line, or triangle stream 0–3. The common virtual export ring retains every emitted stream; zero or multiple mask bits still reject.
- GS stream-out now returns every emitted stream's raw exports and cut flag in primitive/lane/stream/emit order; direct VS/TES outputs carry stream zero. Renderer admission packs the enabled target components in target/component order, pads records to the configured dword stride, and uploads them to mapped guest buffers through the Vulkan buffer cache. It checks capacity, addressability, overlap with shader writeback, and buffer aliases before recording the upload; filled-size counters change only after the draw transaction finishes. Export packing order and PM4 append units are inferred and need PS4 comparison. No build, shader/SPIR-V validation, test, differential, or game check was run.
- Virtual line coverage now uses one fixed-point open-diamond exit test for CPU replay and the Vulkan raster kernel. The versioned raster ABI carries the 16-bit pattern, 8-bit repeat count, and bit-order flag; CPU and GLSL apply them from the directed segment start to each covered sample. Invalid repeat counts reject before dispatch. Horizontal and vertical clipped lines use the same coverage test, and terminal coverage follows the last-pixel flag. This remains an inferred raster profile; no build, shader/SPIR-V validation, test, differential, or game check was run.
- B128 conditional-exchange CPU/Vulkan differential cases now cover LDS replacement definedness, empty EXEC, GDS lane 31/32 contention, alignment faults and undefined-source atomicity. The Vulkan LDS/GDS implementation itself was already present. The new cases were not run.
- Virtual Graphics no longer rejects every draw above 4096 indices, 16 instances, or 4096 shader-code words before replay admission. It now accepts up to 65536 direct input indices, 256 instances, and 65536 code words, then applies the shared replay limits (65536 vertices/primitives, 1,048,576 quads, 4,194,304 ordered events/samples, and 65536 guest instructions) plus existing wave, attachment, snapshot, and Vulkan storage-buffer budgets. Large draws can still reject when their derived replay state exceeds those limits. No build, tests, shader/SPIR-V validation, differential, or game check was run.
- Virtual Compute shader-code admission now uses the same 65536-word ceiling as Graphics instead of rejecting at 4096 words. Existing workgroup, wave-budget, descriptor, snapshot and Vulkan storage-buffer bounds still determine whether a dispatch is admitted. No build, tests, shader/SPIR-V validation, differential, or game check was run.
- Native vector-ALU admission now rejects all six `V_DIV_{SCALE,FMAS,FIXUP}_{F32,F64}` opcodes, `V_TRIG_PREOP_F64`, and `V_SQRT_F64` before typed-SSA lowering. The frontend marks both translation failure and virtual-execution requirement; `CompileModule` observes that state and returns before SPIR-V emission, and pipeline callers pass the rejection to `TryVirtualGraphics` or `TryVirtualCompute`. The virtual compiler has the division, trig-preop and FP64 sqrt cases and rejects operands it cannot encode. This establishes routing, not PS4 numerical equivalence; unsupported virtual variants still fail admission. No build or tests were run.
- Fragment-output finite checks now avoid rejecting unused source1 vectors and non-blended masked channels. The CPU and Vulkan merger still validate every written result and retain the full finite-input requirement for active blend vectors. No build, shader validation, test, differential, or game check was run.
- The CPU/Vulkan virtual merger now admits brush-independent ROP3 on encoded UNORM, SNORM, sRGB and integer component fields with blending disabled. sRGB source values are encoded before the bitwise operation; unsupported floating packed formats remain outside admission. No build, SPIR-V validation, tests, CPU/Vulkan differential or game check was run.
- The four `S_CBRANCH_CDBG*` conditional branches now compile to fallthrough in both native SSA and virtual execution for the ordinary non-debug queue profile, whose system/user debugger bits are both false. They no longer reject otherwise executable shaders. Both paths reject non-SOPP encodings; debugger-enabled execution remains unsupported until debug flags are carried in the execution ABI. No build, test, SPIR-V validation, or game run was performed for this change.
- Virtual `IMAGE_SAMPLE_CD_CL` now reads both the upper-left lane's explicit gradients and its shader LOD clamp in CPU and Vulkan Wave execution. Face-local cube CD uses the same explicit-gradient evaluator; cube coordinates remain lane-local. No build, test, SPIR-V validation, differential run, or game comparison was performed for this change.
- Virtual Workgroup `DS_ORDERED_COUNT` now stores an independent wave cursor for each of the 64 aligned OFFSET0 counter words in CPU state and Vulkan group-header ABI v183. Release-only keeps that slot; `wave_done` advances it; halted waves are skipped lazily. CPU and Vulkan schedulers now fail a no-progress barrier/ordered wait instead of consuming the full instruction budget; sleeping waves remain resumable. Compute forces multi-workgroup `DS_ORDERED_COUNT` into bounded creation-order slices even when shader code has backedges. It can share this order with GWS `Init`, `Signal`, `BulkSignal`, and `ReleaseAll`; GWS `Acquire` or `Barrier` still requires peer interleaving and rejects with ordered GDS. Graphics replay cohort ordering is unchanged. Only `git diff --check` was run; no build, shader/SPIR-V validation, test, differential run, or game comparison was performed.
- Ordered GDS differential coverage now includes three Graphics replay participants with distinct first active lanes and values, one-dword swap ordering, and returned old-value broadcast across the shared stage backing. CPU and Vulkan batch outputs are compared at one-instruction scheduler slices. The case is authored but has not been run.
- Graphics admits GWS and GDS in different shader stages, one stage combining GWS with ordinary GDS, and ordered GDS stages. A single stage can also combine GWS with ordered GDS when its GWS instructions cannot suspend; `Acquire` and `Barrier` remain rejected in that combination. The ordered and synchronized paths preserve the VMID byte-range descriptor when moving GDS into their dispatch-local backing. One ordered GDS stage may interleave ordinary GDS operations under the candidate creation-order scheduler; mixing an ordinary-only stage with ordered stages remains rejected. Multiple GDS stages alongside same-stage GWS, indirect synchronized cohorts, and concurrent cross-queue pending waits remain rejected. Completed sequential Graphics/ASC submissions with overlapping decoded GWS resource IDs share the candidate persistent ledger described below. The stage-order and sharing models are inferred; only `git diff --check` was run, with build and runtime verification deferred.
- DPP and SDWA now carry seven-bit modifier-function IDs in their reserved instruction extension bits, separate from FP mode, FETCH_INACTIVE, and output scale/clamp. CPU and Vulkan decode the same extension. This admits existing FP32 reciprocal, square-root, exponential/log, sine/cosine, integer rounding/conversion, and byte-to-float evaluators through DPP/SDWA; the literal-only signed I4-offset conversion is admitted through SDWA. Output modifiers remain disabled for conversions without a floating result; exceptional-value and PS4 numerical equivalence remain unverified. No build, shader/SPIR-V or runtime validation was performed.
- Virtual DPP integer comparisons now carry an explicit 16-bit source-selector extension. CPU and Vulkan execution remap source 0 across guest lanes, select low/high halfwords for each source, sign-extend only signed compares, and retain per-lane VCC results. `op_sel_hi` combinations remain rejected. No build, shader/SPIR-V or execution validation was performed.
- Virtual `V_CMP_*_I16/U16` now compiles word-selected SDWA operands into the existing masked compare path. Signed comparisons sign-extend the selected word; unsigned comparisons zero-extend it. Byte selections, conflicting `op_sel`, and explicit source sign-extension modifiers are rejected. No build, differential, or game validation was performed.
- Virtual DPP binary16 comparisons now reuse the same half-selector extension, then apply the existing guest MODE flush and FP32 predicate evaluator after conversion. FP64 class comparisons use the paired-word path; relational FP64 DPP is now routed through the FP64 comparator described below. No build, shader/SPIR-V or execution validation was performed.
- Virtual FP32 and FP64 `V_CMP_CLASS`/`V_CMPX_CLASS` now accept DPP source routing in CPU and Vulkan execution. The class mask remains lane-local; FP64 remaps both source VGPRs from the same guest lane, and `CMPX` writes the resulting predicate to EXEC. No build or runtime validation was performed.
- Virtual relational FP64 VOPC now accepts DPP: both source-0 VGPR words are selected from one guest lane, source 1 stays lane-local, wide abs/neg modifiers remain attached to their operands, and the FP64 relation result updates VCC or EXEC as requested. No build, shader/SPIR-V or execution validation was performed.
- Virtual DPP and SDWA now admit `V_CNDMASK_B32`: both executions read the lane-local VCC condition, DPP remaps only src0, and undefined VCC is rejected whenever an output lane actually executes the instruction. No build, shader/SPIR-V or execution validation was performed.
- Virtual DPP and SDWA admit six binary16 VOP2 arithmetic forms (`V_ADD_F16`, `V_SUB_F16`, `V_SUBREV_F16`, `V_MUL_F16`, `V_MIN_F16`, `V_MAX_F16`) plus `V_RCP_F16`, `V_SQRT_F16`, and `V_LDEXP_F16`. CPU and Vulkan apply FP16 MODE, half-width abs/neg, low-half results, preserved destination high halves, and the admitted half clamp. DPP remaps src0 and keeps src1 lane-local; SDWA requires word selectors and destination preservation. LDEXP keeps its signed 16-bit exponent lane-local/remapped according to the encoding. Both execution paths share value admission, including the modeled negative-infinity square-root result. `V_CVT_F32_F16` DPP applies abs/neg to the low half's sign bit. No build, shader/SPIR-V, CPU/Vulkan differential, or game validation was performed.
- Virtual SDWA and DPP now admit `V_ADD_I32`, `V_SUB_I32`, `V_SUBREV_I32`, `V_ADDC_U32`, `V_SUBB_U32`, and `V_SUBBREV_U32` with explicit VCC carry/borrow reads and writes. SDWA applies source/destination selectors before storing results; DPP requires bound control and full row/bank masks. CPU and Vulkan match; no build or runtime validation was performed.
- Virtual SDWA and DPP now retain and apply FP32 output scale/clamp modifiers. The shared evaluator additionally admits `V_TRUNC_F32`, `V_CEIL_F32`, `V_FLOOR_F32`, `V_RNDNE_F32`, `V_FRACT_F32`, `V_LDEXP_F32`, `V_MIN_F32`, `V_MAX_F32`, legacy multiply/min/max, and both FP32 FREXP forms. LDEXP keeps its exponent integer and lane-local under DPP; min/max reject nonfinite operands under the finite FP32 candidate. DPP validation now uses per-operation operand rules, so integer-to-float conversion does not classify integer bit patterns as FP inputs. Modifier combinations without defined evaluator behavior reject during compilation/execution. No build, shader/SPIR-V validation, or runtime check was performed.

## Implemented and tested on this branch

| Change | Commit | Evidence |
| --- | --- | --- |
| Implement virtual GCN logical status reads | `983c3396` | `S_GETREG_B32` now reads SCC, EXECZ, VCCZ and VALID through the same explicit hardware-register field decoder in CPU and Vulkan Wave64 execution. Undefined SCC/VCC state is rejected instead of synthesized. CPU Wave, ABI, Workgroup and both reference SPIR-V variants pass. |
| Implement virtual GCN floating-point MODE writes | `a63edbe2` | ABI 181 carries a per-wave MODE override. `S_SETREG_B32`, `S_SETREG_IMM32_B32`, and matching `S_GETREG_B32` fields now update/read FP32, FP16, and FP64 precision controls in the CPU and Vulkan Wave64 interpreters, including SDWA/DPP paths. CPU lane, ABI, Workgroup, glslang and SPIR-V validation passed. |
| Replay packed 16-bit UNORM and RGB11/11/10 render targets | `4f9d51fe` | The CPU and Vulkan fragment merger now share explicit Ufloat11/11/10, RGB565, RGB5551, RGBA5551 and RGBA4444 codecs, attachment layouts, write-mask admission and ABI version 6 validation. Host shader compilation and SPIR-V validation passed; physical GPU and game replay remain pending. |
| Lower packed LDS source-two addresses through native typed SSA | `532d62ff` | Compute `DS_*` source-two forms now decode the packed destination/displacement VGPR form and prove both byte ranges before emitting shared atomics. Virtual Wave64 already carries the same packed encoding; native shader compilation is environment-blocked here. |
| Preserve resident-image TFE status registers | `533ddfb7` | Virtual compiler, CPU workgroup execution and both reference shaders now admit non-sampled resident `IMAGE_*` loads with TFE's appended status VGPR reserved and untouched on successful in-range reads. Sampled, packed and query combinations remain rejected. |
| Combine nonblocking GWS with ordered GDS | current work | Compute and synchronized Graphics preserve participant creation order when the shader combines ordered GDS with only immediate GWS updates (`Init`, `Signal`, `BulkSignal`, `ReleaseAll`). Static instruction inspection keeps any `Acquire`/`Barrier` combination on the interleaved path, where ordered GDS remains rejected to avoid stranding a waiter. No build, test, SPIR-V, differential or game checks were run. |
| Extend virtual DPP/SDWA modifier IDs and FP32 candidate coverage | current work | The seven-bit function ID uses extension bits distinct from FP mode and output modifiers; CPU and Vulkan decode the same layout. DPP/SDWA now route existing virtual RCP/RSQ/SQRT/EXP/LOG/SIN/COS, FP-to-integer rounding/conversions, and byte-to-float conversions; SDWA also accepts the literal-only signed I4-offset conversion. VOP3-only forms stay excluded. Guest exceptional values and numerical equivalence remain unverified. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Replay integer16 DPP compare source selection | current work | DPP compare metadata preserves both source half selectors; CPU and Vulkan select the remapped left lane and current right lane, then apply signed or unsigned 16-bit comparison. Unmodeled high-half selector combinations reject. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Route 16-bit integer VOPC through SDWA | current work | Word0/Word1 operands use the existing SDWA masked compare executor; signed operations extend each selected word and unsigned operations zero-extend. Unsupported byte selectors and mixed selector modes reject at compile time. No build, differential or game checks were run. |
| Replay binary16 DPP comparisons | current work | The shared half-selector extension drives binary16 lane-local source extraction in the CPU and Vulkan FP compare paths, followed by the existing mode-controlled flush and compare predicate. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Replay DPP float class comparisons | current work | DPP remaps the FP32 or paired FP64 source lane before classifying its bit pattern against the lane-local class mask. Both `CMPX` forms update EXEC; FP64 remaps both source VGPR words from the same lane. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Replay relational FP64 DPP comparisons | current work | DPP moves both words of source 0 together; source 1 remains in the current lane. Existing FP64 relation logic handles signed ordering, unordered NaN results and guest MODE. CPU and Vulkan write lane predicates to VCC and apply `CMPX` to EXEC. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Replay `V_CNDMASK_B32` through DPP and SDWA | current work | The modifier evaluator uses the current lane's VCC bit to select src1 or src0; DPP remaps src0 and keeps src1 lane-local. Both CPU and Vulkan reject undefined VCC for executing lanes. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Route binary16 ALU operations through DPP and SDWA | current work | DPP and word-selected SDWA now share the binary16 arithmetic, reciprocal, square-root and LDEXP evaluators in CPU and Vulkan. Both preserve the other destination half, retain FP16 MODE and half abs/neg, and apply half clamp after evaluation. DPP remaps src0; SDWA accepts only word selectors and preserve mode. No build, shader/SPIR-V, differential or game checks were run. |
| Replay carry/borrow vector arithmetic through SDWA and DPP | current work | Six 32-bit add/sub forms now compute VCC carry/borrow results; carry-in forms read the lane-local VCC bit and reject if the relevant VCC word is undefined. DPP stays restricted to bound control with all row/bank bits enabled; SDWA retains subword input/output selection. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Apply output modifiers and replay FP32 unary, exponent, decomposition and min/max ops through SDWA and DPP | current work | Scale/clamp modifiers survive compilation and are applied after arithmetic before SDWA destination selection; DPP stores them in the extension bits. TRUNC/CEIL/FLOOR/RNDNE/FRACT, FREXP, and legacy multiply/min/max use the virtual FP32 evaluator. LDEXP uses a lane-local signed integer exponent and rejects floating modifiers on that exponent. MIN/MAX reject nonfinite inputs until their exceptional-value profile is verified. Operation-specific input admission matches between CPU and Vulkan. No build, shader/SPIR-V, CPU/Vulkan differential or game checks were run. |
| Admit coherent 32-bit RGBA storage-image views | pending | `data=14` four-component 32-bit fields with number formats 0 and 1 now use the shared CPU/GLSL storage-image codec, enabling the existing coherent transfer and alias checks to retain their physical 16 bytes. Integer/raw32 formats keep their existing path. Added cross-format physical-byte round-trip cases. Tests/build/SPIR-V/game checks were not run. |
| Admit sparse codec-backed image stores in graphics replay | current work | CPU and Vulkan now admit arbitrary nonzero in-range dmask subsets for supported typed codecs and raw32 fields. Compact VGPR inputs expand to guest-selected channels; only selected encoded fields change. Graphics trace records carry the mask for identity-selected, non-aliased stores, allowing disjoint channel writes to one texel; aliases and unsupported representations keep whole-texel exclusive tracking. Native SPIR-V image writes with masks other than 0xf still route to virtual replay. No build, test, SPIR-V or game checks were run for this extension. |
| Replay SDWA narrow integer-to-binary32 conversion | `970e1d23` | `V_CVT_F32_I32` and `V_CVT_F32_U32` now use byte/word SDWA source selections, sign extension rules and the selected FP32 rounding mode in native SSA, the CPU virtual wave and both Vulkan reference-wave variants. Serial and cooperative shaders pass glslang/SPIR-V validation; the wave executor regression passes. |
| Replay SDWA binary16 conversions and partial destinations | `88b0e81d` | `V_CVT_F16_F32` and `V_CVT_F32_F16` now honor SDWA word/dword selections and destination preserve/sext policy in native SSA, the CPU virtual wave and both Vulkan reference-wave variants. Integer/float operand validation is shared with the conversion evaluator; serial and cooperative shaders plus the wave executor regression pass. |
| Fix virtual-wave FP64 trig GLSL admission and reserved identifiers | `3fff7b9a` | The serial and `COOPERATIVE_WAVE` reference shaders compile with glslang for Vulkan 1.3 and both generated SPIR-V modules pass `spirv-val`. All CMake host-shader variants, including 8/16/32/64/96/128-bit micro- and macro-tiled shaders, also compile and validate. |
| Lower stack use in the debug virtual-wave test | [433ccb0](https://github.com/ruisie/shadPS4/commit/433ccb03e17a3fa49b1ef705a48bdc47876811a3) | Clang 19 debug repro fails before the change with a 1 MiB stack and passes afterward with 89,568 checks. GCC debug also passes. |
| Apply the CI formatter output to nine shader and renderer files | [5ada836](https://github.com/ruisie/shadPS4/commit/5ada8361ad218137093391bff315852f3fa3cdd1) | Verified whitespace-only changes. The subsequent [format job](https://github.com/ruisie/shadPS4/actions/runs/47470468285/job/145517648324) passed. |
| Use a size accepted by sccache in the macOS build job | [44ad102](https://github.com/ruisie/shadPS4/commit/44ad1025f2913759cb79983d66255579022cc17a) | The [macOS job](https://github.com/ruisie/shadPS4/actions/runs/47470468285/job/145517695286) passed the previously failing cache step. |
| Add virtual `S_BREV_B32` plus native and virtual `S_BCNT0_I32_B32`, `S_BCNT0_I32_B64`, `S_FF0_I32_B32`, and `S_FF0_I32_B64` | [04c24f6](https://github.com/ruisie/shadPS4/commit/04c24f62cc92af2e1a80372f85ceda09dd135925) | Native translation unit passed GCC and Clang syntax checks. All 17 standalone GCN decoder/virtual compiler tests passed. Four Vulkan 1.1 SPIR-V modules passed validation. Serial and cooperative execution each passed 645 CPU/Vulkan full-state comparisons on lavapipe. ABI version 33. |
| Add native and virtual `S_BREV_B64` | [a014bc4](https://github.com/ruisie/shadPS4/commit/a014bc49bd2a4f517ae2053213be78f3821416ab) | Raw GCN decode, aliased pairs, VCC and EXEC tests passed. Both software Vulkan execution modes passed 648 comparisons. |
| Fix native 64-bit scalar bit-compare and repair the native Vulkan GCN test runner | [349b2b0](https://github.com/ruisie/shadPS4/commit/349b2b03d2b4a8b6c86fbf3bd16ff3b9e949a21b), [155861b](https://github.com/ruisie/shadPS4/commit/155861bcb0c14560bd9a1e1d0ce697ca316dd234) | Native bit-compare retains a 64-bit predicate until SCC is set. The test runner binds user data through the flat buffer and enables the declared storage features. The previously failing native Vulkan tests pass on lavapipe. |
| Add native and virtual `S_BFE_{U,I}64`; bound 32-bit scalar and vector extraction | [a170070](https://github.com/ruisie/shadPS4/commit/a170070c975faf0075cb2e220dc1fa68664e0fbf), [6541bb8](https://github.com/ruisie/shadPS4/commit/6541bb83ad178225fd10e5550bf291002ee5e992) | 13,357,456 independent bitfield/SAD checks, including ASan/UBSan. Native Vulkan and both virtual Vulkan modes verify zero width, sign extension and fields spanning a dword. Native vector tests additionally cover masked immediate operands. |
| Admit read-only component swizzles in graphics texture snapshots | [e2b5b3c](https://github.com/ruisie/shadPS4/commit/e2b5b3c1c047848cbda33791bdb4c3d1c638e60f) | The renderer applies the mapping after format decode and sRGB conversion. Tests preserve alpha payloads and signed zero, insert 0 and 1, and reject unsupported selectors without mutation. Software Vulkan reference CI and the local Linux build cover the modified source. |
| Add `V_TRUNC_F32`, `V_CEIL_F32`, `V_FLOOR_F32`, and `V_RNDNE_F32` to virtual waves | [a9f20e7](https://github.com/ruisie/shadPS4/commit/a9f20e7f66d9816e8f07099a40d4c7a06985a291) | 2,380,161 independent finite-FP32 checks with GCC, Clang and ASan/UBSan. Both Vulkan execution modes passed 668 comparisons, including ties, signed zero, per-lane EXEC and denormal handling. ABI version 36. |
| Apply signed sampler LOD bias before clamping the admitted explicit and implicit LOD paths | [55f8466](https://github.com/ruisie/shadPS4/commit/55f8466e429ce002b78cacac2e6cf3ab4207410f) | Serial and cooperative lavapipe runs each passed 677 CPU/Vulkan full-state comparisons. The integrated tessellation-to-fragment replay verifies positive and negative half-level bias. ABI version 37. |
| Preserve virtual compute fallback after native pipeline rejection | `66330541` | A failed native compute module now retries the admitted Virtual Wave64 path, including ordinary buffer/image programs on subgroup-32 hosts. The normal native path remains unchanged. |
| Invalidate FMASK only after native target writes | `6a3ebdef` | FMASK ranges remain readable after fills and GPU copies while a target is merely bound; `ResetBindings` invalidates the range after the native draw is recorded. Renderer and texture-cache syntax checks passed. |
| Replay multisample point and line primitives | `bb1b7a3d` | Existing point/line rasterization now evaluates every configured sample position and sample mask; the renderer no longer rejects these primitives solely because MSAA is enabled. Syntax and Wave/Workgroup/ABI checks passed. |
| Admit bounded normalized cube offsets and edge gathers | pending | Renderer snapshot admission and CPU/GLSL execution now admit cube color gather with quad-shared implicit, explicit, or per-lane explicit-gradient LOD, nearest mip selection, and signed face-local offsets. Coarse-gradient variants, trilinear mip selection, ambiguous gather corners, and offsets outside the selected face reject. Cube depth comparisons evaluate each depth tap after face-edge mapping and before gather or PCF filtering; seamless edge taps and the deterministic three-face corner average are included. Comparison gather follows the color gather LOD paths. Cube depth snapshots now pass the CPU/GLSL layout decoders. Added source cases for face/mip selection, implicit quad LOD, per-tap gather order, point comparison, PCF interpolation, and seamless comparison. These rules are inferred; no build, test, SPIR-V validation, or PS4/GPU comparison was run. |
| Replay bounded wide lines and candidate stipple patterns | `f5345b6f` | Virtual line coverage consumes the guest eighth-pixel width, capped at 64 pixels. The GFX7 `PA_SC_LINE_STIPPLE` pattern, repeat count and bit-order fields now mask each covered sample by major-axis pixel step in CPU and Vulkan GLSL. The local phase-zero model admits `AUTO_RESET_CNTL=EACH_PRIMITIVE`; `NEVER`, `EACH_PACKET`, reserved reset modes, fractional accumulation, PA_SU reset controls, diamond adjustment and full-length expansion still reject. This is not PS4-verified; no build, tests, SPIR-V validation, or game run was performed. |
| Admit restricted EarlyZLateZ and EarlyZReZ draws | pending | Renderer admission accepts the two early-Z modes only when depth/stencil/bounds testing is active, shader depth/stencil exports and kill are disabled, hierarchical/no-op execution overrides are disabled, and the fragment shader has no writable resources or GWS use. The ordered merger remains late; consecutive waves can be omitted while exact input-depth proofs reject every covered sample, and synthetic depth/stencil events are still committed in order. The first wave needing shader execution closes this optimization for the rest of the draw because its depth result is not known during collection. Full per-sample early admission and early writes remain unimplemented. No build or tests were run. |
| Skip provably depth-failed pure fragment waves | current work | The collector checks each wave against the input depth snapshot and emits ordered synthetic late-test events for waves whose every covered sample fails. It can continue after shader waves only when fixed-function depth writes are disabled; depth exports, kill, sample-mask/stencil-reference exports, writable resources, synchronization, alpha coverage, and color-on-depth-fail remain excluded. Color and stencil results retain their original merger order. No build or tests were run. |
| Replay Float32 polygon slope bias | pending | Virtual triangle replay computes face-selected `max(abs(dz/dx), abs(dz/dy))`, applies the native scale divided by 16 and symmetric clamp before late depth admission. Renderer admission excludes UNORM depth, constant/parallel offset, non-fill rasterization, depth export and PositionZ reads. Added math/clamp and depth-pass regressions; no build or tests were run. |
| Replay clipped diagonal lines in the direct VS candidate | `74295af7`, `4a7fb5b6` | Lines clip before projection, including input endpoints with nonpositive W. Diagonal single-sample coverage uses fixed-point diamond intersection with rational interval comparisons and the terminal last-pixel bit; axis-aligned lines keep the existing half-open rule. Cull distance is tested on original endpoints. PS4 tie behavior and runtime behavior are unverified; no build or tests were run. |
| Preserve GPU images when guest memory unmaps | `7968dd3c` | Downloadable GPU-valid images are synchronized back to guest memory before their cache entries are released; unsupported MSAA/stencil formats remain on the existing invalidation path. Texture-cache syntax check passed. |
| Apply vertex window offsets to native and virtual draws | `23ed9b08` | `VTX_WINDOW_OFFSET_ENABLE` now contributes the signed post-viewport offset to both native viewport state and virtual replay. Renderer syntax check passed. |
| Replay per-primitive vertex viewport selection | `d7191aae` | Virtual non-tessellated, non-geometry draws capture `EXP_POS1.w` as `ViewportIndex`, build all 16 transformed viewports including window offsets, and select a common index for each primitive. Mixed-index primitives are rejected instead of silently using viewport zero; native rendering remains available when virtual replay is not admissible. Renderer and virtual-graphics syntax checks passed. |
| Replay vertex point size for point primitives | `c695b17d`, `13083dae` | Virtual point draws capture `EXP_POS1.x`, validate finite sizes up to 64 pixels, and rasterize the corresponding centered rectangle. The later commit extends final-stage reads through TES/GS; lines and triangles remain rejected. |
| Expand point replay size, position and sprite handling | `8619f2a1`, `4871f0ab` | The renderer now decodes `PA_SU_POINT_SIZE` min/max fields as candidate eighth-pixel values, clamps the exported size before building coverage, accepts subpixel point centers, and removes the fixed 1x1 register restriction. Points outside clip planes are discarded; existing sprite input redirection uses the same clamped rectangle. Field units, rounding, and PS4 behavior remain unverified; no build or tests were run. |
| Add D24S8 depth to virtual fragment replay | `3ffc17a7` | CPU merger, sample extraction, depth writeback and Vulkan admission carry 24-bit UNORM values in a U32 staging slot and use round-to-nearest-even quantization. Multisample depth is sampled as float, so exact recovery of all 24 stored bits and preservation are not established; build, differential and runtime checks were not run. |
| Use the native alpha-to-mask formula in virtual replay | `26f1132e` | The ordered CPU path now derives sample bits from the MRT0 alpha, `8*N` level, 3-bit parity offset, and the native EQAA/contiguous-bit mapping, then ANDs the result with exported masks before depth/stencil/color merge. This is a source-derived candidate; build and game validation were not run. |
| Use point sprites with pixel-rate and sample-rate MSAA | `e9475e97`, `8f95fe2a` | Pixel-rate uses the pixel center; sample-rate uses the first configured sample in each selected group. Coverage still uses each configured sample position. The sample-rate coordinate rule is inferred and unverified on PS4; no build or game validation was run. |
| Guard color resolve against an unbound MRT1 | `c0b83d8b` | Resolve mode now validates both source MRT0 and destination MRT1 before creating cache images, preserving command processing without dereferencing an invalid destination. Renderer syntax check passed. |
| Admit synthetic geometry-input rings to private replay batches | `f6883922` + fixture follow-up | Geometry batches classify their generated read-only `GeometryInput` binding as a valid private-stage resource alongside the output stream. The replay fixture now uses aligned GeometryRead/GeometryEmit SGPR contracts and explicitly supplies the input ring, output ring, and vertex limit; the focused graphics test passes. |
| Replay geometry special outputs and GS cut | `a58118a1` | Geometry stream headers carry MISC/CCDIST targets and component masks separately from ordinary parameters. CPU replay preserves special values and uses MISC.y for strip cut; undefined components are not fabricated. |
| Map special exports through the GS copy shader | `7d3881b2`, `283c65b2` | The bounded copy-shader parser admits EXP targets 13–15, while renderer mapping validates the configured special target and component masks before replay. |
| Replay special geometry inputs into GS | `c98f88b9` | ESGS replay keeps POSITION, MISC and CCDIST vectors ahead of ordinary parameters, forwards viewport/render-target state and clip distances from VS/TES, and rejects a ring whose declared vector count cannot contain the selected special layout. The focused virtual graphics executable passes. |
| Keep fixed GCN export IDs separate from packed graphics and GS stream slots | `d040da33` | MISC/ClipCull0/ClipCull1 keep guest targets 13/14/15; native OutputMap retains those fixed positions while private GS streams pack enabled special vectors. CPU and Vulkan Wave64 geometry rings share 4-word input and 5-word output headers; empty enabled input vectors retain their position, and GeometryRead rejects components absent from the declared mask. Added CPU/Vulkan cases for ClipCull0 target 14 with an empty preceding MISC slot. Static diff review only; tests, SPIR-V validation, and game/device checks were not run. |
| Replay geometry point and line output | `cbd9f6e0` | GS stream 0 now preserves PointList and LineStrip as 1/2-corner replay primitives and connects them to the existing point/line coverage path; triangle strips remain 3-corner output. The focused virtual graphics executable passes. |
| Preserve source W through clipped point/line replay | `b38ae12b` | Non-perspective interpolation keeps the source endpoint W values after homogeneous line clipping instead of replacing them with generated intersection W. The focused clipping/interpolation regression covers nonuniform W. |
| Close restarted line loops in the virtual assembler | `37f8ad21` | LineLoop now emits the closing segment at each primitive-restart boundary and resets the loop head before assembling the next segment. Indexed restart and per-instance ordering are covered by the focused graphics regression. |
| Reject restart metadata on non-indexed draws | `ec91d8d8` | A restart value is accepted only with an index stream; non-indexed input now fails closed instead of treating a vertex number as a restart marker. |
| Separate virtual layer output from the decoder's render-target register name | `4699d46b`, `074d3247`, `85ce95b1` | VS/TES/GS-copy replay records MISC.z as a dedicated layer field and checks the compatibility alias for disagreement. Primitive replay now takes Layer/RenderTargetIndex and ViewportIndex from the original provoking corner before clipping or polygon-mode expansion, then preserves those values on generated lines and points. A missing or out-of-range selected value and a contradictory Layer/RenderTargetIndex alias reject; differing non-provoking values do not override the primitive selection. |
| Admit GS-cut-only MISC output at the virtual graphics entry | pending | Renderer admission now counts `GS_CUT_FLAG` as a valid MISC consumer for geometry stages; a geometry draw that exports only MISC.y is no longer rejected before the existing virtual cut/replay path. |
| Clip RectList primitives against frustum and shader planes | `2991d4a6` | RectList now reconstructs the fourth corner, clips its screen-space polygon against view, user and shader planes, preserves screen/perspective interpolation weights, and removes samples on the `1/W=0` boundary. Finite nonzero W is required; W=0 and non-rectangular input remain rejected. No build, regression, GPU or game verification was run. |
| Route edge, kill and GS-cut position exports through virtual admission | `69387332` | Native translation now requests virtual execution for these MISC exports instead of reaching an unhandled position-output case. Virtual replay admits GS-cut geometry, ignores edge flags for direct-VS fill, and has bounded direct-VS/GS polygon-line plus direct-VS vertex-kill candidates. Non-triangle GS edge-flag modes remain unsupported. No build or runtime verification was run. |
| Replay face-selected polygon modes | `a431e7f8`, `33ba1eba`, `f0f04920`, `d6f6ffb0`, `20fc86ce`, `e99bf3d6`, `85ce95b1`, `cb4269fb`, `5d6c0a5c`, `3f194ffd`, `8c67b389`, `281e35e1`, `6d5c1b14` | Direct-VS triangles, TES triangle output and non-tess GS TriangleStrip output independently select Fill, Line or Point for front/back faces. Existing line/point primitives pass through with their topology unchanged. Face culling uses the original clipped triangle before expansion. Line emits the clipped perimeter and Point emits its perimeter vertices; generated outputs interpolate position, enabled distances, point size and common written parameters from the clip basis. Flat fragment attributes use the original provoking output even if expansion omits that vertex. The original provoking corner selects viewport and layer before classification; the resolved values persist through clipping and expansion. Missing or out-of-range selected values reject. With edge flags, clipped segments inherit the original outgoing-edge flag, while synthetic clip-plane boundaries are omitted. TES MISC.y is validated as canonical float 0/1 and feeds TES polygon-line replay and a following GS when its input ABI requests it. Synchronized draws remain rejected. Original front/back classification reaches the `FrontFace` input and stencil/merger events for generated line/point fragments. Regression sources cover clipped boundaries, edge flags and mixed indices; this TES edge-flag change was not built or run. |
| Replay VS/TES vertex-kill flags | `67167a8e`, `a094dc4b` | Direct-VS point, line-list/strip and triangle-list/strip/fan, plus direct TES triangle output, consume canonical MISC.z float 0/1 and remove assembled primitives that reference a flagged vertex. TES point/line output and synchronized draws remain rejected. Flag polarity and primitive granularity are inferred. No build or runtime verification was run. |
| Replay GS-output vertex-kill flags | `dc444e31`, `f11b1014` | GS point, LineStrip and TriangleStrip outputs consume canonical MISC.z float 0/1 after strip assembly, including a GS following tessellation, and combine with polygon-line edge expansion. Layer-index sharing and synchronized draws are rejected. Kill polarity and primitive granularity remain inferred. No build/runtime verification was run. |
| Reject malformed point/line and distance-export masks | pending | Point/line replay now validates the clip-depth and cull enums and rejects distance masks outside the eight guest components or overlapping clip/cull components. Triangle and rectangle replay apply the same fail-closed validation instead of silently dropping a cull bit. The focused graphics regression covers invalid enums, overlap, and an out-of-range mask. |
| Execute virtual LDS/GDS `DS_CONDXCHG32_RTN_B128` | `1b2a0f82` + GDS follow-up + `9c782eb3` | The virtual compiler admits the four-dword conditional exchange with explicit wide-128 extensions for LDS and GDS. The CPU workgroup executor validates 16-byte alignment, definedness and ownership, snapshots replacement operands, serializes lane-local publication, tracks GDS phase/ownership planes and returns all four old words. The serial and cooperative Vulkan reference paths now validate and publish the same four-word ABI. Compiler, shader compile, and SPIR-V validation pass. |
| Carry ordered GDS through Graphics stages | `a24bb424`, `49368317`, `d1a2ee0e` + current work | The virtual op issues one add/swap using the first active lane's value, returns the same prior counter value to every active lane, and advances the workgroup cursor on `wave_done`; `wave_release` alone leaves the current wave's slot active. Ordered-GDS stages match the candidate CS/PS/VS/GS stage field, run planner participants in order, and receive the preceding stage's private GDS payload. Ordered and synchronized stage backings preserve the VMID base/limit descriptor. One ordered GDS stage may combine ordinary GDS operations under the candidate creation-order scheduler; an ordinary-only stage mixed with ordered stages remains unsupported. Ordinary GDS stages may span stages through the exact draw-coherence domain, with commuting atomics certified by `DrawGdsReduction` and other writes tracked by shared ownership/access planes. Graphics permits GWS in separate shader stages and one stage combined with ordinary GDS, where the payload uses the synchronized batch's dispatch-local ownership/access planes; that combined case rejects any other GDS-using stage in the draw. A single stage may combine GWS with ordered GDS only when all of its GWS operations are non-suspending; `Acquire`/`Barrier` mixtures remain rejected. LS/HS bind the GWS ledger only to the participant set that uses it. Per-counter ordered-GDS ordering across Graphics replay cohorts, indirect cohorts, and cross-queue scheduler sharing remain unsupported. Exact M0 wave-ID/address meaning and PS4 wave ordering remain unverified. No build or runtime checks were run. |
| Admit Virtual MUBUF/MTBUF TFE loads | `3ffd879d`, `0a7f02b3` | In-range raw, subword, vector and formatted loads now reserve the following VGPR for the guest status result and leave it untouched; stores, atomics, address64/LDS forms and out-of-range accesses remain rejected or faulted. The CPU regression covers result/status preservation and TFE stores remain invalid. Syntax and opcode checks pass; shader/SPIR-V validation is unavailable in this environment. |
| Admit storage-image SLC ordering in Virtual Wave | `9225eaa0` | Non-sampled storage-image load/store/atomic forms carry an independent system-coherent flag and execute the corresponding Vulkan buffer memory barriers; sampled, packed and query SLC forms remain rejected. Header syntax and opcode checks pass; shader/SPIR-V validation is unavailable in this environment. |
| Lower native scalar save/EXEC boolean forms | `6be764b2` | Native translation now covers `S_OR/XOR/ANDN2/ORN2/NAND/NOR/XNOR_SAVEEXEC_B64` through the shared EXEC-save lowering, including source/result negation and XOR selection. Scalar translation syntax check passed; virtual compiler already covered the same forms. |
| Lower native half/vector gaps | `a57ef206`, `0f8480a6`, `d0c492c1` | Native translation now covers `V_CVT_U32_F64`, `V_RCP_F16`, `V_SQRT_F16`, `V_MAD_F16`, and `V_LDEXP_F16` using existing typed-SSA conversions, FP operations and packed-half writeback. Translation syntax checks and opcode-ledger audit pass. |
| Lower native geometry/message and vector gaps | `cca0731a`, `fd49df3f`, `5e389db8`, `0c195611`, `84ac229c`, `e778a222` + current work | `S_SENDMSGHALT`, packed-byte accumulation, the six DIV sequence opcodes, FP64 TRIG_PREOP and FP64 sqrt remain gated from native lowering. Virtual Wave now executes V_CLREXCP and reads defined TRAPSTS.EXCP fields, with reads rejected after exception-capable operations whose status is not tracked. Unsupported virtual operands reject. Native packed-byte accumulation remains gated without rounding proof. Multiply-literal remains lowered through typed SSA. No build or tests were run for the current frontend gate. |
| Route coarse-derivative image samples through virtual execution | current work | All eight `IMAGE_SAMPLE_CD` compare/clamp/offset encodings now request virtual execution. CPU and Vulkan Wave reference paths select the upper-left logical lane's explicit gradient tuple once per quad; each lane retains its own coordinate, compare reference and shader LOD clamp. The upper-left selection is a documented candidate, not a PS4 capture. Added native-admission and divergent-gradient/clamp regression cases; no build or tests were run. |
| Compute implicit cube LOD across face changes | current work | CPU Workgroup and Vulkan Wave now reconstruct each quad lane's direction, project it onto the upper-left lane's source face, and compute one deterministic Q8 derivative LOD. A lane from another cube-array element, behind the selected face, with invalid face coordinates, missing quad input, or unsupported size rejects before result writeback. This is an inferred profile; the shader source was not compiled, and PS4/game comparison was not run. |
| Supply virtual `S_MEMTIME` | current work | CPU Workgroup and serial/cooperative Vulkan schedulers now advance the same 64-bit issue-slot clock in every wave, including sleeping slots; the first tick is zero and the ABI value survives budget checkpoints. Standalone CPU Wave steps use one tick per step. This is a deterministic fallback clock, not PS4 cycle timing; no build, tests, or game comparison were run. |
| Route native image variants | `f20ffb58`, `c756b4e3` + current work | Native gather keeps compare through `OpImageDrefGather` and admits MIMG offsets only when statically known and inside Vulkan's guaranteed gather range `[-8, 7]`; the existing typed-SSA offset reaches SPIR-V `ConstOffset`. Gather LOD, bias, clamp, level-zero, and derivative variants, plus dynamic or out-of-range offsets, set `requires_virtual_execution` before native translation stops. No build or tests were run for this frontend change. |
| Add native-width FP64 LDEXP | `c6d9679b` | Added `FPLdexp64` to typed SSA, SPIR-V, FP64-to-FP32 lowering and both IR ledgers. Native `V_LDEXP_F64` no longer narrows through the F32-only IR operation. IR/backend syntax checks and opcode-ledger audit pass. |
| Complete ordinary native divide/control dispatch | `3bfb5d1d`, `6579e884`, `c95fde09`, `c6582435`, `ba74ece7` + current work | The native divide admission is intentionally withdrawn: all six `V_DIV_{SCALE,FMAS,FIXUP}_{F32,F64}` forms are intercepted before native lowering, set `requires_virtual_execution`, and cannot reach SPIR-V emission. Native `V_TRIG_PREOP_F64` and `V_SQRT_F64` use the same gate. Pipeline callers forward the failure to Virtual Wave; its compiler checks the decoded operands and can reject unsupported forms. Native `S_SETKILL` is also rejected for all forms; virtual CPU and GLSL retain its mutable wave kill bit and consume it when assembling fragment output. Profiling/exception-clear no-ops are explicit; the opcode audit records category-dispatched `EXP` exports. No build or runtime checks were run for the current gate. |

| Replay clip/cull distances through all triangle stages | `7389dba7`, `4a8ed92d`, `ed288a18`, `baa623c2` | Direct VS, TES, and GS replay now carry POS2/POS3 masks and values through clipping, culling, geometry rings, and final rasterization. Missing geometry distance exports are rejected; no distance is silently treated as zero. |
| Clip line primitives against guest distance planes | `b5d65564` | Homogeneous line clipping preserves endpoint basis and distance interpolation. Points outside are discarded; screen rectangles and unresolved partial contracts remain explicit unsupported results. |
| Replay viewport and layer indices through tessellation and geometry | `2cfcfc22`, `074d3247`, `85ce95b1` | Final-stage POS1.w and MISC.z exports are captured from TES/GS output and carried through geometry rings. Replay resolves the values from the original primitive's provoking corner before clipping and expansion, and retains them on child primitives; missing/out-of-range selected values and contradictory Layer/RenderTargetIndex aliases reject. Regression sources cover mixed non-provoking values, selected-index rejection and polygon-mode propagation. No build or tests were run. |
| Replay fixed-function user clip planes in virtual graphics | `725a80f9`, `4402bbdf`, `2991d4a6` | Six PA_CL_UCP planes are evaluated after the final VS/TES/GS position export and also clip RectList screen polygons. Renderer routing preserves shader ClipDistance exports. The RectList candidate still needs CPU/GPU differential and game verification. |
| Replay point size through tessellation and geometry | `13083dae` | Final-stage MISC13 point-size reads are now enabled for point primitives in TES/GS replay, while non-point primitives and non-final vertex stages remain rejected. |
| Decode B128 conditional exchange from real DS words | `8f5c3b6b` | DS opcode 253 now has a DataShare format row and a 16-byte size contract, connecting real decoder output to the existing virtual LDS/GDS four-word conditional exchange. |
| Route FP64 reciprocal operations through the bit-precise virtual path | `67331037` | `V_RCP/RSQ_{F64}` native host arithmetic is no longer admitted without approximation, denormal, signed-invalid and rounding proofs; all four forms use the existing virtual FP64 admission and evaluator. |
| Cover the FP64 TRIG_PREOP exponent range | `c26c4765` | Extended the shared CPU/Vulkan 2/pi ROM from 1,184 to 2,688 bits. The table now covers the full 0..31 selector and 11-bit exponent range used by the evaluator; numerical reference, shader compilation/SPIR-V, and guest differential checks were not run. |
| Persist virtual GWS state across dispatch shapes and sequential queues | `a221d38c` + current GFX7 allocation follow-up | Compute and synchronized Graphics import/export a shape-independent ledger indexed by physical resource ID. Sequential Graphics/ASC operations with overlapping decoded assignments share the same candidate values; queue reset preserves an ID while another queue still owns it and clears it after the last owner resets. The model has no allocation-generation lease and cannot progress a blocked consumer concurrently with another queue. No build or runtime checks were run. |
| Record native FP64 square root in IR ledgers | `f25e54b3` | Added the FPSqrt64 operation to both ledgers; the opcode audit now passes with 459/459 IR declarations. |
| Close native floating-point semantic fallbacks | `e93b9142`, `0418ef23`, `ab83e52f`, `0004ab2d`, `33d53fa9`, `be389847`, `968d1a70`, `228b7763`, `cf8ca1b8`, `9f5e4817`, `5ac9b75c` | Invalid translator operands now fail into virtual execution without `UNREACHABLE` or out-of-range register access. Native reciprocal, extended SFU, FP conversion, FREXP and packed-byte paths are withdrawn where the guest behavior is not proven; virtual compute prefers the corresponding candidate implementations. DIV FIXUP now handles source-NaN priority, zero/zero and infinity/infinity qNaN cases. FP16/32/64 virtual roots handle negative infinity explicitly. Diff check and opcode audit pass; build, SPIR-V, differential and hardware execution remain unrun. |

The zero-bit tests cover scalar execution with empty EXEC, SCC updates for counts, preservation for scans and reversal, an all-ones input, bit 63, and a destination aliased to a source register pair.

The full local GCC Debug CTest run passed 597 tests and skipped eight. The single excluded test, `NetLib.UnixDatagramSockets`, failed in the unfiltered run because the execution environment rejects `socket(AF_UNIX, SOCK_DGRAM)` with `EPERM`. The local Linux emulator binary linked and its CLI help ran.

GitHub Actions passed the Ubuntu, Windows and macOS C++ test jobs, the Windows SDL build, and the virtual-wave differential workflow at `55f8466`. The Windows logs confirm that `shadps4_virtual_wave_executor_test` passed. The Linux and macOS release builds were still running when this status was recorded.

## Remaining implementation and verification

The [remaining implementation specification](gpu_remaining_implementation_spec.md) defines
the implementation boundaries, missing guest observations, and acceptance tests for these items.

The current feature-based planning estimate is approximately 4,350–8,950 production lines and
2,200–4,600 test lines. This is not a subtraction of changed lines: it excludes the completed
window-offset, viewport-index, point-size, image-unmap, FMASK invalidation, resolve-guard and
native/virtual selection work, while retaining the unimplemented semantics and hardware-proof
gates listed below.

| Design requirement | Current implementation | Open work |
| --- | --- | --- |
| Guest opcode semantics and lowering | `frontend/translate`, `virtual_gcn_compiler.h`, `virtual_wave_executor.h`, `virtual_wave_reference.comp` | Extend scalar 64-bit operations and vector rounding, conversion, FP16/FP64 coverage. FP64 TRIG_PREOP now covers its encoded selector/exponent range; CPU/Vulkan and guest numerical equivalence still need validation. DPP FETCH_INACTIVE now reads valid defined inactive lanes in virtual DPP ALU and compare paths. General FP32/FP64 FMA now quiets signaling/quiet NaNs and handles invalid zero×infinity and opposite signed infinities; finite inputs keep the existing single-round implementation. FP16 packed FMA now follows the same exceptional-input evaluation path in CPU and Vulkan replay, including signaling/quiet NaNs and invalid infinite products; guest NaN priority remains unverified. DIV_SCALE now applies MODE input flush, handles special inputs, supports normalized subnormals, and sets its flag only when scaling occurs. DIV_FMAS now evaluates the unscaled VCC-false path through the existing NaN/infinity-aware FMA; only the VCC-true scaled path requires normal finite inputs. This is a public-GCN-derived candidate and remains unverified against PS4. DIV_FIXUP now applies MODE input/output flush, uses the documented S0/S1 sign for denominator-zero/infinity cases and S1/S2 sign for numerator-zero/infinity cases, retains the finite nonzero S0 candidate, repairs a NaN candidate through the integer divider, and prioritizes a signaling numerator NaN. These rules remain unverified against PS4. FP16/FP32/FP64 reciprocal, square-root, and reciprocal-square-root paths now quiet NaN inputs and return a quiet NaN for negative nonzero roots, including negative infinity. FP32 EXP2/LOG2/SIN/COS now quiet NaN inputs, and LOG2 of negative nonzero values plus SIN/COS of infinity return a quiet NaN. The numerical SFU profile remains unverified against PS4. Continue auditing privileged/debug opcodes, remaining modifiers, SDWA/DPP edge encodings and native fallbacks from the per-instruction ledger. |
| Virtual texture sampling | `virtual_texture_decode.h`, `virtual_cube_texture.h`, `virtual_graphics_draw.h` | Cube `IMAGE_SAMPLE_D` admits normalized face-local gradients through the shared Q8 estimator and square face dimensions. Implicit cube LOD now has a CPU/GLSL candidate for quads that cross faces: the upper-left lane selects the projection face, all four directions are projected there, and invalid/back-facing projection fails closed. Normalized cube offsets are added as signed Q8 texel displacements; coordinates moved outside the selected face fail closed, while seamless filter taps can cross edges. Cube color gather admits level zero and nearest-mip explicit, quad-shared implicit, or per-lane explicit-gradient LOD; trilinear gathers, coarse-gradient gather and ambiguous corners reject. Cube depth comparisons now compare each mapped tap before gather/PCF filtering, including seamless face-edge taps; comparison gather follows the color LOD paths. Cube snapshots now admit base-mip and aligned full-cube layer views, with IDs rebased to the view; partial face sets and subviews with resource minimum LOD reject. Volume snapshots admit a base-mip tail with the corresponding shrinking 3D extent; array-layer fields remain invalid. Depth comparison now admits 3D volumes and compares Z border taps before interpolation; this inferred profile has not been checked against PS4. Face-edge LOD, offset, gather, and minification-boundary behavior still need PS4 comparison. Custom borders now admit codec-supported fixed-size formats with identity channel selection and compare 1D, 2D and 2D-array depth taps against the sampler table red component before filtering, after enforcing normalized depth range. Half-border nearest taps now use the existing Q8 clamp and per-tap border resolution; gather and explicit offsets remain rejected for these modes. This candidate has not been compared with PS4. Storage-image writes and atomics admit coherent RGBA32 views; sparse storage-image dmask writes now map compact VGPR inputs to selected channels in both virtual executors, preserve other channels, require identity selection for virtual stores, and route non-0xf native stores to virtual replay because SPIR-V image writes lack channel masks. Codec-backed non-aliased partial graphics writes track selected channels; alias writes remain exclusive. Non-R32 image atomics remain gated. |
| Memory and synchronization | `virtual_workgroup_executor.h`, `virtual_compute_inputs.h`, `emit_spirv_atomic.cpp` | Generic MUBUF GLC/SLC now reaches native volatile accesses, coherent atomic semantics, and the virtual Vulkan barrier path; storage-image GLC/SLC load/store/atomic now carries device/system ordering and coherent atomic semantics in both native and Virtual Wave admission. Virtual MUBUF/MTBUF TFE loads now admit in-range raw, subword, vector and formatted forms with a reserved untouched status VGPR; address-width/LDS, sampled/packed/status image forms, and system/host visibility outside the admitted storage-image profile remain gated. Native and Virtual now admit all pre-GFX9 `S_WAITCNT` threshold fields and reject reserved bits; `0x0f7f` is no-wait, while other thresholds use a conservative full device-memory barrier because the native ABI has no per-queue depth. This can change race ordering and needs PS4 comparison. Virtual `S_SLEEP`/`S_SETPRIO` now carry logical sleep ticks and wave priority through the CPU and Vulkan workgroup schedulers; native SSA still falls back because it has no guest scheduler state. Extend dynamic SRT, address resolution, GDS, alias and ordering rules, workgroup communication, 64-bit atomic fallbacks and off-chip LDS. Check each atomic against its guest operand and result contract. |
| Graphics replay and wave construction | `tessellation_geometry.cpp`, `virtual_stage_replay.h`, `virtual_graphics_draw.h` | Compare patch traversal, reuse, CU/wave assignment and lane packing with PS4 traces. ViewportIndex/Layer, point-size, clip/cull exports, fixed-function user clip planes, screen-space RectList clipping, clipped diagonal lines, tessellated isoline/point/line routing, face-selected polygon modes and direct-VS vertex kill are implemented in bounded paths. Replay now uses common limits of 65536 vertices/primitives, 1,048,576 quads, 4,194,304 events/samples and 65536 instructions; larger derived work still fails at those budgets. Mixed/unsupported layer effects and synchronization remain open. |
| Route primitive restart to virtual assembly | `6a196830`, `fe6e94ab` | The programmed restart register is masked to the selected 16- or 32-bit index width before comparison. Indexed patch streams split at that value, reset control-point grouping, and keep sequential per-instance patch IDs across runs. Direct and indirect draws route restart to virtual assembly when Vulkan lacks list/patch support or the effective value is not the width's fixed marker. Incomplete patch tails are discarded at each run boundary; an all-marker stream is a successful no-op before shader or attachment work. Guest behavior remains unverified; no build or runtime verification was run. |
| Fragment coverage and output | `fragment_quad.h`, `fragment_merger.h`, `virtual_fragment_raster.comp`, `virtual_fragment_merger.comp` | Verify helper lanes, WQM, discard and output ordering. D24S8, unequal depth anchors, readable uncompressed FMASK color mapping, sample-frequency alpha-to-coverage, and single-sample R8/R16/R32 three-channel color transfers now have candidate paths. Compressed EQAA metadata, remaining target formats and feedback remain open. |
| Packed integer render targets | `fragment_merger.h`, `fragment_merger_gpu_abi.h`, `virtual_fragment_merger.comp`, `vk_rasterizer.cpp` | A2B10G10R10 UINT/SINT attachment stores preserve their packed 10/10/10/2 fields, validate guest integer exports, and use the existing raw 32-bit sample transfer. Integer blending remains rejected. No build or runtime verification was run. |
| Virtual image formats | `vk_rasterizer.cpp`, `virtual_workgroup_executor.h`, `virtual_image_layout.h`, `virtual_wave_reference.comp` | Virtual sampled and storage image replay recognizes RGB32 UINT/SINT/FLOAT views as three raw dwords per texel, carries 96-bit coherent identity through CPU and Vulkan alias normalization, and uses RGB32_UINT as the canonical cache view. E5B9G9R9 image reads decode one physical dword to shared-exponent RGB; direct typed stores are rejected by the guest image-format capability. Snapshots retain the original dword; writeback through the E5 view requires unchanged decoded RGB, while a compatible writable 4-byte alias transports the raw replacement word and decodes new RGB. Format10_10_10_2 now uses raw R32_UINT snapshots to decode its guest 2/10/10/10 field order despite the host format remap; typed UNORM/SNORM/UINT/SINT loads and arbitrary component-mask stores keep unselected packed fields, while noncanonical SNORM encodings, out-of-range integer fields, and aliased partial-write conflicts reject. Format11_11_10 FLOAT uses the guest's 10/11/11 dword layout over the remapped B10G11R11 host format. Host capability, build, SPIR-V, CPU/Vulkan differential and game behavior remain unverified. |
| FS ancillary input | `vk_rasterizer.cpp`, `virtual_graphics_draw.h` | Virtual FS now receives `PackedAncillary` with sample ID in bits 8..11 and primitive layer in bits 16..26, using the sample-group first sample. Layer overflow rejects. Multisample pixel-rate ancillary remains gated because it has no unique sample ID in the current replay model. No build or runtime verification was run. |
| Draw and dispatch selection | `vk_rasterizer.cpp`, `vk_pipeline_cache.cpp` | Extend exact native and virtual plan selection. Direct replay admits up to 65536 input indices, 256 instances and 65536 shader-code words under shared derived-work budgets; virtual Compute also admits code through 65536 words. Indirect tessellation and geometry replay can batch records with zero base offsets. Virtual graphics is selected automatically for subgroup-size mismatch, vertex viewport-index replay, or explicit pipeline rejection; the environment variable remains available to opt in on other hosts. |
| Build, hardware and performance | [Build and Release](https://github.com/ruisie/shadPS4/actions/runs/47501037477), [Virtual Wave Reference](https://github.com/ruisie/shadPS4/actions/runs/47501037448) | Compare on GTX 1660 Ti and a Wave64 GPU, compare against PS4 captures, replay in-game PM4 command streams, run game regression and measure performance. |

The remaining blank native entries in the opcode ledger are intentional fallback gates, not
unhandled ordinary arithmetic: dynamic SGPR/REGRD and MOVREL/FED debug-register access,
debug-conditional branches and `S_SETHALT` require guest wave state; `V_TRIG_PREOP_F64` has a
full-range virtual 2/pi table but lacks guest numerical validation; `DS_ORDERED_COUNT` preserves
the source operand, M0 interval, add/swap selector, shader stage and release/done flags. CPU and
Vulkan reference differential cases now cover two-wave ordered updates, first-active-lane source
selection, return broadcast, swap, empty EXEC, invalid controls, undefined input and M0 bounds;
GCN lowering checks the encoded stage and controls. These tests were added but not run. The
workgroup and Graphics creation-order schedules remain inferred compatibility profiles. Graphics
carries VMID-mapped GDS data through ordered stages and shares ordinary-GDS snapshots
across stages through the exact coherence domain, using reduction certificates and ownership tracking. A
single stage can combine GWS with ordinary GDS through the dispatch-local ledger when no other stage uses
GDS. A single ordered stage can mix ordinary GDS operations with ordered count; ordinary-only stages cannot
join an ordered draw. Same-stage GWS plus ordered GDS is admitted only when every GWS operation is non-suspending;
`Acquire` and `Barrier` remain rejected there. Multi-stage GDS alongside same-stage GWS, indirect cohorts and
cross-queue scheduler state remain rejected. Distinct-stage GWS/GDS programs use their
separate private state in renderer stage order. Virtual Compute records
resource-backed workgroups one at a time with storage barriers. Conditional 64-bit exchanges require GDS
or a 64-bit compare/exchange contract that Vulkan shared memory does not provide; and the
privileged `V_MOV_FED_B32`/RFE forms are rejected. Their virtual/compiler paths or explicit
unsupported results remain the source of truth. This keeps the native path from silently
substituting a host operation with different Wave64 semantics.

The coverage and pass/fail records apply to the listed revisions. Virtual graphics tests exercise the software Vulkan implementation. Real GPU execution and guest topology remain separate validation requirements.

## Integer conversion extension (2026-12-05)

Added virtual `V_CVT_F32_I32`, `V_CVT_F32_U32`, `V_CVT_I32_F32`, `V_CVT_U32_F32` and `V_CVT_F32_UBYTE0..3` through the existing FloatAlu path. Integer inputs bypass FP denormal flushing and finite checks; FP-to-integer conversion handles NaN, infinities, signed zero and saturation without undefined native casts. Integer-to-float uses the selected FP32 rounding mode. Signed saturation follows the candidate INT32_MIN/INT32_MAX profile; real PS4 exceptional-value behavior is not certified. ABI version 38. The eight added cases bring the virtual declaration count to 349 (from 341). The standalone integer conversion test passed 13,890,976 checks with GCC, Clang and ASan/UBSan. Decoder, CPU/Vulkan differential and complete emulator build tests remain to be confirmed on the new revision. Source reference: AMD Sea Islands ISA (2013), VOP1 conversion instructions, and CLRX GCN instruction reference. No claim of physical PS4 equivalence.

At `8688e44a`, the Linux, macOS and Windows build and test jobs in
[Build and Release](https://github.com/ruisie/shadPS4/actions/runs/47483855976), and the
[Virtual Wave Reference](https://github.com/ruisie/shadPS4/actions/runs/47483855960) passed. The
non-blocking [clang-format job](https://github.com/ruisie/shadPS4/actions/runs/47483855976/job/145560821269)
failed. The repository check reproduced a clang-format 23 mismatch in the integer conversion helper,
corrected by `1c69aacf`.

The Sea Islands ISA describes negative signed overflow as `-max_int`, including for
negative infinity. CLRX describes the lower saturation bound as `INT32_MIN`. A PS4 hardware
comparison around `-2^31` is needed to resolve the discrepancy.

## Binary16 conversions (2026-12-05)

| Change | Commit | Evidence |
| --- | --- | --- |
| Share binary16 widening with the BC6H decoder and add portable narrowing | `48798837` | 1,479,798 independent comparisons with GCC, Clang and GCC ASan/UBSan. Widening covers every binary16 bit pattern. Narrowing covers both signs, adjacent midpoints and four rounding directions. BC6H and BC7 regressions passed. |
| Execute the three GCN half conversions in CPU and Vulkan virtual waves | `35b9b6ed` | Raw VOP1/VOP2/VOP3 tests and 789 CPU/Vulkan full-state comparisons per execution mode on lavapipe. The raster and merger SPIR-V modules and both wave variants passed `spirv-val`. ABI version 39. |
| Lower native `V_CVT_PKRTZ_F16_F32` to integer operations | `eec6ee89` | 85 GCN tests passed on lavapipe, including fixed RTZ packing with subnormals, overflow, signed zero and a NaN payload. |
| Lower native `V_CVT_F16_F32` with the guest rounding mode | `92809ff8` | Native Vulkan checks cover all four rounding modes, including ties, overflow, subnormal boundaries, signed zero and NaN. |
| Widen native `V_CVT_F32_F16` without a Vulkan Float16 dependency | `12c4c245` | Native Vulkan checks cover low-half selection, subnormals, signed zero, infinity, quieting a NaN, and VOP3 source sign modifiers. |

The virtual path preserves half denormals and uses FP32 MODE rounding for `V_CVT_F16_F32`,
following the GCN 1.0/1.1 candidate described in the
[CLRX VOP1 reference](https://github-wiki-see.page/m/CLRX/CLRX-mirror/wiki/GcnInstrsVop1).
The [Sea Islands ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf)
specifies fixed RTZ packing with SRC0 in the low half and SRC1 in the high half. PS4 measurements
are still needed to verify rounding control, NaN payloads and exception behavior. The virtual path
accepts unmodified operands and requires register or explicit literal sources for half widening.
SDWA, DPP, operand selection and other FP16 arithmetic remain open.

## Integer packing, scalar immediates and data share (2026-12-05)

| Change | Commit | Evidence |
| --- | --- | --- |
| Saturate signed and unsigned 32-to-16-bit packs in native and virtual execution | `3aeb36d8` | Native Vulkan, decoded GCN, and both virtual Vulkan modes cover saturation, operand order and aliasing. Both virtual modes passed 791 full-state comparisons on lavapipe. The serial run passed on retry after a cold software-GPU fence timeout. ABI version 40. |
| Admit `S_MOVK_I32`, `S_ADDK_I32` and all twelve `S_CMPK` variants | `657c5efa` | Decoded GCN cases verify execution with empty EXEC, signed overflow into SCC, and all immediate predicates. Native Vulkan tests verify zero extension for unsigned comparisons and sign extension for signed comparisons. |
| Decode and execute `DS_NOP` in both paths | `44ea267a` | Native Vulkan without allocated LDS and virtual execution with an undefined address VGPR passed. |

The opcode ledgers pass `python3 scripts/audit_gpu_opcodes.py --check`. The 720 explicit
virtual compiler cases still require individual operand and execution review. The removed
scheduler/debug cases now fail admission rather than being treated as synchronous no-ops. The remaining
renderer coverage and host/guest verification requirements are listed above.

The local Linux Release emulator built with Clang 19 and completed `shadps4 --help`.
The full native and virtual GCN suite passed all 93 tests. CTest passed 612 tests and skipped
eight with `NetLib.UnixDatagramSockets` excluded. That test fails in this environment, where
`socket(AF_UNIX, SOCK_DGRAM)` returns `EPERM`. The repository's clang-format 23 check passed.
No GTX 1660 Ti, PS4 hardware or game regression measurements were available for this revision.

## Draw replay, texture sampling and data share (2026-12-05)

| Change | Commit | Evidence |
| --- | --- | --- |
| Route a single indexed or non-indexed indirect record through virtual graphics | [9ee366e8](https://github.com/ruisie/shadPS4/commit/9ee366e873e5653779e340de543cdc7b1448f704) | Checked record decoding, bounds, optional count, relative vertex and instance IDs, and SGPR base-value mapping. |
| Select magnification and minification filters independently | [d6430d40](https://github.com/ruisie/shadPS4/commit/d6430d4008e3f269eb6baa56194860613ab3c3d7) | Compared the LOD boundary, sampler bias and clamp, one-level textures, level zero, and implicit quad gradients. |
| Execute explicit texture gradients | [f4fee923](https://github.com/ruisie/shadPS4/commit/f4fee92361f6be5b393ec9a6b13989c160f91970) | Decoded VADDR and compared 2D, array and volume gradients, undefined operands, and single-lane operation. |
| Execute 32- and 64-bit LDS reverse subtraction | [6f0cb34d](https://github.com/ruisie/shadPS4/commit/6f0cb34dcd1b86552231d263264ff1c32f8403d8) | Verified both return forms in virtual execution and native LDS operand order and wraparound. GDS and LDS spill execution remain open. |
| Apply shader-provided fragment LOD bias | [4a7a6390](https://github.com/ruisie/shadPS4/commit/4a7a6390a84501cd3c943baa8857add8371b04ac) | Compared separate per-lane bias, sampler bias, mip filtering and clamp, and nonfinite rejection. |
| Apply signed packed texel offsets in virtual samples | [40a12758](https://github.com/ruisie/shadPS4/commit/40a12758980a369852c28b1635610a8f6622cf8a) | Verified five decoded instruction forms, displacement at each mip, address modes, linear filtering, and array and volume behavior. |
| Execute storage-image atomic subtraction | [f9234259](https://github.com/ruisie/shadPS4/commit/f923425936d827cb089bccb4b30cd62245ddea65) | Checked native IR lowering and CPU/Vulkan virtual execution with wraparound, GLC and competing lanes. |
| Admit two-input ROP3 in virtual RGBA8 graphics | [91bd7ee3](https://github.com/ruisie/shadPS4/commit/91bd7ee3edc478e0cbd305f857fe7bd715241d25) | Verified all table admission decisions and XOR with an attachment component write mask in Vulkan draw replay. |

At `91bd7ee3`, the standalone Linux Release build linked and ran `shadps4 --help`. Lavapipe
serial and cooperative execution each passed 835 full-state comparisons. The merger suite
also checked 1,024 ROP3 component results. CTest recorded 620 passes, eight skips and one
failure. The execution environment denied creation of the Unix datagram socket used by
`NetLib.UnixDatagramSockets`. The opcode audits and clang-format checks passed.

## Indirect batches, multisample replay, texture borders and scalar ALU (2026-12-05)

| Change | Commit | Evidence |
| --- | --- | --- |
| Collect subdraws in one ordered transaction | [eefbced3](https://github.com/ruisie/shadPS4/commit/eefbced3811a41077c39b8c92c7cddbb83e6fdbd) | CPU tests cover ordered overlap, aggregate limits and a later subdraw failure that leaves the original framebuffer intact. |
| Connect indirect batches to the opt-in renderer | [ce193db8](https://github.com/ruisie/shadPS4/commit/ce193db8b15cdefa5b92b6e61cf0f32164c2bb91) | Tests cover packed records, count limits, empty records, index bounds and distinct base values for each subdraw. Lavapipe passed 841 full-state comparisons in each execution mode and the [differential workflow](https://github.com/ruisie/shadPS4/actions/runs/47521966754) passed. |
| Transfer individual RGBA8 samples between Vulkan images and buffers | [f961dd91](https://github.com/ruisie/shadPS4/commit/f961dd91f4cd7b5703f04651ad3faee53ab9530f) | A four-sample Vulkan image preserved all 308 values after a write and read. Each sample uses distinct test data. |
| Replay equal-sample MSAA color through the opt-in renderer | [4d923bf8](https://github.com/ruisie/shadPS4/commit/4d923bf8f13ae073b2418e759a2098562511f284) | The adapter admits two, four and eight samples. Synthetic four-sample replay updates the samples selected by the shader mask. Both Vulkan modes passed 844 full-state comparisons and the [differential workflow](https://github.com/ruisie/shadPS4/actions/runs/47522802954) passed. |
| Sign-extend a scalar byte or halfword in native and virtual execution | [43cec0c8](https://github.com/ruisie/shadPS4/commit/43cec0c86d6785bae69d099a58937c7206c458c8) | All 103 focused GCN tests passed. Vulkan serial and cooperative modes each passed 850 full-state comparisons, including aliased operands, empty EXEC and preserved SCC. The Linux executable linked and ran CLI help. ABI version 47. |
| Apply fixed border colors during virtual 2D and 2D-array sampling | [696fea67](https://github.com/ruisie/shadPS4/commit/696fea67e1e13c809a72af79c4ba29573cd362be) | Compared all three fixed colors at nearest and linear filtering boundaries. Tested array layers and rejection of custom border or ineligible image descriptors. The [differential workflow](https://github.com/ruisie/shadPS4/actions/runs/47524129185) passed. ABI version 48. |
| Use the appropriate MSAA sample positions for each pixel in a quad | [089484ac](https://github.com/ruisie/shadPS4/commit/089484acc7dcca6bf2ff34f982677da530b1fba8) | Tests distinguish all four pixel positions and verify covered sample IDs along a triangle edge. Both Vulkan modes passed 862 full-state comparisons and the [differential workflow](https://github.com/ruisie/shadPS4/actions/runs/47524458510) passed. |
| Compile both scalar bitfield mask operations for virtual waves | [96b9cb74](https://github.com/ruisie/shadPS4/commit/96b9cb74e0abf056e7d5dd6a2daad58178ea1502) | All 104 focused GCN tests passed. The bitfield and SAD suite passed 13,377,936 checks under ASan and UBSan with leak detection disabled in the sandbox. Both Vulkan modes passed 865 full-state comparisons, including cross-dword fields, operand masking, empty EXEC and preserved SCC. ABI version 49. |
| Test read-only multisample D32 depth during virtual draws | [25294304](https://github.com/ruisie/shadPS4/commit/25294304194f25f75b8623a22c56f55766fadca0) | Four-sample Vulkan depth reads preserved all 308 expected values. Synthetic draw replay compared each sample against its own depth, updated only passing color samples and preserved depth. Both Vulkan execution modes passed 868 full-state comparisons. |
| Gather one component from four level-zero texels, with optional offsets | [9864a1c0](https://github.com/ruisie/shadPS4/commit/9864a1c0cc0a116de3fa5793056c093080f83e0f) | Verified raw GCN decode, one-bit DMASK, four VGPR results with aliased coordinates, 2D array layers, tap order, signed offsets and fixed border substitution. Both Vulkan modes passed 871 full-state comparisons with Vulkan validation enabled. ABI version 50. |

At `25294304`, the relinked Linux executable ran `shadps4 --help`. The local CTest run rebuilt
the affected GPU binaries and recorded 623 passes, eight skips and one failure out of 632.
`NetLib.UnixDatagramSockets` failed when the environment denied `socket(AF_UNIX, SOCK_DGRAM)`.
The run without that case had zero failures. The GCN and IR ledgers and Vulkan 1.1 SPIR-V
validation passed. The sequential Vulkan test also passed with `VK_LAYER_KHRONOS_validation`
enabled. The [Virtual Wave Reference workflow](https://github.com/ruisie/shadPS4/actions/runs/47525467152)
passed. The associated [Build and Release run](https://github.com/ruisie/shadPS4/actions/runs/47525467199)
tracks the Linux, Windows and macOS build and test jobs for this revision.

At `9864a1c0`, all 105 focused GCN tests passed. The Linux executable was relinked after
recompiling the changed renderer and scalar translator with GCC and Clang 19. Both binaries ran
CLI help. The local CTest rerun passed 624 cases and skipped eight with `NetLib.UnixDatagramSockets`
excluded for the socket restriction above. The [Vulkan reference run](https://github.com/ruisie/shadPS4/actions/runs/47526490439)
and the Ubuntu, macOS and Windows C++ test jobs in the
[cross-platform run](https://github.com/ruisie/shadPS4/actions/runs/47526490415) passed.

The profiles and fallback conditions are described in the [detailed design](gpu_remaining_detailed_design.md#experimental-renderer-entry-point). Software Vulkan exercises the private draw stages, coverage, ordering and sample transfers. PM4 capture replay on PS4 and graphics results and performance on GTX 1660 Ti still require hardware access. EQAA in particular needs a verified mapping from coverage samples to stored fragments, including FMASK and the guest sample order. Exact guest wave assignment, texture precision and game regressions remain open.

### Indirect tessellation and geometry records

The experimental adapter reads dword-aligned, optionally padded indirect
records. Nonempty tessellation and geometry records are staged in command
order with shared plan and attachment budgets. Geometry preserves each
record's primitive numbering while rebasing internal output slots.
Tessellation separates patch residencies by draw and instance. Nonzero
base values and base SGPR overrides in these stages remain outside
admission. VS-only replay retains its per-record base SGPR support.
The CPU graphics replay test covers record sizes, strides, and geometry
plan concatenation. Commit `10b0d4ac` connects isoline TES output to point/line
rasterization, point output from all supported domains, and topology-specific
GS input corner counts. Isoline factors use the two factor words at offsets 0
and 4. Factor-buffer layout and PS4 runtime behavior remain unverified; no build
or tests were run.

## Multisample depth writeback, quad masks and scalar bit comparison

| Change | Commit | Evidence |
| --- | --- | --- |
| Write individual D32 samples through a Vulkan depth attachment | [325ac003](https://github.com/ruisie/shadPS4/commit/325ac003ec6b2d7abf4dfb416dfcc0edebc1c671) | A four-sample Vulkan image passed 616 readback comparisons across a full write and a selective write that preserved other samples. |
| Commit changed depth values after virtual replay succeeds | [3d6ed1c5](https://github.com/ruisie/shadPS4/commit/3d6ed1c5cce6498bc1ee788e4baf570d650c6137) | Verified late depth tests, selective CPU staging, preserved samples, depth-value preflight, and both Vulkan execution modes with 874 full-state comparisons. |
| Honor shader depth exports during virtual MSAA replay | [75cc3ccd](https://github.com/ruisie/shadPS4/commit/75cc3ccdaaecbb3eec6bf670fbe02208a6ceb913) | The shader's exported depth passes a sample whose interpolated depth would fail, and the exported sample mask limits the affected samples. Both Vulkan modes passed 877 comparisons. |
| Apply per-pixel AA masks to the quad coverage | [b1d13ed6](https://github.com/ruisie/shadPS4/commit/b1d13ed6bd2de04480ce1bc1a0b34c38ca26c606) | CPU tests cover replicated mask encoding and invalid replication. Vulkan tests cover four distinct pixel parities and intersection with a shader-exported sample mask. Both modes passed 880 comparisons. |
| Execute `S_BITCMP0_B32`, `S_BITCMP1_B32`, `S_BITCMP0_B64` and `S_BITCMP1_B64` | [13c6bcea](https://github.com/ruisie/shadPS4/commit/13c6bceab37f0c48346b5b469f096a66b92d7b55) | Raw GCN and Vulkan tests verified SCC for masked indices at bits 31 and 63 with empty EXEC. All 106 focused GCN tests passed. Both Vulkan modes passed 892 comparisons. ABI version 51. |
| Reject shader depth exports outside the admitted range before committing MSAA | [ef60f68b](https://github.com/ruisie/shadPS4/commit/ef60f68bdd372ebe51586a1cf32da92b63146136) | A compare-only draw with a negative exported depth left the destination depth and color intact. Both Vulkan modes passed 894 full-state comparisons with validation enabled. |

At `ef60f68b`, the Linux CLI ran after relinking the affected sources with Clang 19. The local CTest
run recorded 625 passes and eight skips with the known Unix socket case excluded. GitHub tracks the
[Vulkan differential workflow](https://github.com/ruisie/shadPS4/actions/runs/47531842793) and the
[cross-platform builds and tests](https://github.com/ruisie/shadPS4/actions/runs/47531842783) for this revision.

## Multisample D32S8 implementation (2026-12-06)

| Change | Commit | Evidence |
| --- | --- | --- |
| Fix Windows SDL enum narrowing in D32 writeback | `473b3cf` | Remote one-line diff confirmed; final build confirmation deferred by user. |
| Read unsigned stencil samples and connect read-only D32S8 replay | `19cbf52` | Renderer admission and aspect transfer implementation; compilation and Vulkan execution not yet confirmed. |
| Write changed stencil bits through masked attachment inversion; support combined-format depth writeback | `6ca57f3` | Production opt-in renderer path implemented; compilation and Vulkan execution not yet confirmed. |
| Add Vulkan D32S8 differential test and SPIR-V build/validation jobs | `078103e` | Tests authored, results pending. |
| Exercise per-sample stencil compare/masks and preservation of both aspects | `454168c` | Tests authored, results pending. |

The equal-sample D32S8 path remains experimental. Full-build and CI confirmation are deferred
until the implementation phase is complete. Do not claim hardware equivalence or game readiness
from these changes. On PS4 Base/Neo, collect a PM4 draw with 2/4/8 samples, depth and stencil
registers (including front/back masks and reference values), initial and final per-sample color,
depth and stencil, and covered sample IDs. Repeat with fail/depth-fail/pass operations, partial
write masks, depth-only writes, stencil-only writes, and shader discard/sample-mask export.
Compare the same capture on GTX 1660 Ti, including fallback for ineligible compressed/aliased
attachments; measure writeback pass and synchronization costs. No such captures are available.

## Multisample UNORM16 depth (2026-12-06)

| Change | Commit | Evidence |
| --- | --- | --- |
| Admit D16/D16S8 sample transfer and depth writeback through the experimental renderer | `79d2316` | Integer staging, format-dependent shader variants and validated range. Full build and actual GPU test pending. |
| Add D16 exhaustive roundtrip and combined D16S8 aspect-preservation differential tests | `f097562` | Test and CI integration authored; execution results pending. |

Independent local arithmetic checks: all 65536 UNORM16 values survived a float32 normalization
and rounded reconstruction, and all 65536 old/new stencil-byte pairs were reconstructed using
masked bit inversion. These are mathematical checks only, not Vulkan execution or emulator tests.
For PS4 Base/Neo and GTX 1660 Ti, collect raw D16/D16S8 samples before and after depth tests
and writes around integer quantization boundaries, endpoints, partial coverage, and shader depth
exports. Compare depth/stencil and color updates and identify host-format support or fallback.
Sample-frequency replay now handles both full-rate and intermediate `PS_ITER_SAMPLES` values
with a documented contiguous-group candidate. Exact PS4 grouping, centroid priority, derivatives,
coverage ordering and wave membership still need capture evidence.

## Centroid and full-rate MSAA interpolation (2026-12-06)

| Change | Commit | Evidence |
| --- | --- | --- |
| Decode centroid priority and select coverage before/after AA mask | `c9d883a` | Renderer and replay implementation; tests pending. |
| Execute sample-frequency groups, coverage input, shader mask and alpha-to-coverage | `30c8355` + `56546585`, `35d793af`, `2023145d` + pending commit | Full-rate and intermediate `PS_ITER_SAMPLES` values partition samples into contiguous groups. Each group's invocation derives an alpha mask from its own MRT0 alpha, then group coverage limits emitted samples before late merge. This is a candidate; group mapping and per-invocation alpha behavior are not PS4-verified. |
| Add CPU tests for centroid priority/masks, sample output and transactional failure | `045098b` | Tests authored; not executed in this session. |
| Compare CPU and Vulkan fragment replay with full-rate and centroid inputs | `ba00df2` | Differential cases authored; CI results deferred. |
| Honor SPI_BARYC_CNTL remapping and floating position location | `1fa4bec` | Renderer and input provider updated; upper-left X/Y supported. |
| Test per-sample and upper-left coordinates | `6dc5c77` | CPU regression authored; execution pending. |

For PS4 Base and Neo capture 2/4/8x equal-sample draws with all AA/DB/SPI register values,
per-pixel sample positions, priority, mask ordering, I/J and X/Y/Z/W inputs, lane/quad/wave IDs,
helper and EXEC masks, derivatives and output samples. Vary partial/full coverage, sample masks,
center/centroid remapping, sample-rate mode, clipping, and the four pixel parities. Resolve the
full-coverage centroid, helper position, W convention, and intermediate iteration/coverage map
before broadening strict admission. Compare these traces and costs on GTX 1660 Ti. No hardware
captures or actual game regression were available in this session. Build and CI confirmation
remain deferred by user request; these commits are implemented candidates, not verified support.

## Alpha coverage, point/line replay and EQAA reference model (2026-12-06)

| Change | Commit | Evidence |
| --- | --- | --- |
| Apply alpha coverage at the ordered sample event | `e4167a5` | Endpoint path integrated; fractional values require a measured profile and otherwise fall back. |
| Alpha threshold/transaction tests | `5d90b4f` | Synthetic profile and attachment gating cases authored; not run. |
| Assemble points and lines | `d3cb19a` | Indexed/nonindexed point list, line list and line strip planner. |
| Restricted unit point/line replay | `e82b8a3` + pending follow-up | Opt-in direct VS path for subpixel points/lines, homogeneous line clipping before projection, and diagonal single-sample diamond coverage. Exact PS4 tie behavior remains unverified. |
| Point/line tests | `a827d20` | Assembly, coverage, interpolation, depth, rejection/rollback cases authored. |
| EQAA independent maps and transaction | `c2d39a9` | Explicit reference model, no unequal-sample renderer admission. |
| EQAA reference tests | `2346171` | Synthetic 8 coverage / 4 anchor / 4 fragment cases, resolve and conflict rollback; not run. |

All changes are implementation candidates; no full-build or CI result was checked on request.
Collect PS4 Base/Neo and GTX 1660 Ti samples for alpha thresholds, line/point endpoint and
subpixel rules, wave grouping and EQAA allocation/FMASK mapping as specified in the detailed
design. Unequal-sample production replay, arbitrary line/point coverage and measured alpha
thresholds are still unfinished. The normal renderer is unchanged outside the explicit opt-in.

## Additional color formats, dual-source blending and scalar ALU

| Change | Commit | Evidence |
| --- | --- | --- |
| Add UNORM16, FLOAT16, RGB10A2 UNORM, SNORM8 and SNORM16 to CPU/GPU merger | `1d1708f` | Component masks, deterministic binary16 conversion and merger ABI 2. |
| Connect resident single-sample color transfer | `8404f8d` | Raw U16 and packed 10:10:10:2 staging and format admission. |
| Connect dual-source blending and blend bypass | `8f2dfeb` | MRT1 becomes source 1; other bound targets rejected. |
| Decode compressed UNORM16/SNORM16 exports | `565216a` | Reuses existing packed EXP transport without new IR opcodes. |
| Color quantization, packed exports and blend tests | `b38d1f4` | Exhaustive finite binary16 and normalized roundtrips, CPU/Vulkan differential test authored. |
| Implement scalar abs/absdiff, 32-bit bit clear/set and V_NOP | `df29a5e` | GCN compiler, CPU executor, Vulkan serial/cooperative shader and raw instruction tests; Wave ABI 52. |

Capture PS4 Base/Neo raw attachment data and shader exports for each newly admitted format,
partial writes, negative SNORM endpoint, binary16 ties and exceptional values, dual-source
factors, and blend bypass. Compare post-blend rounding and packed fields on GTX 1660 Ti.
The GCN scalar candidates follow the existing native translator's wrapping subtraction,
absolute-value and SCC conventions; PS4 boundary behavior remains to be verified.
No full build, CI execution result, actual GPU validation or game regression was checked
in this implementation phase, as requested. Additional MSAA formats, integer exports,
compression/fast clear, unsupported scalar and vector opcodes, and normal routing remain open.

## Additional scalar and software FP64 execution (2026-12-06)

| Change | Commit | Evidence |
| --- | --- | --- |
| S_MULK_I32, signed first-bit scans, 64-bit bit set/clear | `7363a44` | Compiler, CPU/Vulkan pair execution, ABI 53. |
| V_CMP and V_CMPX F64, 16 predicates each | `0463d33` | Register pairs, quiet relation bits and explicit FP64 mode, cache key, ABI 54. |
| Raw decode and Vulkan scalar/compare tests | `b9cf26a` | Authored, not executed. |
| Finite binary64 add, multiply, integral rounding | `cf3c53b` | Software 32-bit limbs in GLSL, full product and explicit rounding, ABI 55. |

Raw decode tests, numerical CPU reference cases (random finite and all sixteen mode settings),
and Vulkan differential arithmetic cases are included. Build and CI execution confirmation,
PS4 Base/Neo traces, GTX 1660 Ti and actual-game validation remain deferred. The existing IR
opcode set is unchanged. FP64 FMA/div/sqrt/reciprocal, width conversion, nonfinite arithmetic,
modifiers, DPP/SDWA and dynamic resource/memory semantics are not complete.

## Software FP64, lane modifiers and dynamic register operations (2026-12-06)

| Change | Commit | Evidence |
| --- | --- | --- |
| FP64/I32/U32/FP32 conversions | `19f89bc` | Explicit input/output modes and finite-only execution. |
| Finite binary64 fused multiply-add | `308725d` | 106-bit product, limb alignment, cancellation and one rounding. |
| DPP cross-lane ALU | `f47e5d4` | Selected flag-free operations, row/bank masks and source snapshot. |
| SDWA integer ALU | `3c35d27` | Selected flag-free integer operations, extraction, extension and destination preservation. |
| Binary64 RCP and ordinary-range division sequence | `4862be9` | Software quotient, fused scaling and restricted scale/fixup admission; not certified as hardware-exact. |
| FP64 and modifier tests | `d65b934` | Independent numerical oracle and raw decode / Vulkan differential cases authored. |
| Wide inline constants and FP64 sign modifiers | `377ab30` | Explicit operand token and raw bits. |
| Wide integer compare, shift and multiply-add | `6bb0459` | Signed/unsigned predicate masks, masked shifts, carry/overflow. |
| Bounded M0-relative register moves | `f3e1f2a` | Seven scalar/vector opcodes, preflight checks and no writes on rejection. |
| Wide integer and M0 regression tests | `da1b7ba` | Raw decode, lane 31/32/63 and rejection coverage. |
| FP32/FP64 classification | `6f43476` | Raw ten-class masks including NaNs, denormals and signed zeros. |

Virtual wave ABI 64. These are reference-path implementation candidates, not a full
production graphics/compute compatibility claim. The existing typed IR opcode set is
unchanged. Full builds, CI execution, differential results, GTX 1660 Ti execution and
PS4 Base/Neo captures remain deferred by request. RCP approximation, division
scale/fixup outside the admitted range, nonfinite arithmetic and conversion behavior,
square root and other FP64 operations, flag-writing DPP/SDWA and FI, arbitrary
wide literals, allocation-specific relative register boundaries, dynamic resource
descriptors and memory operations, normal routing and real-game validation remain
open. See the detailed design for the capture requirements.

## Binary64 square root candidate

ABI 65 adds `V_SQRT_F64` to the CPU and both Vulkan reference execution modes.
The integer square root retains guard, round and sticky bits and applies the
selected FP64 rounding and denorm modes. The ordinary no-trap candidate
preserves signed zero, returns positive infinity unchanged, quiets NaN inputs
while preserving sign/payload, and returns canonical quiet NaN for negative
finite values and negative infinity. It computes nonnegative finite inputs with
the integer square-root algorithm. The GCN instruction is an
[approximation](https://github-wiki-see.page/m/CLRX/CLRX-mirror/wiki/GcnInstrsVop1#v_sqrt_f64),
so PS4 comparison is still needed for approximation error, NaN payloads,
rounding modes, and exception-enabled execution.

## Allocation bounds for relative moves

ABI 66 carries the stage's ordinary-register limit in each relative move
compiled for Vulkan replay. The limit comes from the guest program's register
allocation and participates in the virtual compute cache key. Scalar moves
exclude the two allocation-relative VCC aliases. Out-of-allocation addresses
reject before any writes. Diagnostic programs can still use the full register
file. PS4 behavior for invalid offsets and special-register aliases remains open.

## Integer 64-bit buffer atomics

ABI 67 adds the integer MUBUF atomic X2 forms to virtual compute. Each operation
updates an aligned 64-bit location in the private buffer snapshot. Compare-and-swap
uses the second VGPR pair as its comparator, and GLC returns the original value to
the first pair. CPU execution and both Vulkan variants use the same operand layout
and atomic operation as the existing 64-bit LDS path. The Vulkan dispatcher
serializes access to this backing across waves and workgroups before committing
results through the buffer cache. Floating-point atomics and unsupported descriptors
retain the existing rejection behavior.

## Binary64 signed infinity handling

ABI 68 admits a signed infinity result or input where the operation determines
the result bits: addition, multiplication, fused multiply-add, integral rounding,
reciprocal of zero or infinity, and FP32/FP64 width conversion. CPU and both Vulkan
modes admit the same operands and reject before updating any lane when an input is
NaN or the operation would produce NaN. Division scale/fixup, FP64-to-integer
infinity conversion and NaN payload/exception handling retain their existing gates.

## Compute dispatch selection

Direct and indirect compute dispatches can select virtual Wave64 on smaller
subgroups when the admitted shader uses GCN's low or high masked bit count.
Descriptor validation and private writeback apply to these dispatches. The
automatic selector keeps FP64 reciprocal/rsqrt and square root on the virtual
bit-precise path; negative and exceptional inputs retain the virtual rejection
boundary.

The differential runner exercises standalone wave, stage, and integrated
graphics cases with each Vulkan kernel. The experimental renderer uses the
serial graphics kernel.

### Native Wave64 and binary64 admission

After dead-code removal, a Compute shader on a host without effective
Wave64 must have lowered its guest wave operations before SPIR-V emission.
Graphics also rejects remaining explicit lane reads, writes and shuffles
requiring guest wave numbering on that host, including mask counts already
converted to the physical subgroup less-than mask. Internal graphics ballots
and quad operations still require stage-specific equivalence work.

By default, a live binary64 instruction requires host binary64 support
for native execution. The existing opt-in fast shader math setting can
still select the legacy binary32 approximation. The regular Compute
paths can try the admitted virtual program after native compilation
declines. A program already attempted before native compilation does
not run twice. Restrictions on guest reciprocal and square-root
approximations and exceptional operands still apply.

## Raw buffer addressing

ABI 69 carries the MUBUF scalar byte offset from an inline constant, SGPR or M0.
The admitted raw buffer loads, stores and integer atomics support combined index
and vector offset, as well as an address with no vector operand. Both executors
check the record and the final byte address before applying any lane effects.
The normal dispatch keeps its snapshot and writeback rules. Unaligned accesses,
record crossings, out-of-snapshot accesses and ADDR64 still require fallback.
See [Sea Islands buffer addressing, section 8.1.5](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=66).

## Native 64-bit buffer atomics

The typed SSA path now lifts all 13 integer MUBUF X2 atomics. Compare-and-swap
reads the compare operand from the second VGPR pair, and GLC writes the old
value into both destination VGPRs. Exchange has a U64 IR operation and U64
SPIR-V pointer, with resource tracking, side-effect retention and the same
Vulkan atomic capability requirement as the other U64 operations.
On a host that can supply Wave64 without buffer Int64 atomics, an admitted X2
dispatch can use virtual execution when its descriptors and effects meet the
existing private snapshot contract.

## Scalar reads by guest address

ABI 70 admits the five `S_LOAD_DWORD*` widths in virtual Compute with
an immediate dword offset or an SGPR byte offset. CPU, serial Vulkan, and
cooperative Vulkan resolve the address against the same immutable buffer
snapshot. The lookup reuses the merged backing for read-only aliases, and
refuses unknown ranges or ranges touched by dispatch writes.
ABI 72 discovers pointer chains in the invocation-independent scalar prologue
and admits derived buffer and image descriptors in Compute and experimental
Draw. The executors replay against the captured constant ranges and validate
the actual descriptor words on use. Discovery also supports forward scalar
branches and read-only `S_BUFFER_LOAD_DWORD*` from linear descriptor tables.
Descriptors that depend on invocation inputs or unresolved control flow
still require fallback.

## Whole-quad mask instructions

ABI 73 executes `S_WQM_B32` in both wave kernels, including VCC and EXEC
halves, and reuses the same nibble expansion for `S_WQM_B64`.
The typed SSA path expands masks and sets SCC for register results.
On subgroup sizes below Wave64, a wave-dependent WQM operation can select
virtual Compute under the existing dispatch admission rules. Graphics stage
helper admission and native EXEC transitions still require guest coverage
and side-effect contracts.

## Finite binary16 arithmetic

ABI 74 adds virtual VOP2 add, subtract, multiply, minimum, and maximum for
defined register operands. Both kernels use the stage's FP16/FP64 mode bits
and round the binary16 result directly with integer significands. The
destination keeps its upper half under the existing VOP2 register contract.
Nonfinite operands, output modifiers, DPP, and SDWA on these operations
still require fallback.

ABI 84 adds `V_SUBREV_F16` to the virtual subset using the same rounding and
destination preservation as subtraction. The native translator also
handles the decoded instruction with the input order reversed.

## Fragment LDS within a wave

ABI 75 admits lane-private `DS_READ_B32` and `DS_WRITE_B32` in the
experimental Draw path for fragment shaders with an extra LDS allocation and
zero interpolants. The CPU and Vulkan kernels use the allocation and defined
M0 bounds and preserve one owner per written dword across execution steps.
Reads must have a preceding write from the same logical lane. Aliases
between lanes, barriers, other data-share widths, and access to interpolation
storage require fallback.
See [CIK pixel-shader resource registers](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/programmer-references/CIK_3D_registers_v2.pdf#page=180)
and [Sea Islands LDS indexed accesses](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=93).

ABI 82 also admits aligned `DS_READ_B64` and `DS_WRITE_B64` in this
fragment profile. Both dwords must pass the same M0, allocation and owner
checks before writes are published.

ABI 87 extends this profile to byte, halfword, aligned B96 and B128, and
dual-address transfers. Each written dword has one owner and four defined-byte
bits. Partial stores from the same lane can produce a full word. Reads require
the requested bytes to be defined by that lane. A transfer that overlaps
another lane's dword fails even if it uses different bytes. Atomics, barriers
and accesses to interpolation storage still require fallback.

ABI 76 applies the guest's M0 bound to normal virtual Compute dispatches as
well. The CPU, sequential Vulkan, and cooperative Vulkan paths check all
active LDS byte spans against the allocation and the low 16 bits of M0.
`0xffffffff` uses the full allocation. An undefined M0 or a span outside the
admitted range fails before the instruction publishes writes. Reference
workgroups can continue to use allocation-only bounds for diagnostics.

## DPP and SDWA in Compute dispatches

ABI 77 supports SDWA on the four existing virtual FP32 modifier operations
when all selections are full dwords. The execution kernels apply ABS before
NEG and retain the stage's rounding and denormal mode. All active lanes
must have defined finite inputs before any destination writes. Admitted
Compute shaders containing DPP or SDWA can select the virtual path through
the normal Dispatch and DispatchIndirect entry points.

Native Draw and Dispatch also lower SDWA for register-based `V_MOV_B32`,
`V_NOT_B32`, `V_BFREV_B32`, `V_AND_B32`, `V_OR_B32`, `V_XOR_B32`,
32-bit shifts in either operand order, signed and unsigned minimum and
maximum, first-set-bit searches, population count plus addend, bit mask
construction and signed/unsigned 24-bit multiplication. Native SDWA also
lowers VCC-select and masked bit counts, with the latter using the normal
guest lane lowering rules. The additional
integer forms have native SPIR-V execution test cases. The typed IR extracts the source fields, masks the shift
count to five bits and implements PAD, SEXT and PRESERVE
for the destination with ordinary integer operations. These operations
are lane-local and execute in the original graphics stage without a
subgroup-size requirement.

Native DPP admits an unmodified `V_MOV_B32` with identity quad selection
and full row and bank masks. This form reads the current lane and has
no host subgroup requirement. Other DPP and unlowered SDWA are rejected
before ordinary vector translation. Rejected translation logs the shader, guest PC and opcode and
returns before SPIR-V emission or pipeline insertion. The regular dispatch
entry points can also try admitted virtual execution after native Wave64
compilation declines. Graphics replay still uses its existing admission and
opt-in. A frontend regression test covers the modifier rejection.

## Wide workgroup LDS transfers

ABI 78 decodes `DS_READ_B96`, `DS_READ_B128`, `DS_WRITE_B96` and
`DS_WRITE_B128` and runs them through the virtual LDS transaction path.
The admitted span starts at a 16-byte-aligned byte address and must fit
both the workgroup allocation and M0. The executors check every active
lane and all bytes before writing LDS or destination VGPRs. ABI 87 adds
these widths to the lane-private fragment profile. Native Compute now has a
restricted typed-IR lowering for all four forms: the pre-SSA CFG must prove a
nonwrapping address over local invocation coordinates and a constant M0. The full span must fit the known allocation and 16-byte alignment.
Multi-invocation stores additionally require disjoint spans across the
workgroup. The translator rejects unproven addresses, graphics, GDS and
out-of-allocation VGPR tuples. Scalar register copies may establish M0.
The CFG proof merges equal incoming facts and revisits loop headers until
facts stabilize. The admission tests cover conditional joins and loop
backedges with both invariant and differing M0 values. The proof also
evaluates bounded exact tables for selected nonlinear expressions. The
CPU admission tests accept an XOR lane permutation and reject overlapping
AND/OR patterns. Loop-variant or unresolved addresses remain outside admission. Native Vulkan
round-trip tests are authored.
See [Sea Islands LDS indexed access instructions](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=93).

## Native narrow LDS transfers

Native Compute lowers `DS_WRITE_B8`, `DS_READ_I8`, `DS_READ_U8` and
`DS_READ_I16` using U32 shared memory and bitfield operations. Admission
requires a proven aligned address and M0, and a complete backing dword
within the guest allocation and bound. On profiles without explicit
workgroup memory layout, `DS_WRITE_B16` and `DS_READ_U16` also use this
validated path. Single-invocation workgroups can
use normal U32 loads and stores. Multiple invocations can use packed U32
atomics when each written byte is private to a single invocation across
all LDS sites and all LDS accesses participate. Multi-invocation
round-trip execution on a Vulkan device and mixed LDS access still need
verification and implementation respectively.

## GDS reads in Compute

ABI 79 admits the GDS form of `DS_READ_B32` in normal virtual Compute.
The renderer copies the GPU-visible GDS buffer into a dedicated snapshot
before any replay workgroup reads it. M0 supplies the byte base and size
of the accessible range. Both wave kernels reject undefined, misaligned
or out-of-range operands before writing any active lane's destination.
ABI 83 adds `DS_WRITE_B32` for a Compute dispatch consisting of one
workgroup with at most one Wave64. Both kernels reject conflicting lane
writes, and the renderer copies the private GDS result back after the
dispatch succeeds. The PM4 host read invalidates noncoherent mapped data
after submission completes. ABI 85 adds multiple waves in a single
workgroup when barriers drain LGKM operations for every wave. The private
snapshot rejects cross-wave read/write and write/write conflicts between
barriers. GDS atomics, queue operations, cross-workgroup stores and
Graphics accesses still require fallback.
See [Sea Islands M0 encoding](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=31).

## FP64 minimum and maximum

ABI 80 adds virtual `V_MIN_F64` and `V_MAX_F64` for normal finite
values, signed zeros and infinities. The CPU and Vulkan use integer
ordering and return the selected operand's bits. For mixed signed
zeros, minimum returns negative zero and maximum returns positive zero.
NaN and subnormal operands fall back pending PS4 mode and payload checks.
See [AMD's VOP3 minimum and maximum rules](https://docs.amd.com/api/khub/documents/7wRUzLpZ~JcaXrupC32ZVA/content#page=179).

## Dual-address LDS stores

ABI 81 uses only DATA0 when the two offsets of an LDS `DS_WRITE2` or
`DS_WRITE2ST64` store are equal. The native IR emits one write and both
virtual kernels check only the first data tuple for the lane. Distinct
offsets still use both data tuples.
See [Sea Islands LDS indexed access instructions](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=93).

## Read-only array texture views

Experimental Draw can snapshot a 2D-array view that starts at layer zero
and ends before the backing's last layer. The renderer validates the full
backing and copies only the visible layer count at each mip. The canonical
snapshot exposes that view count to both wave kernels. A nonzero base layer,
base mip, or resource minimum LOD on a partial view still requires fallback.
See [CIK image resource view fields](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/programmer-references/CIK_3D_registers_v2.pdf#page=166).

## Virtual atomic ordering in the full Vulkan kernel

Virtual buffer atomics carry the old value in guest lane order and publish
one final value per address. The cooperative LDS kernel uses the same rule.
The serial LDS kernel also accumulates each address in a register before
publishing it. The software Vulkan differential reproduced an incorrect
64-bit bounded decrement with intermediate LDS stores. Both kernels passed
1,533 full-state comparisons after the change.
The buffer atomic instruction dispatch has a separate control-flow path
because the full Vulkan kernel previously produced incorrect XOR and bounded
increment/decrement results on Mesa 25.2.8 with LLVM 20. The discrepancy
appeared only when testing the full kernel.

## Sampled images in cooperative draw replay

The Vulkan interpreter dispatches image reads and sampling through a
dedicated handler. On Mesa 25.2.8 with LLVM 20, the previous opcode switch
rejected a covered fragment wave with valid bilinear sampling operands.
The differential workflow now runs the texture-backed draw cases directly
on each kernel.

## Signed FP64 division fixup results

ABI 71 extends `V_DIV_FIXUP_F64` to the documented signed zero and infinity
results. Denominator-zero and denominator-infinity results use S0 XOR S1 for
the sign; numerator-infinity and numerator-zero results use S1 XOR S2. Finite
nonzero inputs retain the S0 candidate and its sign, including subnormal
inputs after MODE flush. A NaN candidate is repaired by the virtual integer
divider. Input NaNs are quieted with denominator-first selection, except that
a signaling numerator NaN takes priority; invalid zero/zero and infinity/
infinity pairs produce the canonical negative quiet NaN. These exception
priorities and payloads are public-GCN candidates, not PS4-verified.


## December 7 implementation batch (verification pending)

- Wave ABI 120: FP64 source sign modifiers and result scaling/clamp;
  independent packed 16-bit integer ALU; ordinary FP32 division sequence;
  reciprocal and square-root numerical candidates; scalar conditional moves;
  signed/unsigned halfword comparisons; legacy FP32 multiply, multiply-add,
  min and max; high 24-bit multiplication; and packed unsigned SAD.
- Fragment merger ABI 3: preserve raw signed and unsigned integer color
  exports through replay, component selection, packing, CPU and Vulkan
  merging, and attachment copies. Packed signed/unsigned 16-bit exports
  are interpreted as integers, never as binary32 values.
- Integer attachment blending and out-of-range narrow integer exports are
  not admitted. EQAA integer averaging is rejected.
- FP32 reciprocal and sqrt candidates are not certified guest approximations.
  DIV_SCALE and DIV_FMAS now use the public GCN exponent thresholds and fused
  final-result scaling; DIV_FMAS accepts exceptional inputs on the VCC-false
  unscaled path, while its VCC-true path requires normal finite inputs. Denormal
  and out-of-range scaled DIV_SCALE results remain rejected. This candidate has
  not been confirmed against PS4 captures or physical PS4 execution.
- Regression cases cover signed zero, finite arithmetic, FP64 modifiers,
  packed halves, active lanes on either side of lane 32, failure atomicity,
  and preservation of integer bit patterns that would represent NaNs if
  reinterpreted as floats.

The implementation and regression sources are committed. The compiler,
SPIR-V validation, CPU/Vulkan differential tests, opcode ledger regeneration,
GTX 1660 Ti execution and PS4 comparison have not been run for this batch.
The graphics admission remains experimental.


## Physical image aliasing (wave ABI 136; verification pending)

- Flat raw image views can share a private coherence domain across different
  component partitions and numeric formats, provided the texel byte size,
  physical image layout, cache image identity, tiling and allocation match.
  Actual components must retain identity selection. Selectors of absent
  components are not part of the physical identity.
- CPU and Vulkan reinterpret a texel through its exact little-endian bits.
  UNORM, UINT, SINT and raw 32-bit fields have complete physical codecs.
  SNORM, FP16 and packed narrow floats use conditional codecs: ambiguous
  SNORM minimum encodings and nonfinite narrow floats are not admitted.
- Instruction-level publication, dispatch validation, and cross-stage draw
  publication compare physical texels instead of comparing unlike canonical
  components. Read-only aliases gain no write permission.
- Store and atomic outputs are staged across the logical wave before any
  source, alias, or returning VGPR changes. A nonrepresentable result or
  stale target prevents the whole instruction from publishing.
- Mutable floating/normalized views may sample their actual identity-mapped
  components. Missing-channel sampling, arbitrary remapping, compressed
  aliases, incompatible tile layouts, depth and FMASK/EQAA metadata remain
  separate admission gates.
- Regression sources cover physical codecs, selector permutations, mixed
  image formats, overlapping mips/layers, cross-stage publication, point
  sampling and failure atomicity. Build, SPIR-V validation, differential
  execution and game verification are not claimed for this batch.

## December 8 virtual execution extensions (not yet verified)

- ABI 138: paired LDS exchanges for 32- and 64-bit elements, ordinary and
  stride-64 forms. Reject GDS and equal offsets pending guest-policy evidence.
- ABI 139: binary64 min/max atomics for LDS (including source-two forms), GDS
  snapshot access, and buffer atomics. The normal/zero/infinity candidate
  uses ordered-bit keys in CPU and Vulkan; NaNs and denormals are rejected.
  Native FP32 LDS min/max now distinguishes the returning/non-returning forms.
- ABI 140: twenty sample/gather shader-LOD-clamp encodings, including bias,
  explicit derivatives, PCF and packed offsets. Clamp follows coordinates.
  The minimum-LOD candidate is based on LLVM/Mesa lowering (Mesa
  `ac_llvm_build.c`, `a->min_lod`, and LLVM AMDGPU
  `llvm.amdgcn.image.sample.dim.indexed.sample.ll`); the Sea Islands
  ISA suffix table describes an upper clamp. Hardware confirmation is
  required before claiming exact PS4 behavior. Nonnegative clamp values
  within the sampler's maximum are admitted; coarse-derivative encodings
  remain separate.
- No build, SPIR-V validation, differential execution or game testing
  has been performed for these changes.

## December 11 graphics memory-order admission (wave ABI 160; verification pending)

- ABI 158 classifies non-returning integer GDS atomics by reduction family
  and operand width. Modular add/sub share one family. The draw ownership
  ledger permits same-address cross-group reductions only with matching
  certificates; ordinary stores, returning atomics, mixed widths and
  incompatible operations keep conservative ownership. A single shader
  stage no longer bypasses this admission.
- ABI 159 adds an invocation-private physical buffer access trace, including
  scalar-buffer reads, ordinary and formatted vector transfers, subword
  accesses and atomics. The renderer validates all accesses to writable
  physical dwords before publication. Disjoint accesses, read/read and
  matching non-returning integer reductions are admitted. Scratch stages
  carry the trace to canonical publication without granting extra access.
- ABI 160 adds image records to the same trace. Raw accesses identify an
  actual view-relative texel; sampled reads conservatively identify the
  whole view. Resource-info and LOD queries do not read image contents.
  Exact snapshots and overlapping physical mip/layer/format aliases share
  hazard history. Image atomic operations remain exclusive. Converted
  sampled resources still rely on isolation at capture. Identity-selected,
  non-aliased fixed-format and raw32 partial stores record selected canonical channel words;
  channel-disjoint writes may share one texel while partial stores through
  aliases or unsupported codecs retain whole-texel exclusive tracking.
- Each invocation has a bounded 4096-record trace. Exhaustion fails closed.
  Buffer history tracks complete dwords; image history tracks complete
  texels for ordinary accesses and selected channel words for the admitted
  typed partial stores. It does not establish ordering among
  multiple logical waves within a single workgroup, guest invocation
  topology, arbitrary cross-group synchronization, or hardware scheduling.
- The graphics replay remains experimental and order-sensitive overlaps
  are rejected, rather than executed under invented PS4 ordering.
  No build, shader compiler/SPIR-V validation, CPU/Vulkan differential
  execution, game test or hardware comparison has been run for this batch.

## Sampled image footprints (wave ABI 161–162; verification pending)

- Instrument actual point, linear, gather, PCF, volume, mip interpolation,
  and seamless cube texel fetches instead of recording a complete view.
  Resource-info and LOD queries do not fetch texels. Border constants do
  not create a memory access.
- Per-instruction staging deduplicates component accesses for each lane;
  sorting and coalescing across Wave64 encodes adjacent texels as a
  single bounded read-range record. CPU and Vulkan produce the same
  canonical order by construction; runtime differential testing remains
  required. The renderer expands the range only as needed when comparing
  physical aliases. Raw stores and atomics retain exclusive single-texel
  records.
- A footprint overflow or insufficient invocation trace capacity is
  rejected before recording any partial result or modifying destination
  registers. The 4096-record invocation bound and experimental admission
  policy are unchanged.
- Added source regression cases for filtering, mip selection, array and
  volume reads, seamless cube corners, border constants, range merging,
  invalid ranges, cross-wave conflicts and trace exhaustion.
- No build, SPIR-V validation, differential execution or PS4 comparison
  has been performed for this batch.

## Immutable read trace policy (wave ABI 163; verification pending)

- The adapter seals a 128-bit skip-read policy only after registering all
  draw and indirect-record snapshots. Physical writable-buffer intervals
  and raw-image subresource aliases determine which reads must be traced.
  Converted image snapshots may be skipped only under the existing
  capture-isolation contract.
- The policy is carried through CPU and Vulkan resource bindings, copied
  into stage scratch snapshots, and verified unchanged before publication.
  It never suppresses stores or atomics. Trace exhaustion still rejects
  mutable accesses; proven immutable reads do not consume entries.
- Added regression sources for scalar/vector reads, full trace capacity,
  write non-suppression, sampled reads, immutable policy preservation and
  scratch publication. Compilation and execution remain deferred.

## R32 image atomic admission (wave ABI 164; verification pending)

- Image hazard history now records a width-qualified integer reduction
  family instead of a binary read/write flag. Identity-selected R32 UINT
  and SINT fields can share a matching non-returning reduction across
  independently replayed graphics groups. Modular ADD/SUB commute.
- Returning operations, incompatible functions, ordinary stores,
  read/write mixtures and unproved image representations remain
  exclusive. Physical alias projection downgrades a reduction to exclusive
  when its target view does not preserve the same R32 atomic field.
- Added differential regression sources for image atomics and host-side
  checks for signed/unsigned raw aliases and packed-format rejection.
  This is an admission extension, not an implementation of guest
  inter-wave scheduling. Build and hardware validation remain deferred.

## Graphics arbitration and byte footprints (wave ABI 165; verification pending)

- Trace-enabled graphics buffer and image atomics, and tracked draw GDS
  atomics, reject overlapping lanes without a commutative reduction
  certificate. This avoids claiming guest lane arbitration from the
  interpreter's deterministic lane-number order. Standalone compute
  and legacy reference snapshots retain their existing behavior.
- Buffer history uses four independent byte access classes per dword.
  Disjoint subword stores and reads may share a snapshot word across
  replay groups; atomic reduction certificates must cover a complete,
  naturally aligned 32- or 64-bit operand.
- Before canonical publication, compare changed bytes and image texels
  against the recorded write footprint, including projected aliases.
  A missing or read-only record cannot authorize a write. Reject the
  invocation before committing either its hazard history or peer data.
- Added regression sources for lane 31/32 collisions, independent byte
  writes, atomic width and alignment, and unrecorded output changes.
  Build and differential execution have not been performed. Guest
  ordering of noncommutative accesses remains unverified.

## Graphics stage scheduling and explicit synchronization (wave ABI 166–171)

- Normal virtual graphics now schedules the admitted stage chain: independent
  VS waves, LS/HS patch cohorts, TES replay, private GS streams, and deferred
  FS participants. Resumable checkpoints retain logical Wave64 state, LDS
  definedness, stage-private ring/factor storage, and output order until the
  complete stage succeeds. Host subgroup size is therefore an execution
  detail of the Vulkan reference kernel, not the guest wave width.
- Explicit `SynchronizedStageContract` participant sets use one shared
  `DrawSynchronizedBatch` backing. The contract carries the supplied GWS
  partition, wave-lane counts, GDS snapshot, memory fences, and optional
  allocation domain. `GwsPartitionAllocator` leases remain held through
  every checkpoint slice and release on success, budget failure, resource
  fault, or validation failure.
- Cross-stage VMEM, image, GDS, and trace publications are journaled and
  validated before writeback. Canonical writable LS/HS aliases, exact image
  aliases, returning atomics, byte footprints, and nested draw rollback are
  admitted only with explicit certificates. Unproved ordering remains a
  rejection rather than a host-lane-order approximation.
- Renderer integration keeps virtual graphics experimental and
  capability-gated. Ordinary Graphics GWS is not inferred from raster order
  or M0; the renderer rejects a GWS shader unless an explicit
  certified/experimental contract is supplied. The virtual Graphics queue
  and ASC dispatches import/export one persistent ledger indexed by physical
  GWS resource ID. Sequential queues assigned overlapping IDs therefore see
  the same semaphore/counter values; the renderer serializes these virtual
  executions while taking snapshots and commits. Queue reset clears an ID
  only after its last recorded owner resets. This is an inferred virtual
  compatibility model, not evidence of PS4 allocation epochs or exact
  visibility. Concurrent cross-queue pending waits, producer progress while
  a consumer is suspended, versioned allocation leases, and VMID/context
  identity remain unimplemented.
- Regression sources cover independent stage scheduling, synchronized vertex,
  tessellation, geometry and fragment participants, GDS/GWS lease lifetime,
  writable VMEM rollback, image aliases, and rejected topology. The focused
  CPU graphics test passes locally; full Vulkan/SPIR-V, GTX 1660 Ti, PS4, and
  game-regression validation remain pending.

The implementation is present through `61a70be9` plus the subsequent Virtual Wave
ABI 181 `S_CBRANCH_I_FORK`/`S_CBRANCH_G_FORK`/`S_CBRANCH_JOIN` branch-stack and runtime
floating-point MODE changes (`S_SENDMSGHALT`,
`S_SETKILL`, `S_SETVSKIP`, `S_SETHALT`, `V_MBCNT`, legacy FP32 exp/log, scalar
profiling no-ops, `V_TRIG_PREOP_F64`, and `DS_CONDXCHG32_RTN_B64` remain included).
This section records the code and admission boundaries; it does not claim
physical Wave64 scheduling, GWS register semantics, or guest topology
equivalence.

## Fragment GWS eligibility mask (virtual wave ABI 184)

- Fragment replay marks its wave state for the FS-only GWS rule. CPU and Vulkan
  reference execution select synchronization effects from `EXEC & export_lanes`;
  other stages retain the existing helper-lane rejection and Compute behavior.
- GWS wait records now carry the eligible 64-bit lane mask alongside mode,
  resource, generation/ticket, and PC. A resumed wait with a changed mask is
  rejected; empty eligible masks retire without changing GWS state. The serialized
  ABI and kernel version advance together.
- FragmentLanePrivate LDS stays in each fragment participant checkpoint and may
  coexist with GWS. The prior renderer, batch validator, CPU executor and Vulkan
  kernel blanket rejection was removed; lane-private `S_BARRIER` remains rejected.
- This implements the declared compatibility model. No build, SPIR-V validation,
  CPU/Vulkan differential run, physical PS4 check, or game run was performed.

## Unequal depth-anchor staging candidate (`2e76fd25`)

- The virtual Graphics draw now keeps logical raster coverage at the AA coverage count while
  staging depth and stencil with the physical `DB_EQAA.MAX_ANCHOR_SAMPLES` count. Coverage IDs
  map to the nearest of the first A sample positions for the pixel's sample-location parity;
  equal distances select the lower anchor ID.
- Depth/stencil readback expands physical values to every logical coverage sample that shares an
  anchor. Writeback compacts them only when all aliased logical values agree; conflicting depth or
  stencil results abort before guest attachment writes. Ordered late-Z events update one sample
  at a time and propagate the result to all aliases before the next event tests depth/stencil. A
  one-anchor plane uses image-copy staging, while 2/4/8-anchor planes use the existing multisample
  transfer kernels.
- Color planes with raw FMASK, including equal and unequal fragment counts, import the map, stage
  physical slots, expand logical coverage, compact resulting color classes with the candidate
  allocator, and retile the metadata through `TileManager::TileBuffer`. 1D-thin and 2D-thin FMASK
  layouts are admitted; undefined map codes, other tiling, compression, CMASK and DCC remain
  rejected. Synthetic map/anchor assertions are in
  `fragment_merger_test.cpp`; no test, build, SPIR-V check, GPU comparison, PS4 capture, or game run
  was performed.

## SPIR-V coherent atomic compare-exchange orders

The coherent buffer and storage-image atomic paths use AcquireRelease semantics for a successful
read-modify-write. Compare-exchange failure paths and the initial loads in retry loops now use
Acquire semantics, retaining the CrossWorkgroup memory domain while omitting Release, which is
invalid for `OpAtomicLoad` and the unequal semantics operand of
`OpAtomicCompareExchange`. Relaxed atomics keep Relaxed semantics. This covers direct buffer/image
compare-exchange and the CAS loops used by bounded, reverse-subtract, masked, and floating-point
atomics. No build or SPIR-V validation was run for this change.

## MODE-aware FP32/FP64 DIV_FIXUP candidate

- Virtual CPU and GLSL execution apply MODE input flush to all three operands, select and quiet source NaNs in denominator-then-numerator order, except that a signaling NaN numerator takes priority, and handle the zero/infinity cases.
- Finite nonzero operands keep the preceding DIV_FMAS result, including its sign. If that candidate is NaN, the virtual integer divider computes the ratio. MODE output flush is applied to the result.
- Subnormal operands follow the explicit MODE profile instead of failing solely because they are subnormal. This is a source-derived candidate; no build, test, SPIR-V validation, PS4 comparison, or game run was performed.

## MODE-aware FP32/FP64 DIV_SCALE candidate

- CPU and GLSL paths flush the operands before classification, quiet a NaN `S0`, and pass `S0` through with a clear flag when the scale evaluator has no finite nonzero denominator/numerator pair.
- Effective exponents are derived after normalization so retained subnormal operands use their leading-bit exponent. The scale flag now reflects an actual nonzero shift, independent of the exponent-delta predicate.
- Scaling retains rounded overflow/underflow results under MODE. This is a source-derived candidate; no build, test, SPIR-V validation, PS4 comparison, or game run was performed.

## Queue-local GWS assignment capture and shared values

- Graphics and ASC `WRITE_DATA` record the known GFX7 GDS switch register window `0x3300..0x333f`: GDS base/size, GWS assignment, and OA mask. Reserved bits are rejected. Virtual GWS preflight decodes `GWS_VMIDn` as `base=raw&0x3f`, `count=(raw>>16)&0x7f` and uses a single valid assignment as the physical partition.
- GDS base/size are carried as byte base/limit in the raw resource descriptor, using the candidate that the guest registers count dwords. The last VMID index observed in the queue's GFX7 switch-register writes selects the GDS/GWS assignment; M0 base/size must fit inside the selected GDS range. Incomplete, zero-sized, physically out-of-range allocations and shader accesses outside the selected range reject before publication. OA values are capture-only.
- The virtual renderer now stores GWS semaphore/counter values once per physical resource ID, so completed Graphics and ASC submissions with overlapping decoded assignments share state. Each queue records which physical IDs it has touched; resetting one queue preserves IDs still referenced by another and clears IDs after their last owner resets. Virtual GWS execution is serialized while this ledger is imported and committed. This supports sequential producer/consumer submissions only. It does not resume a blocked consumer while advancing another queue, establish signal generations, or model simultaneous hardware queue progress; those cases still reject.
- Out-of-range or zero-count GWS allocations fail admission. The environment-selected partition remains the fallback when no GWS assignment register was written. If a shader is classified as requiring virtual Wave64 execution and virtual resource admission fails, direct and indirect Compute now skip the native dispatch and emit an error instead of silently running with subgroup-32 semantics.
- No build, test, PS4/GPU comparison, or game run was performed.
