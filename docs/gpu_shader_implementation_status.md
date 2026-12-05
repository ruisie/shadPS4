# GPU shader implementation status

Updated 2026-12-05 on `refactor/gpu-shader-architecture`.

## Opcode inventory

- [GCN opcode audit](gpu_gcn_opcode_audit.csv) lists all 929 normalized opcode declarations, including encoding aliases. Of these, 921 have a format-table row and 341 have an explicit case in `CompileVirtualProgram`. Counts are by declaration, so aliases with the same encoding and value count separately.
- The native and virtual columns record source cases. Each case still needs review for operand restrictions, modifiers, stage admission, and lowering. A blank native column leaves range and table dispatch for manual review. A blank decoder category identifies a declaration with no format row at its primary encoding. The test column records enum references and does not include tests written as raw instruction words.
- The [IR opcode audit](gpu_ir_opcode_audit.csv) and [IR operation contracts](gpu_ir_operation_contracts.csv) cover all 431 declared IR opcodes. Seven 64-bit buffer atomic operations added after the 424-opcode baseline now appear in both ledgers. This is declaration coverage. The pending guest-origin and execution checks remain open.
- Run `python3 scripts/audit_gpu_opcodes.py --check` to check the inventories against the current source. Run it without `--check` to regenerate the GCN CSV after a dispatch change.

## Implemented and tested on this branch

| Change | Commit | Evidence |
| --- | --- | --- |
| Lower stack use in the debug virtual-wave test | [433ccb0](https://github.com/ruisie/shadPS4/commit/433ccb03e17a3fa49b1ef705a48bdc47876811a3) | Clang 19 debug repro fails before the change with a 1 MiB stack and passes afterward with 89,568 checks. GCC debug also passes. |
| Apply the CI formatter output to nine shader and renderer files | [5ada836](https://github.com/ruisie/shadPS4/commit/5ada8361ad218137093391bff315852f3fa3cdd1) | Verified whitespace-only changes. The subsequent [format job](https://github.com/ruisie/shadPS4/actions/runs/47470468285/job/145517648324) passed. |
| Use a size accepted by sccache in the macOS build job | [44ad102](https://github.com/ruisie/shadPS4/commit/44ad1025f2913759cb79983d66255579022cc17a) | The [macOS job](https://github.com/ruisie/shadPS4/actions/runs/47470468285/job/145517695286) passed the previously failing cache step. |
| Add virtual `S_BREV_B32` plus native and virtual `S_BCNT0_I32_B32`, `S_BCNT0_I32_B64`, `S_FF0_I32_B32`, and `S_FF0_I32_B64` | [04c24f6](https://github.com/ruisie/shadPS4/commit/04c24f62cc92af2e1a80372f85ceda09dd135925) | Native translation unit passed GCC and Clang syntax checks. All 17 standalone GCN decoder/virtual compiler tests passed. Four Vulkan 1.1 SPIR-V modules passed validation. Serial and cooperative execution each passed 645 CPU/Vulkan full-state comparisons on lavapipe. ABI version 33. |

The zero-bit tests cover scalar execution with empty EXEC, SCC updates for counts, preservation for scans and reversal, an all-ones input, bit 63, and a destination aliased to a source register pair.

## Remaining implementation and verification

| Design requirement | Current implementation | Open work |
| --- | --- | --- |
| Guest opcode semantics and lowering | `frontend/translate`, `virtual_gcn_compiler.h`, `virtual_wave_executor.h`, `virtual_wave_reference.comp` | Extend scalar 64-bit operations and vector rounding, conversion, FP16/FP64 coverage. Audit modifiers, SDWA/DPP, valid encodings and native fallbacks from the per-instruction ledger. |
| Virtual texture sampling | `virtual_texture_decode.h`, `virtual_cube_texture.h`, `virtual_graphics_draw.h` | Verify cube derivative LOD and extend filter choice, gradients, gather, compare, address modes, views and swizzles. |
| Memory and synchronization | `virtual_workgroup_executor.h`, `virtual_compute_inputs.h`, `emit_spirv_atomic.cpp` | Extend dynamic SRT, address resolution, GDS, alias and ordering rules, workgroup communication, 64-bit atomic fallbacks and off-chip LDS. Check each atomic against its guest operand and result contract. |
| Graphics replay and wave construction | `tessellation_geometry.cpp`, `virtual_stage_replay.h`, `virtual_graphics_draw.h` | Compare patch traversal, reuse, CU/wave assignment and lane packing with PS4 traces. Expand admitted stage I/O, effects and synchronization. |
| Fragment coverage and output | `fragment_quad.h`, `fragment_merger.h`, `virtual_fragment_raster.comp`, `virtual_fragment_merger.comp` | Verify helper lanes, WQM, discard and output ordering. Extend point/line, MSAA/EQAA, depth/stencil, target formats, feedback and indirect draws. |
| Draw and dispatch selection | `vk_rasterizer.cpp`, `vk_pipeline_cache.cpp` | Extend exact native and virtual plan selection. The virtual graphics route currently requires `SHADPS4_EXPERIMENTAL_VIRTUAL_GRAPHICS=1`. |
| Build, hardware and performance | [Build and Release](https://github.com/ruisie/shadPS4/actions/runs/47471057714), [Virtual Wave Reference](https://github.com/ruisie/shadPS4/actions/runs/47471057651) | Verify the latest full platform builds and Windows tests. Compare on GTX 1660 Ti and a Wave64 GPU, compare against PS4 captures, run game regression and measure performance. |

The coverage and pass/fail records apply to the listed revisions. Virtual graphics tests exercise the software Vulkan implementation. Real GPU execution and guest topology remain separate validation requirements.
