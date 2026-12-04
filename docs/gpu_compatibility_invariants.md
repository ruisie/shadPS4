# GPU compatibility invariants and verification plan

Scope: all games; no title-ID checks or vendor-specific exceptions without evidence.
Baseline: 110bade0b6e04f68e18f50c48bc2d46af4d8a1ae. Tsushima logs show device loss detected in three different Vulkan calls,
not necessarily at the originating command. Do not interpret the detection site as proof of cause.

| Layer | Required invariant | Implementation / validation |
| --- | --- | --- |
| SRT | Flatten only proven host-evaluable values; unresolved offset 0 is not SGPR0. | Distinguish static and runtime reads; guard DMA address translation, do not enable DMA against the explicit setting. Missing residency is still a fallback, not a correct read. Runtime image/sampler descriptors remain open. |
| Wave | Preserve guest EXEC and cross-lane semantics, not merely valid SPIR-V. | Native wave64 when supported, converged compute scratch otherwise. Graphics worklist partitioning is a narrow compatibility approximation; general graphics wave64 remains open. |
| LDS | Preserve byte offsets, atomic width and ordering. | Native or storage spill only with equivalent atomics; reserve scratch separately. Unsupported atomic operations must not be narrowed. |
| Memory | Every alias remains valid until preceding use completes. | Audit allocation bounds, timeline waits, generation tracking and retirement. Guard all BDA accesses and atomically record concurrent faults. |
| PM4 | Release memory and IRQ publication follow GPU completion. | Initial conservative synchronous fence; later optimize only with tests of labels, queue dependencies and readback completion. |
| Parallel compilation | No mutable metadata shared between compilations. | Per-permutation ownership; validate serialized vs parallel output and use Vulkan validation. |
| Capability | Select paths based on supported operations and actual Vulkan stage. | Stage-specific arithmetic support; avoid marketing-name-based GPU paths. |

Acceptance gates: Windows build, shader IR regression tests, SPIR-V validation on captured shaders,
Vulkan core/sync validation, same-machine same-settings A/B runtime (upstream vs integration),
then regression across other games. A successful build is not a runtime compatibility claim.
