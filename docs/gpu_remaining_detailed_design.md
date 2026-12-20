# Integrated implementation-ready candidate design: six remaining workstreams

2026-12-04 design snapshot for `refactor/gpu-shader-architecture`, baseline `8317cf44e0ac0a8f2bcde36f369ede568a1bc5a`. This document records the candidate design and remains a work specification; implementation progress is tracked in `gpu_shader_implementation_status.md`. Candidate choices are not hardware verification or completion of original GATE-1..5. No claims of exact PS4 grouping, complete ISA verification or real GPU execution. Earlier documents remain normative unless superseded below. Exactness is property-specific; an unknown guest fact is tracked with an explicit candidate hypothesis and acceptance test, not an implicit implementation choice.

## 1. Tessellator: deterministic reference profile and domain contracts

Choose Mesa 25.0.7 Asahi tessellator.cl as pinned reference geometry profile (not PS4 ground truth): https://sources.debian.org/src/mesa/25.0.7-2~bpo12%2B1/src/asahi/libagx/tessellator.cl/ . Its NumPointsForTessFactor, ComputeTessFactorCtx, PlacePointIn1D (lines 1981-2075), StitchRegular (2077+), StitchTransition (2259-2365), isoline (2367+), triangle and quad domain paths (2574+,2911+) define the candidate's factor normalization, coordinate placement and connectivity. Preserve license/notice and review compatibility before reuse; no code imported here. CPU oracle runs independent reference implementation (Mesa Gallium Microsoft reference tessellator, cross-check version differences), not same GPU code twice. API invariance and geometry constraints: https://docs.vulkan.org/spec/latest/chapters/tessellation.html . No need to guess topology from uniformly spaced grids or reimplement all fractional edge cases from scratch.

Candidate TessProfile V1: domain/partition/topology enums decoded from regs_vertex.h; raw factors and min/max clamp registers from regs.h; CP layout and passthrough from runtime_info.h and hull_shader_transform.cpp. For reference candidate:
- Stage A validates legal domain/output combination, factor export validity, culling and bounds; outer required factors <=0 or NaN cull under reference semantics. Positive infinity and inner invalid factors handled by pinned reference clamp/classification, not unchecked int cast. Apply guest clamp registers as a distinct validated policy; inconsistent or unknown ranges diagnosed. Preserve raw bits for replay/probe.
- Stage B normalizes partition: Integer use reference ceil/clamp, parity derived from effective segment count. FracOdd/FracEven use reference parity, fractional factor in fixed point, not a uniform grid of rounded segment count. Pow2 candidate maps positive clamped factor to next power of two, then reference integer placement; restrict to legal power-of-two interval, if no valid value or rounding violates range => diagnostic. PS4 Pow2 and clamp order unverified. Isoline density uses reference integer ceiling independently of detail; apply selected partition mode to detail. Candidate max 64 only where selected reference domain/rules allow; not general PS4 limit proof.
- Stage C creates edge contexts: fixed-point n.16 candidate, reference rounding and symmetric half-edge construction. For integer mode use reference path (not arbitrary division); for fractional modes compute neighboring legal segment configurations, select split using reference parity/index rule, interpolate fixed-point positions and reflect about midpoint. Endpoint/corner/center exact; evaluate shared edge once in canonical orientation and use reversed indices for opposite edge. Use bounded widened intermediates and exact reference rounding. Don't change edge orientation in a way that changes vertex semantics.
- Stage D domain geometry: triangle generates 3 outside edges without duplicate corner, concentric inner triangles from inside spacing, barycentric mapping and degenerate center case; quad creates 4 edges then inner U/V rings, final central row or point for collapsed extent, stitches each side; isoline creates density lines excluding final boundary V=1 in reference, detail points including both endpoints and consecutive line indices. For triangle all factors 1 -> one triangle, quad all factors 1 -> two triangles; when only inner 1 and outer >1 reference handles 1+epsilon rules. Reference StitchTransition uses mirrored advancement and parity-dependent central connection for unequal side counts; StitchRegular for matching inner rings; preserve exact oriented triples/index remaps. Point mode emits each distinct generated point once in reference; winding and line topology validated separately. Do not claim Vulkan requires a particular primitive order across implementations.
- Stage E materializes stable DomainPoint/PrimitiveEvent IDs, original reference order and raw coordinate bits. Default ReferenceOrder for every domain, including Quad; section traversal experimental only. This fixes a selection ambiguity in previous document. TessellationWalker may later change traversal independently of geometry if candidate profile explicitly specifies it. Count/fill use identical factor snapshot and topology logic, emit checked 64-bit counts then bounded buffer indices. Max storage bounds include repeated invocations, not only unique points.
- Indexed input assembly masks the guest restart register to the selected index width before comparing markers. Patch-list streams split at that effective restart value and reset control-point grouping at each marker. Complete fixed-size patches are emitted in each run; an incomplete tail is discarded at the marker or draw end, following list assembly behavior, and never joins vertices across restart. Patch identity advances across restart-separated runs for each instance. An all-restart stream creates no patches and is a no-op before shader or attachment execution. These restart and patch-identity choices are candidates pending guest primitive-ID comparison.
- Interface: Prepare(TessInput,TessProfile)->FactorPlan; Count(FactorPlan)->counts + failure; Generate(FactorPlan,allocated ranges)->DomainMesh; Walk(mesh,WalkPolicy)->ordered events. FactorPlan immutable and versioned; no host capabilities affecting geometry choice; fallback reference profile changes require cache version.
- Validation matrix: all 3 domains and 4 partition modes (legal combinations only), 1, nextafter(1), near integer/parity transitions, nonuniform outer/inner, 0/-0/NaN/infinity/negative, clamp limits, shared edges reversed, winding/point/line, degenerate centers, multiple patches/instances, exact reference ordered index/coordinate trace. Independent guest-probe reference needed for PS4 precision, exact ordering, power2. Do not use synthetic uniform quad model as validation of fractional modes.

## 2. VertexReuseBuffer and DomainWaveBuilder

Select reference traversal, per-patch FIFO R=14 newly admitted distinct point references (no refresh on hit), no cross-patch reuse, dense wave slots 0..63, flush at patch/group/instance/subdraw/residency boundary, EXEC=occupied slots as explicitly unverified initial candidate. No automatic TES half_pack from VS. Versioned policy keys, capacity 0 allowed to disable reuse, legal bounded capacities; support FIFO, LRU and event-distance policies with explicit age/reset rules, do not choose by host GPU vendor. State per patch + resource epoch; key includes draw, instance, patch, point identity and input context (exact coordinate key if selected profile defines that identity). Lookup returns immutable output slot. On miss allocate monotonic invocation ID, assign replay slot, append to logical wave, insert, evict oldest on capacity excess; on hit reference prior slot, no guest execution. Eviction never frees previously referenced outputs until draw completion. On reset clear reuse lookup but not output arrays. Do not reorder effectful primitive stream or deduplicate across epoch changes unless guest policy verified.

Pack() requires ordered admitted invocations and boundary events. If new context incompatible, Flush(); each admitted invocation appears once; slot index independent of original point/primitive ID. Flush if full or boundary; build valid mask, profile-specific initial EXEC and guest wave/patch context. Empty wave not dispatched. Alternative cross-patch packing can be enabled only under matching guest scalar context/patch residency and model profile, with separate per-lane patch IDs. Assign virtual residency group before physical scheduling; onchip LDS context and offchip guest layout distinct; physical CU selection irrelevant unless shader observes context. No inference of PS4 cache depth, lane ordering, EXEC or patch flush from patent examples. These are candidate parameters and may change observed worklist results. If shader demands exact membership and evidence unknown, strict path returns Unsupported. Design-only candidate execution is allowed to test and collect evidence; enabling unverified compatibility rendering in product requires explicit policy decision, not a silent change to strict goal.

Trace schema version: draw/stage/patch, source primitive and corner, point key, reuse result, evicted key, output slot, wave id/slot, valid/EXEC masks, boundary reason, profile hash. This makes mismatch localization and parameter replacement possible. Probe trace compare first differing event rather than FPS/visual appearance. Independent CPU oracle uses same candidate policy as a spec but independently implemented state machine; no claim it proves guest policy.

## 3. Shader Recompiler and all baseline IR operations

The updated gpu_ir_opcode_audit.csv covers all 424 unique declarations, retaining exact existing source refs, types and draft semantic obligations. Six added columns: planned_lowering_family, planned_native_path, planned_fallback_path, execution_effect_contract, admission_or_rejection_rule, design_test_id. Each opcode has selected strategy and rejection condition; test IDs are requirements, not executed tests. 424/424 planning coverage; NOT 424/424 ISA verification. Existing guest_equivalence/contract_status/execution_test fields remain UNVERIFIED/DRAFT_NOT_ISA_VERIFIED/NOT_RUN. Per-family rules in ledger plus per-opcode origin-sensitive obligations. Host-only SubgroupId distinguished from guest WaveId. Legacy GetExec/GetVcc U1 are projections, not whole64 state; preserve original mask semantics before existing SSA passes. DataAppend/Consume and all atomics retain side effects even unused. Exact ISA verification must match actual decoded origin and modifiers, not IR name alone; generated guest instructions not equivalent to 424 IR entries. 
Pipeline:
- Decode/lift with original opcode, guest stage, scalar/vector scope, modifiers, mask participation and effect metadata; versioned typed IR; GuestDecoded->GuestSSA.
- Guest validation and common SSA/CFG/analysis. No host lossy substitution. Maintain provenance through inlining and rewrites. Use previous TopologyDemand R01-R12 proof rules.
- Compile full draw/dispatch plan with immutable HostCapabilities/DriverWorkarounds/Policy and guest profile. Native candidate preferred when proven; mapped compute if convergence proof; VirtualWaveCompute or TessComputeReplay for needed logical topology; other graphics virtual paths only when requirements satisfied. Unsupported explicit before submission. Legalization chooses family handler; verify stage, type, origin, definedness, mask, feature and resource semantics; no pass or emitter choosing independent width.
- Family fallback: integer width via native or two U32 limbs; FP exact native modes or software width/rounding with ISA-permitted tolerance only; packing bit-exact, conversions exceptional cases; shared/buffer/GDS address domains separate, 64-bit checked address and alias tracking; use actual matching atomic width, CAS only where legal same-width and progress/order proven; no dropping address operations when DMA disabled; image format, sampling, derivative/quad semantics preserved; guest timing not replaced by arbitrary host zero; state/geometry exports via providers; barriers use execution vs memory scopes and actual backing. Some operations have no proven fallback on every host; reject if unavailable, not manufacture success. Registry generated/exhaustiveness check for new opcodes; build fails if missing contract or unsupported phase handling, runtime reports Unsupported for valid but unimplemented semantics.
- Strict verifier before EmitSPIRV and after output metadata: typed operands, valid SSA/CFG and dominating definitions; no unresolved structural/raw/guest-only operations in physical emitter; capability checks, subgroup source scope/definedness, memory addresses and binding legality, barriers and stage ABI. Generated module spirv-val actual target environment; pipeline creation uses exact plan flags. No blind vendor workaround. Cache semantic version includes guest profile, stage specialization, memory plan, ABI, capabilities and rule version.
- Baseline references: recompiler.cpp pipeline, ir/microinstruction.cpp effects, emit_spirv_warp.cpp stub, emit_spirv_barriers.cpp, lower_wave64_pass.cpp. Existing integration changes to be selectively re-audited before porting; not wholesale merged.

## 4. VirtualWaveExecutor detailed contract

Use compiled state-machine fallback on same guest IR, not a second IR nor per-instruction CPU emulator in product. Basic blocks or proven straight-line segments form switch on guest PC/segment id; record exact branch and Phi predecessor. State:
- wave: guest PC, incoming edge, SGPR array, SCC/M0, EXEC and VCC 2xU32, valid mask, scalar mode, barrier generation/state, pending memory dependencies, termination.
- lane: VGPR bank + definedness, stage input/output and coverage/helper where applicable; valid invocation identity independent of physical worker.
- group: guest LDS layout, separate scratch, per-wave state, scheduler runnable mask and matching barrier instances; global/GDS backing separate.
Select P in {32,64} when legal as normal candidate (not necessarily physical subgroup width), otherwise supported 1/8/16/etc based on device limits, register/scratch capacity and convergence. Width128 host may use P64 or other legal local size; no dependency on host subgroup. Worker p owns logical slots p+jP <64. Size and memory plan chosen before pipeline creation. Physical invocation IDs never serve as guest lane IDs except proven mapped route. All workers execute same internal state-machine branch and rendezvous even if their guest EXEC lanes inactive. No host early return of inactive worker before barriers.
Step:
1. Scheduler chooses runnable guest wave (round robin for independent workgroup model; ordering-dependent inter-wave race/progress not assumed equivalent). Broadcast uniform PC, current masks, instruction metadata; decode/lift already performed.
2. Snapshot required source registers and guest flags. For ordinary vector op evaluate eligible lanes (guest instruction-specific EXEC predicate); unselected destination retains old value. For scalar op one designated worker evaluates once and publishes scalar/flag results. For simultaneous multi-register/Phi updates read pre-step snapshot before writing. For instruction-specific exceptions (read/write lane, compare masks etc) apply explicit participation contract.
3. Cross-lane: store relevant source in unique logical slot scratch, physical workgroup barrier with correct memory semantics, gather explicit source, commit eligible lanes or scalar result, barrier before reuse. Full logical ballot and prefix use two U32 words; combine all contributions. ReadLane/V_WRITELANE ignore EXEC per AMD Sea Islands ISA, sections 12 VOP2 instructions; selected source still must meet guest-definedness/lane-index contract. V_READFIRSTLANE has different source rule and requires separate ISA validation. Don't mask out read/write lane solely because selected lane inactive; never read nonexistent valid state as zero. Lane read normalization/undefinedness from originating guest opcode. Min/OR use complete virtual-wave data, or original butterfly snapshot when exact reduction equivalence not proven. 
4. Memory: issue only guest-defined effect lanes or scalar once; checked address and exact width. Preserve all guest atomic effects, allowed return values and ordering; only serialize competing accesses if permitted by guest memory model and exclusive ownership/effect proof. Hardware waitcnt/lifetime dependencies represented as explicit memory completion edges; synchronous execution candidate only if preserves observable allowed behavior and progress. Do not erase wait/scope semantics or assume all guest races equivalent. Scratch visibility barriers distinct from guest memory barriers.
5. Commit writes, update PC/edge and masks; at S_BARRIER suspend wave until matching dynamic barrier generation and all required live waves arrive. Sea Islands manual section 4.3 explicitly permits S_ENDPGM waves to leave wait set; implement this for documented CIK compute contract, scope to guest variant and stage, no generic TCS assumption. For group with multiple virtual waves in one workgroup, round-robin scheduler holds per-wave state, release with appropriate memory semantics. Wrong generation/deadlock/no runnable wave => structured diagnostic (do not fabricate completion). Real GPU watchdog/long-running dispatch: bound resource/time slices only when resumable state and ordering proof exist; no silent loop truncation, no cross-workgroup spin rendezvous. 
6. End when all guest waves terminate and exports/effects complete. TES no multiwave barrier only if verified; otherwise shared group scheduler. Return typed output slots; guest effect writes occur once.
ISA reference: https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf section 4.3, 4.4, 12.5 and VOP2 ReadLane/WriteLane. CIK generic architecture evidence not all PS4 variant semantics. Vulkan execution/memory: https://docs.vulkan.org/spec/latest/chapters/shaders.html and https://docs.vulkan.org/spec/latest/appendices/memorymodel.html .
Memory sizing: checked ceil/register width * 64 per live VGPR per virtual wave, SGPR once per wave, scratch per collective, validity and barrier state. Example 128 VGPR x64 x4=32768 bytes/wave before other state, not a universal required LDS size. Prefer compiler liveness/private registers; use storage scratch only when scope/alias/barrier legal; choose P and batching with caps. Never narrow 64-bit atomics or exceed device limits. Baseline lower_wave64_pass.cpp scratch and native subgroup shortcuts replaced or revalidated, not blindly carried over.

## 5. Vulkan Renderer integration

Target existing vk_pipeline_cache.h:86,88,113 and vk_rasterizer.h:49-54,108-133, vk_scheduler.h:377,380,414,437. New immutable CompiledDrawPlan returns native or TessComputeReplay, other verified virtual stage plans, or Unsupported. Keep PM4 input API unchanged. At Rasterizer::Draw/DrawIndirect after FilterDraw and before PrepareRenderState/BindResources (vk_rasterizer.cpp:188-323), snapshot guest regs and resolve plan; native path unchanged except plan/capability ownership; virtual path:
- Preflight resource requirements, descriptor indices, backing aliases, pipeline creation and upper bounds for all intermediate output slots. Internal dispatch does not overwrite guest CS regs; do not call guest DispatchDirect/ExecuteShaderHLE. Capture indirect argument/count GPU references with ordered reads; no stale CPU snapshot. If outputs dynamically counted and cannot reserve safe upper bounds, reject before side effects rather than partially execute and retry. Allocate from timeline-managed transient arena; use checked align/offset/size, no crossing limits, keep alive until completion. Tile/chunk only at proven safe draw/patch/wave and effect boundaries.
- EndRendering before internal compute; preserve attachments, layouts, pending resolves, fast-clear state, occlusion/query semantics. Reuse BufferCache/TextureCache and existing hazard tracking; guest-visible resource writes update alias/dirty tracking once. Stage dispatch graph: ResolveDraw -> BuildPatches -> LS/HS -> FactorCount -> PrefixScan -> DomainFill -> ReusePack -> VirtualTES -> ReplayIndexArgs -> NativeReplay. Optional GS path consumes explicit ordered primitives, native only if IDs/ABI correct, otherwise compute stage plan. No guest stage executed twice. Prefix scan deterministic for relevant identity order; if no independent per-patch work, sequence respecting dependency. Internal bindings separate from guest descriptor map; resource tracker sees both.
- Command graph records read/write ranges and backing resource, stage/access and queue; compute write->compute read barriers between dependent kernels; storage write->vertex/geometry/fragment shader storage reads, index-input/index-read, draw-indirect/indirect-command-read; use actual enabled sync2 or compatible legacy. For guest memory effects use guest-required scope and dependencies, not just buffer scratch barriers. No unnecessary global idle; queue transitions explicit if used. 
- Replay with pure pass-through VS indexed by generated slot ID; generated index stream, correct winding/topology/primitive identity and flat interpolation. Original guest instance/primitive inputs stored explicitly and carried where necessary, not inferred from generated draw; primitive ID downstream uses exact remap or verified invariant. Keep fixed-function raster/depth/stencil/blend and FS native where possible; apply coordinate/export adaptation once. Query and streamout effects require proof; unsupported if unresolved. RenderState built for replay pipeline, not original incompatible TES pipeline. Resume attachment load without unintended clears; bind resources and reset state per existing scheduler. Record guest draw counter once, internal metrics separately.
- Failure semantics: plan verification/alloc/compile errors before irreversible guest effects; overflow/cap diagnostics before dispatch; mid-flight device loss follows existing error path, no duplicate retry. Diagnostics identify draw, shader PC/op, profile/plan, resource limit or unmet proof. Use shared timeline completion for scratch lifetime. Cache module/pipeline by ABI and exact capabilities, no independent requiredSubgroupSize flag.
- Fragment/other graphics: use prior graphics topology and replay specs, native proof first. General FS virtual capture/resolve remains not demonstrated; keep interfaces and reject unsupported instead of claiming full renderer compatibility.

## 6. Verification and evaluation design

Acceptance levels independent: D (design decision recorded), M (CPU synthetic/model), S (guest instruction contract verified), V (SPIR-V validation), G (real GPU differential), P (PS4 guest reference), R (game regression). Never infer higher level from lower. Per-opcode IR-name test IDs plus decoded opcode/variant/operand modifiers; test source oracle independent of lowering. Test all live ops and negative contracts; 424 ledger coverage only plan. 
Matrix: host profiles wave8/16/32/64/128 plus missing subgroup feature, int64/fp64/atomic/format restrictions, small LDS, native vs virtual; actual devices at least Wave32 NVIDIA and Wave64 AMD plus optional Intel/Adreno when available. Synthetic profiles only selection/codegen. CPU reference compare masks, SGPR/VGPR, memory and exports; integer bit-exact, FP exact unless guest ISA permits specified tolerance (ULP/relative defined per instruction and mode, NaN/zero/denorm separate). Memory races compare allowed outcome set, not arbitrary serial order. Verify every SPIR-V with spirv-val + Vulkan validation, no invalid source lane/unsupported capability/barrier. GPU tests on controlled workloads with reference expected values; compare trace IDs and raw data before visual output. 
Tess tests: compare reference ordered vertices, coordinates, connectivity, patch and wave identity for known profiles; PS4 Base/Neo guest probe matrix as earlier design. Candidate geometry tests do not validate PS4. Compare e942b202 actual guest inputs/outputs with complete wave trace if available, no per-title bypass. Regression games across tessellation, graphics, compute, resource paths; known Ghost dump is one corpus; new dumps from current branch required. Measure crash/DeviceLost, correctness and frame results, validation messages, memory peaks, compile time, per-stage GPU timing, frame p50/p95/p99 at fixed scene/resolution/settings/driver. Report baseline and candidate on same hardware, repeated runs; distinguish native-path overhead and fallback. No arbitrary target FPS or tolerance invented; establish baseline then decide budget. Initial engineering acceptance: no new correctness regressions, no unsupported silent fallback, bounded memory within enabled limits; performance deltas reported and investigated, numerical threshold requires user/project target. 
Verification executable design model in this turn (not production or full GCN oracle): {"virtualCases":6000,"barrierCases":512,"reuseCases":512,"edgeCases":2144,"negative":6}. Virtual model tests fixed seed 6000 distributed/flat cases for 5 physical worker counts x6 valid counts x200; ordinary masked update, selected valid lane write regardless EXEC, two-word ballot and prefix, readback. Barrier scheduler 512 synthetic legal early-termination sequences, compares expected live participant counts per generation. Reuse 512 FIFO traces; equal-spacing edge symmetry 2144 samples (illustrative, not Mesa fractional). 6 negative checks are contract assertions, not GPU tests. Earlier D4 6000 figure had no stored runnable evidence available for review; use this new independently executed and reproducible test as evidence of the limited model only.
```javascript
// Design-only CPU models. No GPU/GCN binary execution.
let seed=274;
const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed;};
const check=(x,msg)=>{if(!x)throw Error(msg);};
const bit=(m,i)=>Number((m>>BigInt(i))&1n);
let virtualCases=0,barrierCases=0,reuseCases=0,negative=0,edgeCases=0;
for(const P of [8,16,32,64,128])for(const n of [1,31,32,33,63,64])for(let t=0;t<200;t++){
 const original=Array.from({length:64},()=>rnd());
 const valid=(1n<<BigInt(n))-1n;
 const exec=((BigInt(rnd())<<32n)|BigInt(rnd()))&valid;
 const k=rnd()%n,v=rnd(),inc=rnd();
 const flat=original.slice();for(let i=0;i<n;i++)if(bit(exec,i))flat[i]=(flat[i]+inc)>>>0;
 flat[k]=v; // selected valid lane is written regardless of EXEC
 let ballot=0n;for(let i=0;i<n;i++)if(bit(exec,i)&&(flat[i]&1))ballot|=1n<<BigInt(i);
 const workers=Array.from({length:P},(_,p)=>Array.from({length:Math.max(0,Math.ceil((64-p)/P))},(_,j)=>original[p+j*P]));
 function read(i){return workers[i%P][Math.floor(i/P)];}
 function write(i,x){workers[i%P][Math.floor(i/P)]=x;}
 for(let p=0;p<P;p++)for(let i=p;i<n;i+=P)if(bit(exec,i))write(i,(read(i)+inc)>>>0);
 write(k,v);
 let low=0,high=0;
 for(let p=0;p<P;p++)for(let i=p;i<n;i+=P)if(bit(exec,i)&&(read(i)&1)){
  if(i<32)low=(low|(1<<i))>>>0;else high=(high|(1<<(i-32)))>>>0;
 }
 const mask=(BigInt(high)<<32n)|BigInt(low);
 check(mask===ballot,"ballot");
 for(let i=0;i<64;i++){check(read(i)===flat[i],"lane value");
  let prefix=0;for(let j=0;j<i;j++)prefix+=bit(ballot,j);
  let count=0n,z=mask&((1n<<BigInt(i))-1n);while(z){z&=z-1n;count++;}
  check(BigInt(prefix)===count,"prefix");}
 check(read(k)===v,"readlane");virtualCases++;
}
// Scheduler test: each wave completes an ordered prefix of barrier generations then ends.
function schedule(lengths,delays){
 const w=lengths.map((n,i)=>({n,gen:0,delay:delays[i],state:"run"}));let releases=[],steps=0;
 while(w.some(x=>x.state!=="done")){
  check(++steps<1000,"scheduler progress");
  for(const x of w)if(x.state==="run"){
   if(x.delay>0){x.delay--;continue;}
   if(x.gen===x.n)x.state="done";else x.state="wait";
  }
  const live=w.filter(x=>x.state!=="done");
  if(live.length&&live.every(x=>x.state==="wait")){
   if(!live.every(x=>x.gen===live[0].gen))return {error:"generation mismatch"};
   releases.push({gen:live[0].gen,count:live.length});
   for(const x of live){x.gen++;x.state="run";x.delay=(x.gen+x.n)%3;}
  }
 }
 return {releases};
}
for(let t=0;t<512;t++){
 const n=1+rnd()%16,ns=Array.from({length:n},()=>rnd()%6),delays=ns.map(()=>rnd()%5);
 const r=schedule(ns,delays);
 const expected=Array.from({length:Math.max(...ns)},(_,gen)=>({gen,count:ns.filter(x=>x>gen).length}));
 check(JSON.stringify(r.releases)===JSON.stringify(expected),"barrier trace");barrierCases++;
}
for(let t=0;t<512;t++){
 const cap=[0,4,14,32][t%4],seq=Array.from({length:128},()=>rnd()%31),q=[],out=[],refs=[];
 for(const v of seq){let x=q.find(z=>z.v===v);if(!x){x={v,slot:out.length};out.push(v);if(cap){q.push(x);if(q.length>cap)q.shift();}}refs.push(x.slot);}
 check(refs.every((s,i)=>out[s]===seq[i]),"replay identity");
 check(q.length<=cap,"reuse capacity");reuseCases++;
}
// independent illustrative equal spacing fixed point model (not Mesa fractional placement)
for(let n=1;n<=64;n++)for(let i=0;i<=n;i++){
 const p=j=>j*2<=n?Math.floor((65536*j+n/2)/n):65536-Math.floor((65536*(n-j)+n/2)/n);
 check(p(i)+p(n-i)===65536,"edge reversal");
 check(p(i)>=0&&p(i)<=65536,"edge range");edgeCases++;
}
const reject=(fn)=>{let failed=false;try{fn()}catch(e){failed=true;}check(failed,"must reject");negative++;};
function checkedRange(off,count,stride,limit){check(off>=0n&&count>=0n&&stride>=0n&&off+count*stride<=limit,"range");return off+count*stride;}
reject(()=>checkedRange(0n,1n<<63n,16n,(1n<<64n)-1n));
reject(()=>checkedRange(-1n,1n,4n,64n));
reject(()=>checkedRange(60n,2n,4n,64n));
reject(()=>check(32===64,"physical half not full wave"));
reject(()=>check(0!==0,"zero capacity invalid"));
reject(()=>check([0,1].every(v=>v===0),"barrier generations differ"));
return {virtualCases,barrierCases,reuseCases,edgeCases,negative};
```
 
## 7. Integration decision and implementation sequencing

Design modules/interfaces/initial candidate policies specified across all six workstreams. No production change. Design completeness means implementer can use documented profile/handler choices without choosing invisible defaults; it does NOT close GATE-1..5 validation. Remaining unverified facts: guest numeric/factor/primitive order/reuse/membership/EXEC/residency profile, individual decoded GCN instruction semantics/IR contracts, actual shader proofs (R09/R12 and other stages), GPU compatibility/performance. General FS virtualization not certified. Keep strict and candidate/diagnostic modes distinct; user has not explicitly approved unverified product compatibility approximation. 
When implementation is authorized: (I) registry/phase/provenance/capability + test harness and independent CPU oracle, (II) virtual-wave executor/state + exact operations/memory, (III) pinned-reference tessellator and trace/reuse/packing, (IV) renderer plan/scratch/replay, (V) actual GPU and PS4 comparisons, (VI) integration patch reuse/review and game regression. Do not mark GATE closed merely because code could be written; record remaining verification separate from architecture choices.

## 8. Final two design workstreams (2026-12-04)
- [Operation contracts](gpu_ir_operation_contracts.csv): 424/424 unique IR declarations have individual operation formulas/state/resource contracts and proposed native/explicit lowering. Not a complete decoded ISA semantic audit. Origins requiring special variants are mandatory lift-time distinctions. Checked AMD Sea Islands Rev 1.3 PDF pages 104,169,247 (printed 12-7,12-72,12-150), https://docs.amd.com/api/khub/documents/YO8RUh~LIQ5Cx3M_Kq9qkg/content . Scalar shifts normalize count to 5/6 low bits and set SCC on nonzero result; scalar_alu.cpp:409-449 already handles 64-bit cases.

  V_WRITELANE is admitted through the virtual wave path and the native Wave64 lowering; the earlier note that its SPIR-V emitter returned zero described an obsolete implementation. CIK BUFFER_ATOMIC_INC/DEC already retain their source limit from `vector_memory.cpp` through the bounded CAS emitters, including 64-bit forms; the earlier claimed source drop was incorrect. Buffer and image `FCMPSWAP` use numeric equality in `AtomicFloatBits::Equal` (signed zeros compare equal and NaNs do not) while using integer bits for the atomic storage/CAS. Hardware-specific NaN/denorm and ordering behavior still needs comparison. Shared and image bounded forms still need separate origin review, not inference from the buffer table. The coherent CAS-loop load and failure orders are now emitted without the SPIR-V-forbidden Release bit; the success CAS retains AcquireRelease.
- [Virtual fragment renderer](gpu_virtual_fragment_renderer_design.md): explicit clip/setup, stable bins, all-overlap rasterization, quad/helper inputs, logical64, depth scheduling and ordered per-sample attachment merge; chosen candidate initial 16x16 tile, primitive-isolated packing of 16 quads, separate guest topology profile; exact guest rules unknown. General path designed, not validated as arbitrary FS solution. ReZ combinations, nontriangle rules, EQAA, texture/attachment formats, resource feedback/progress and guest profile still have per-feature admission and verification obligations. No silent approximation in strict rendering. Synthetic tests 4096 limb pairs with 786432 shift comparisons, 512 coverage configurations, 1024 derivative cases, 1024 simple ordered resolve cases, 3 negative/counterexample checks. No full shader or GPU execution. Earlier GATE validation remains open; design and implementation may proceed on explicit candidate/reference contracts when authorized, strict product support only once verified.

### LDS reverse subtraction

`DS_RSUB_U32`, `DS_RSUB_U64` and their returning forms replace the addressed LDS value with
`source - old` modulo the operand width. The returning forms write the pre-update value to the
destination. Native lowering uses a width-matched atomic compare-and-exchange loop. The replacement
is recomputed from the observed value after a competing write. Shared memory uses workgroup scope.
The existing GDS and LDS storage-buffer lowering use the storage atomic with device scope and the
corresponding element index. The virtual implementation serializes active lanes using its existing
LDS ordering and preserves both dwords at width 64. Tests check wraparound, return suppression and
two active lanes targeting the same address. Storage fallback execution and PS4 arbitration still
need separate comparisons.

### Coherent 32-bit RGBA storage-image views

The virtual CPU and Vulkan paths now recognize GCN data format 14 (`32_32_32_32`) with numeric
fields 0 and 1 in the shared storage-image codec. Four 32-bit components retain their physical bits
in the canonical four-dword texel, so the existing coherent transfer can compare and project those
views. Integer/raw32 formats retain their previous path. This adds format recognition to existing
alias and ordering logic; it does not establish host-visible ordering. Source-level tests enumerate
physical bytes and cross-format transfers. No build, test execution, Vulkan validation or game
comparison was run.

### Masked codec-backed storage-image writes

Image stores compact selected-channel operands into consecutive VGPRs; the dmask bit order maps
those operands to destination texel channels. Virtual CPU and Vulkan execution accept sparse masks,
quantize fixed-format operands, retain raw 32-bit fields, and merge only selected channels with the
prior texel. The selected channel representation must be identity-mapped; non-identity selection
remains rejected because guest store swizzling is not modeled. Multiple lanes in one workgroup can
merge disjoint channels at the same texel; conflicting values for a shared selected channel reject.
Graphics replay tracks selected canonical channel words for codec-backed, non-aliased stores, so
cross-invocation writes to different channels can coexist. Aliased views and unsupported codecs
retain whole-texel exclusive tracking. Native translation sends every non-`0xf` store to virtual execution because
SPIR-V `OpImageWrite` cannot preserve masked-off channels. No build, runtime or PS4 comparison was
run.

### Storage-image atomic subtraction

`IMAGE_ATOMIC_SUB` subtracts DATA from the addressed 32-bit integer texel modulo 2³². Native
translation negates the operand modulo 2³² and uses the existing storage-image atomic add. The
atomic returns the original texel and the guest destination is written when GLC is set. Virtual
compute uses the same subtraction in the storage-image transaction. Active lanes targeting the
same texel are serialized in the established lane order. Tests cover wraparound, optional return,
and competing lanes. PS4 arbitration remains a hardware comparison requirement.

### Experimental renderer entry point

#### Indirect draw batches

The adapter accepts indexed and non-indexed records with a dword-aligned stride
at least as large as the record. The command snapshot ends at the last record. It clamps the optional GPU count to the command maximum, snapshots the selected
records, and skips records with zero vertices or instances. It retains the original record ordinal
for the remaining draw identities. The argument, count and index ranges must describe readable
buffers outside attachment and texture aliases.

Shaders admitted by the virtual compiler have no fetch routine. The native indirect prologue in
this configuration initializes relative vertex and instance VGPRs and writes the base offsets into
the requested VS user-data SGPRs. Each record has its own user data and vertex resource snapshot.
The indexed first-index field selects the snapshot range and the signed base vertex is preserved as
raw bits. Vertex, primitive, quad, sample-event and snapshot budgets are shared across the batch.

Indirect tessellation and geometry read each nonempty record's index range
and assemble ordered patch or primitive plans under shared bounds. Geometry
rebases internal output slots while preserving the draw identity and the
primitive ordinal supplied to the shader. Tessellation starts a new local
and hull shader residency at a draw boundary, even when instance IDs match.
These stages still require zero base vertex and base instance and no
user-data register overrides because their guest register assignments need
verification.

Replay evaluates every subdraw before merging, assigns monotonically increasing event ordinals
across records, and merges once into private framebuffer storage. The renderer uploads attachments
only on success. A rejected batch reaches the native indirect path with the original command and
attachments.

#### Independent texel filters

The normalized sampling adapter decodes the Sea Islands magnification and minification filter fields
independently. Following Vulkan's texel filtering rule, it uses magnification for a sampler-clamped
LOD of zero and minification for a positive one. The signed bias and sampler clamp precede this
decision. The image's final mip index is clamped separately, so a single-level texture can still use
its minification filter. A forced level-zero sample uses magnification. Implicit sampling computes
quad gradients whenever filter selection needs them, even when mip selection is fixed. Cross-face
cube gradients and unequal filters with unnormalized coordinates remain outside the admitted profile.
The Q8 LOD boundary and the PS4 filtering rule still require hardware measurement.

#### Shader-provided texture gradients

`IMAGE_SAMPLE_D` consumes the horizontal gradients, vertical gradients and sample coordinates in
Sea Islands VADDR order. Normalized 2D and 2D array views use two gradients per direction. The array
layer follows the coordinates and does not affect LOD. A 3D view uses three gradients per direction,
scaled by its base width, height and depth. The CPU interpreter and Vulkan reference both quantize
gradient magnitudes to Q8 texel units and use the greater of the two isotropic gradient lengths.
The resulting LOD enters the shared sampler-bias, texel-filter and mip-selection logic.

Each active lane must supply its own finite, representable operands. A sampled lane need not have
valid neighboring lanes. Cubemap `IMAGE_SAMPLE_D` now uses the same Q8 estimator with the square
face dimensions: the GCN VADDR S/T gradients are treated as face-local, as produced by the cube
coordinate instructions. Unnormalized cube coordinates remain rejected. A normalized packed
six-bit offset is interpreted as a signed integer face-texel displacement and added in Q8 before
sampling. The adjusted coordinate must remain within the selected face; filter taps can cross a
face edge through the shared seamless topology. Offsets that move the coordinate outside the face
fail closed. This offset rule, face-local gradient interpretation and deterministic mip calculation
are candidates pending PS4 measurements; compare face-edge cases before treating them as verified.
[AMD Sea Islands ISA, section 8.2.3](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=76)

#### Shader-provided LOD bias

`IMAGE_SAMPLE_B` uses the first VADDR register for each lane's signed FP32 bias. The coordinates
start at the next register. Virtual fragment execution computes the implicit quad gradient from
the coordinates and adds the per-lane Q8 bias and the sampler bias before applying the sampler LOD
clamp. This shared LOD selects the texel filter and mip levels. The existing derivative rules for
helper lanes and cubemap faces apply to the shifted coordinate registers. Nonfinite or unrepresentable
biases reject the draw before attachment writes. Normalized fragment sampling is admitted. Other
stages retain the existing native behavior.

#### Sampler min/max reduction

The GFX7 reduction selector in the sampler word admits `MIN` and `MAX` in
addition to ordinary linear blending. Reduction is applied per texel component
at each bilinear, layer, and mip boundary; zero interpolation weight avoids
fetching the unused neighbor. NaN/denormal candidates are rejected under the
existing finite texture profile. Comparison, gather, integer, cube, volume,
unnormalized, and custom-border combinations remain outside this admitted
profile.

#### Packed texel offsets

`IMAGE_SAMPLE_O`, `IMAGE_SAMPLE_D_O`, `IMAGE_SAMPLE_L_O`, `IMAGE_SAMPLE_B_O` and
`IMAGE_SAMPLE_LZ_O` read the packed offset in the first VADDR register. The three signed six-bit
fields start at bits 0, 8 and 16. Bias, explicit gradients and coordinates retain their order after
that register. Each selected mip level scales the coordinates by its own dimensions and applies
the same integer texel offset before address modes and filtering. Implicit gradients use the
original sample coordinates. The Z offset affects 3D views, and array layer selection uses the
original layer coordinate. Normalized cubemap offsets are added in Q8 face-local texel units;
seamless filtering can then resolve neighboring-face taps. Offsets that move the sample coordinate
outside the selected face fail closed. This candidate needs face-edge comparison against PS4.
[AMD Sea Islands ISA, section 8.2.3](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=76)

#### Fixed texture borders

Normalized 2D and 2D-array samples can use `CLAMP_BORDER` on either texel axis of an
identity-swizzled, uncompressed RGBA snapshot. The renderer marks eligible snapshots so a sampler
descriptor generated during shader execution can be checked against the image it actually uses.
Each out-of-range filter tap contributes the selected fixed RGBA color. Transparent black is
`(0,0,0,0)`, opaque black is `(0,0,0,1)`, and white is `(1,1,1,1)`. The existing array-layer,
filter-weight and mip rules apply. Custom colors, half-border and mirror-once modes, swizzled or
compressed images, and cube and volume border sampling require separate support.
[Mesa GCN sampler mapping](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/refs/tags/gitlab/mesa-22.3.6/src/gallium/drivers/radeonsi/si_state.c)

#### Null image descriptors

An all-zero eight-dword image descriptor denotes an unbound image for the
non-sampled, non-packed, non-query load profile. The virtual CPU and Vulkan
reference paths validate the descriptor SGPRs, return zero for each selected
component, and advance without allocating a backing snapshot. Stores, atomics,
sampling, packed transfers, and queries remain invalid; resource discovery does
not capture a null image as writable storage. Coordinate SGPR validation is
retained so the compact result has the same operand-definedness contract as a
bound load.

#### Null buffer descriptors

An all-zero four-dword buffer descriptor follows the same compact profile for
vector buffer reads and returning atomics: defined address operands are
validated, then zero values are written without a resource snapshot. Stores
and non-returning atomics are no-ops. Scalar reads still require a captured
resource, and unsupported transfer modifiers retain the existing rejection
rules; resource discovery does not materialize guest address zero.

#### Gather and comparison sampling

The adapter supports `IMAGE_GATHER4_LZ` and `IMAGE_GATHER4_LZ_O` for normalized 2D and
2D-array color views. A single DMASK bit selects one post-swizzle component. The destination spans
four VGPRs. At mip zero, derive the same 2×2 footprint as linear filtering, apply the existing
address modes to each tap and return the selected components in the Vulkan native path's order
`(x0,y1)`, `(x1,y1)`, `(x1,y0)`, `(x0,y0)`. The offset variant displaces this footprint with its
signed packed X/Y fields. The four values are returned without filtering. Every tap uses the
same array layer, and all four results are computed before writing an aliased destination.
Normalized cube color gather admits level zero, explicit LOD, quad-shared implicit LOD, and
per-lane explicit-gradient LOD with nearest mip selection. Coarse-gradient gather remains rejected
by the instruction operand rules. With
seamless filtering enabled, color taps crossing one face edge map to the adjacent face; a footprint tap
crossing two edges has no unique face in this candidate and rejects the instruction. Cube gather
applies the signed offset before building the 2x2 footprint and rejects an adjusted coordinate
outside its selected face. Cube depth comparisons apply the comparison to each selected-face or
seamless edge-mapped depth tap before gather or PCF interpolation. Seamless edge filtering follows
the same one-edge mapping as color sampling; a bilinear tap crossing two edges uses the existing
deterministic three-face corner average, with each comparison evaluated before that average. Cube
comparison gather uses the same level-zero, explicit, implicit, or per-lane explicit-gradient mip
selection as color gather. Trilinear mip selection and ambiguous cube-corner gathers remain rejected.
Cube snapshots may expose a base mip and a layer interval containing complete cubes only: the first
layer and layer count must both be multiples of six. Snapshot layer IDs are relative to that view,
and copies begin at the descriptor's physical base mip/layer. Partial face sets and subviews with a
resource minimum LOD are rejected because their cube ID and LOD rebasing are not modeled.
Volume snapshots may expose the descriptor's base-mip tail; width, height, and depth start at that
mip and shrink together. Partial depth slices are not a 3D image subresource, so array-layer fields
remain rejected for volumes.
[Vulkan texel gathering](https://docs.vulkan.org/spec/latest/chapters/textures.html#textures-gather)

Comparison sampling requires a depth-aspect resource snapshot and a defined per-lane reference
value. Evaluate the sampler's comparison for each depth tap before filtering. Gather returns
four comparison results, while the PCF variant combines the results at the admitted weights.
Check comparison direction and precision against native depth sampling and PS4 output. Admit
point comparisons first while linear PCF precision and depth-format conversions are measured.

#### Color logic operations

The virtual graphics adapter admits the two-input ROP3 truth tables on RGBA8 UNORM and the
packed UNORM16 targets, plus RGBA16 UNORM and RGB10A2 UNORM. Their low and high nibbles match
because each output bit depends only on the source and destination. The ordered merger encodes
the shader color, applies the operation to the stored destination fields, and honors the component
write mask. Packed UNORM16 targets also blend after field decode and before re-quantization.
Brush-dependent tables and simultaneous logic and blending continue to use the existing native
draw path.

#### Additional color formats and dual source

The resident, uncompressed single-sample attachment adapter also admits RGBA8 SNORM,
RGBA16 UNORM/SNORM/FLOAT, A2B10G10R10 UNORM, and three-component R8/R16/R32 color formats
with UNORM, SNORM, sRGB, integer or floating-point channels where Vulkan exposes them. Unpacked
three-component formats remain single-sample only. Packed 32-bit RGB formats may use an R32_UINT
multisample view only when both Vulkan compatibility directions, storage-image support, and the
backing image usage permit it; otherwise renderer admission rejects the draw. The private merger stores raw components
in U32 slots; 16-bit attachments transfer four U16 values, and packed 10:10:10:2 splits
and reassembles the original bit fields without overwriting unwritten components. The CPU
and Vulkan merger use the same per-component masks, UNORM/SNORM quantization and explicit
integer binary16 round-to-nearest-even conversion (including subnormals, signed zero and
overflow). RGB565, RGB5551, RGBA5551 and RGBA4444 blend in their normalized component domain;
their destination fields are decoded before blending and quantized back once per sample. UINT
variants of RGB5551, RGBA5551 and RGBA4444 instead keep raw integer fields, reject blending and accept
only values representable in each 5/1-bit or 4-bit field. SNORM's redundant most-negative encoding decodes as -1; a newly written -1
uses the canonical negative maximum. The exact Liverpool rounding, exceptional floating
values and blend precision require guest evidence. Multisample color remains RGBA8 UNORM.

E5B9G9R9 is admitted separately for full-RGB COPY only. Its three channels are
expanded with the same `mantissa * 2^(shared_exponent-24)` rule as the sampled-image codec;
an opaque alpha and the original packed word occupy the private fourth slot. The transfer codec
keeps the original word when RGB is unchanged. Changed RGB is clamped to the nonnegative finite
format range, quantized with round-to-nearest-even and packed once at commit. Blending, logic,
partial RGB writes are rejected. Multisample transfer uses a raw R32_UINT view only when the
backing image permits it and both Vulkan format-compatibility directions hold; otherwise the
renderer rejects the draw. Clear-color expansion uses the same shared-exponent bias. This adds an
inferred output profile; no GPU or game comparison was run.

A2B10G10R10 SNORM uses the packed Vulkan component layout R/G/B/A = 10/10/10/2 bits. Each
field is sign-extended independently before blend and re-encoded with signed-normalized clamp.
The redundant most-negative code reads as -1; writes use the canonical negative maximum. This
format can blend in the signed-normalized domain; logic uses only the existing ROP COPY profile.
Multisample transport uses the same raw R32_UINT dword path as the UINT/SINT variants.

The two-input ROP3 profile also accepts RGBA16 UNORM and RGB10A2 UNORM, masking each
result to the stored component width. Other logic-format combinations remain excluded.
The typed packed fragment export layout separates FP16, UNORM16 and SNORM16; all use
the existing raw packed EXP pair transport and expand only at the fragment boundary.
Dual-source blending uses MRT1 as source 1 for MRT0, in accordance with the native
translator. Restrict admission to one bound color target and require all four source-1
components; any unexpected MRT2-7 exports reject the draw. Blend bypass disables
the blend equation. Integer color exports, missing channels, general channel swizzles,
compressed attachments, and unsupported rounding/control modes remain out of scope.
The CPU and GPU fragment merger ABI is version 2.

#### Multisample RGBA8 color

The experimental adapter accepts resident, uncompressed RGBA8 UNORM attachments with two,
four or eight samples when coverage, exposed sample and stored-fragment counts agree. It
decodes the signed sample offsets from PA_SC_AA_SAMPLE_LOCS. The pixel's x/y parity within the
aligned 2×2 quad selects both the sample positions and the fixed AA coverage mask. A partial
mask must repeat its active sample bits throughout the 16-bit register field. Covered samples
are intersected with the fixed mask and any shader-exported mask. Interpolation and depth
evaluation use the matching positions while keeping the attachment sample indices. Fragment
shading can run once per pixel or once per covered sample under the full-rate candidate
described below. Eligible multisample depth/stencil uses the separate aspect transfer and
writeback paths below. Unequal EQAA, unverified alpha thresholds, and unsupported iteration or
input profiles retain native fallback.

The Vulkan device must support multisample storage images at the requested sample count.
A compute transfer reads each sample to an RGBA8 word and restores each word to its
corresponding sample. Staging is indexed by pixel then sample. All views, descriptors and
pipelines are created before rendering, and no image writes start until the full ordered
fragment merge succeeds. This preserves uncovered samples without a resolve or a sample-zero
copy. [AMD CIK 3D register reference](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/programmer-references/CIK_3D_registers_v2.pdf#page=46)

`SHADPS4_EXPERIMENTAL_VIRTUAL_GRAPHICS=1` opts into bounded triangle draw replay. It executes the
admitted shader stages and late merger on Vulkan compute, with CPU primitive assembly, clipping
and raster coverage. The adapter accepts 16- and 32-bit index streams, the eligible multisample
color and D16/D24S8/D32 depth/stencil profiles, and single-sample color and depth/stencil attachments. It
snapshots attachment contents before execution and uploads results after every private stage
succeeds. Rejected draws use the native path. PS4
topology and performance still require hardware comparisons.

### Depth and stencil with multiple samples

The adapter accepts equal-sample, late depth testing on resident, uncompressed depth/stencil
attachments under the admitted format and aspect conditions. A depth-aspect multisample view
provides integer pixel/sample fetches into the same pixel-major sample layout as color. The
merger tests each covered sample against its own stored depth. It uses the fragment shader's
depth export where enabled, applies the shader's sample mask, and updates the private copy
when guest depth writes are enabled. A shader-exported depth outside [0, 1] rejects the draw
before comparison against the stored depth. Color and depth upload wait for the full private merge.

The collector may omit shader execution for a packed fragment wave when every covered sample is
proven to fail the configured depth comparison using exact interpolated input depth and the
existing stored depth. This proof is limited to straight-line arithmetic/export programs with no
depth or sample-mask export, kill, writable resource, synchronization, alpha coverage, or
color-on-depth-fail behavior. It emits ordinary ordered sample events with empty color exports,
so depth-fail stencil operations and query results still pass through the late merger. The proof
can continue after a shader wave only when fixed-function depth writes are disabled, which keeps
the attachment snapshot stable across all waves. A wave with any sample that might pass executes
normally, and later waves are still checked against the unchanged depth snapshot. This optimization
reduces shader work inside the admitted late schedule; it does not implement hardware early depth
writes or claim to model early shader-side effects.

### Candidate Float32 polygon slope bias

The virtual triangle path applies a bounded slope bias before late depth admission. For each
post-clip triangle it computes `max(abs(dz/dx), abs(dz/dy))` in framebuffer pixels, multiplies
by the face-selected `PA_SU_POLY_OFFSET` scale divided by 16, adds the clamp only when nonzero,
and adds the result to linearly interpolated incoming depth. The clamp is symmetric. This path
is admitted only for Float32 depth, depth testing enabled, fill triangles, no shader depth export
or PositionZ read, no parallel polygon offset, and zero front/back constant offset. UNORM unit
scaling, parallel offset, point/line/rectangle modes, and shader-visible biased depth remain on
the native path. Invalid/nonfinite geometry or parameters reject virtual replay before merge.
The scale conversion follows the existing native Vulkan setup; the symmetric clamp and timing
are software candidates and still need CPU/Vulkan and PS4 game validation.

### Layer and viewport selection

The final pre-raster stage supplies RenderTargetIndex/Layer and ViewportIndex. Resolve both from
the original primitive's provoking corner, before clipping, topology expansion, or generated
vertices can change the corner numbering. Preserve the resolved values in replay primitives so
the same attachment plane and viewport are used by every child line/point and every clipped
triangle. A missing or out-of-range provoking value rejects the draw before fragment events;
non-provoking corners may carry different values. If one corner provides both the Layer and
RenderTargetIndex aliases, they must agree. Layer selects the private sample plane; viewport
selection happens before clipping and screen transformation. The provoking-corner rule is the
chosen candidate in `gpu_candidate_execution_design.md`; PS4 behavior for inconsistent exports
remains unverified.

For 2×, 4× and 8× depth writes, an attachment-only fullscreen draw reads the staging buffer
with `SampleId`, tests always-pass and stores depth. The pass loads existing depth and discards
unchanged samples. Validate backing usage, the writable depth view, the pipeline and descriptor
before merging. After merging, reject changed depth values other than positive zero or normal
numbers in [0, 1] before recording any color or depth updates. Combined D24S8 and D32S8 are admitted by the same resident-image contract. Sample the depth and stencil
aspects separately (the stencil fetch is unsigned integer), retain one U32 per sample for each
aspect, and reject unsupported sample counts or usages before issuing guest writes. A stencil
writeback uses old XOR new as the per-sample change mask. For each changed bit, a sample-rate
fullscreen pass discards samples without that bit and applies INVERT with a one-bit dynamic
stencil write mask. This takes at most eight passes, does not require shader stencil export, and
preserves untouched samples. Depth-only and stencil-only rendering bind their respective aspect
and load existing contents. Combined D24S8 and D32S8 depth writes use the actual attachment format.
The D16/D32 implementation and prior differential tests are present; this D24S8 addition has no
new differential test. Compilation, Vulkan validation, actual renderer capture replay, and
performance are not verified. D16/D16S8 use
a separate UNORM16 depth sample variant. D24S8 uses a separate UNORM24 variant: quantize with
round-to-nearest-even at `0xffffff`, retain the raw value in a U32 staging slot, validate its
range, and write it as value divided by `0xffffff`. D16 reconstructs the integer with rounded
normalized value times 65535 and writes it as value divided by 65535. The same stencil bit-mask writeback applies to
D16S8 where the format and sample count are supported. The D16 differential test enumerates all
65536 stored values at 4x MSAA and checks a selective update; the combined-format test checks
preservation of the other aspect. The arithmetic roundtrip and stencil XOR identity passed
independent CPU calculations, but Vulkan execution and the guest quantization rule are still
unverified. D24 multisample reads convert depth to float before reconstruction, so exact recovery
of every 24-bit stored value is not established; untouched-sample preservation may lose low bits.
Compression, HTILE, unequal sample counts and unverified guest behavior remain
outside admission.
[Vulkan SampleId](https://docs.vulkan.org/refpages/latest/refpages/source/SampleId.html)

### Centroid interpolation and full-rate fragment execution

Decode PA_SC_CENTROID_PRIORITY_0/1 (DWORD indices A2F5/A2F6). The active prefix
must be a permutation of the enabled sample IDs; invalid settings reject the virtual draw.
Track geometric coverage independently of the fixed per-pixel sample mask. AA_MASK_CENTROID_DTMN
chooses whether that mask participates in centroid selection (0: apply mask first, 1: apply mask
after selection). The candidate selects the first eligible sample in register priority order,
or the center for empty centroid coverage. Preserve this choice when splitting a pixel's coverage
into sample groups; per-lane sample locations retain the pixel parity. SPI_BARYC_CNTL remaps
center and centroid inputs independently for perspective and linear interpolation. Its
POS_FLOAT_LOCATION selects center, centroid or iterated-sample position for floating X/Y/Z/W.
POS_FLOAT_ULC is admitted for X/Y inputs; combined upper-left and Z/W is conservatively rejected.
Position W retains the existing replay convention and still needs hardware verification.

For equal-sample 2/4/8x MSAA admit DB_EQAA.PS_ITER_SAMPLES from zero through
log2(coverage sample count). Zero selects one pixel-rate invocation; a positive value `k`
selects `2^k` sample-frequency invocations. The candidate partitions sample IDs into equal,
contiguous groups in ascending order, intersects coverage per group, and uses the group's first
sample for sample-position VINTRP and fragment-position inputs. The original geometric centroid
choice is preserved. One private ordered transaction contains all sample groups; no attachment
commits until success. The quad budget includes additional sample groups. The intermediate
iteration-to-coverage grouping and representative sample are inferred, not captured. In each
sample-frequency iteration, sample-coverage input receives the lane's group-intersected coverage
mask. Shader mask export is evaluated against each stored sample bit during the ordered late merge,
before that sample's depth/stencil and color updates. The replay transaction only admits the late
merger schedule, so a masked sample cannot leave an early depth/stencil write behind. Mask width
must match the exposed sample count. Sample-frequency alpha-to-coverage is admitted under the
candidate rule below: each invocation derives the alpha mask from its own MRT0 alpha, then its
group coverage limits the emitted events. This rule is inferred and not PS4-verified. Also reject
ancillary input and unsupported
sample-position selection in pixel-rate MSAA. Exact guest
group packing, derivative behavior, full-coverage centroid selection and helper values are
not certified. The current implementation remains opt-in. See the CIK 3D register reference,
PA_SC_AA_CONFIG, PA_SC_CENTROID_PRIORITY_0/1 and SPI_BARYC_CNTL:
https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/programmer-references/CIK_3D_registers_v2.pdf

### Alpha-to-coverage

The late ordered draw path reads alpha from the typed MRT0 export (including expanded FP16),
intersects the generated mask with fixed and shader-exported masks, and gates the entire sample
event before depth/stencil or color writes. DB_ALPHA_TO_MASK enable and DB_SHADER_CONTROL
disable are both honored. Require equal coverage/alpha counts and pixel-rate execution. The
renderer uses the existing native-lowering candidate: `level=floor(clamp(alpha,0,1)*8*N)`, adds
the 3-bit pixel-parity offset before dividing by eight, and expands the covered count through
the EQAA sample-bit hierarchy unless `alpha_to_mask_eqaa_disable` selects low contiguous bits.
NaN produces an empty mask. Explicit threshold profiles remain available as a verification hook.
This reproduces the repository's native shader lowering but is not confirmed PS4 behavior. In
sample-frequency mode, each invocation's alpha derives a full candidate mask and the iteration's
group coverage intersects it before merger events are created. This extension is now admitted as
a candidate; compare it against PS4 exports before calling it equivalent.
Capture coverage bits and alpha around every threshold for 2/4/8x, all offsets and round
settings, mask export and partial coverage. Missing MRT0 alpha and mismatched sample counts still
reject the draw.

### Point and line primitives

The input planner supports point lists, line lists and line strips, including index reuse,
restart and provoking vertex selection. The experimental direct VS renderer admits a restricted
single-sample profile: point sizes use the `PA_SU_POINT_SIZE` minimum/maximum fields in candidate
eighth-pixel units, line width uses the `PA_SU_LINE_CNTL` eighth-pixel value up to 64 pixels,
subpixel point and line endpoints. The implemented stipple candidate decodes the GFX7 16-bit
pattern, repeat count and bit-order fields, carries them through a versioned CPU/Vulkan raster ABI,
and masks CPU and GLSL coverage identically. A line sample uses its directed major-axis pixel step,
with the clipped segment start as phase zero; all-zero and all-one patterns naturally produce no
coverage and solid coverage. `AUTO_RESET_CNTL=EACH_PRIMITIVE` is the only admitted phase mode;
`NEVER`, `EACH_PACKET` and the reserved value remain rejected. Fractional accumulation, nonzero
PA_SU reset, diamond adjustment and full-length expansion also remain rejected because their
phase/state behavior is not modeled. Wide-line coverage expands the existing line-diamond interval by half the decoded
width; endpoint and MSAA tie rules remain candidate behavior. Shader point size is clamped to the
decoded range before coverage and sprite
coordinates are built. Point-sprite components use the selected S/T/constant mapping and the
configured top orientation. Points outside the homogeneous frustum or enabled user clip planes
are discarded. Lines are clipped in homogeneous space before their subpixel endpoints are
projected.
Axis-aligned lines keep the half-open rectangle rule.
Diagonal lines test each sample against the transformed diamond with fixed-point rational interval
comparisons; a strict interior intersection counts, and the last-pixel bit selects a terminal-only
boundary hit. The separate interpolation basis retains clipped endpoint attributes and allows
extrapolated helper values. Both use the same ordered late merger and transactional fallback. This
is a candidate until captured on PS4. Direct-VS triangles and non-tessellated GS triangle strips
in polygon mode independently select Fill, Line, or Point for each face. Line emits the ordered
perimeter of the clipped polygon, while Point emits its clipped perimeter vertices through the
existing bounded point-size/sprite path; the other face remains filled. Original vertices reuse
their stage outputs. Synthetic clip vertices are materialized once from the clip basis, including
position, enabled distances, point size and common written parameters, under the draw vertex limit.
Face orientation is classified before line edges or point vertices are emitted. When
`use_vtx_edge_flag` is enabled, VS-to-GS and final-stage MISC.y must be canonical float 0 or 1;
after strip assembly the starting vertex flag decides whether its outgoing edge is emitted. The
Face culling uses the clipped original triangle's winding before face mode expansion. Flat
fragment inputs read the original provoking output even when expansion omits that vertex.
Missing/out-of-range provoking-corner viewport indices and synchronized stages reject. The original
face classification is carried to generated line/point fragments for `FrontFace`, stencil-face
selection and ordered merger events. Direct TES triangle
output uses the same face-selected replay after tessellation; TES line/point primitives pass
through unchanged. TES MISC.y is captured as a canonical 0/1 edge flag and can feed both
TES-only clipped polygon-line replay and the input edge flag of a following geometry stage.
Synthetic clip-plane boundaries have no source edge flag and are omitted; clipped segments on
original edges inherit their source TES flag. This remains a candidate until PS4 comparison
confirms the TES export encoding and GS strip edge association.
For clipped polygon line mode,
an edge segment inherits the flag of its original outgoing edge when both clip-basis endpoints lie
on that edge; a synthetic clip-plane boundary has no original outgoing edge and is omitted. The
mapping is explicit but still awaits PS4 validation. A primitive with one common
provoking-corner viewport index selects that entry for face classification and later rasterization.
The provoking-corner layer index is retained through generated lines and points. The GS
strip flag-to-edge association is inferred.
Point-size units, rounding and clamp order, point-sprite
orientation, exact line tie handling, subpixel snapping, wide-line caps, MSAA tie behavior, and
GS-produced points/lines remain unverified or unsupported. Tessellation routes the existing
reference isoline geometry to point/line replay and accepts point output for isoline, triangle and
quad domains; isoline factor slots use the two factor words at offsets 0 and 4. A GS following
tessellation receives the selected topology's 1/2/3 input corners. These factor-buffer and topology
choices remain candidates until PS4 captures and game traces confirm them.
Direct-VS point, line-list/strip and triangle-list/strip/fan replay, direct TES triangle output,
and GS point/line-strip/triangle-strip output (including GS after tessellation) consume MISC.z as
a candidate vertex-kill flag: canonical float 1 removes each assembled primitive that references
that final-stage vertex, while 0 keeps it. Shader execution and its already recorded side effects
still occur. Direct TES kill is limited to triangle-domain output; TES point/line output without GS,
unsupported topologies, noncanonical flag values, MISC.z layer selection and synchronized draws
whose participant set would change reject. The flag polarity and primitive removal granularity
remain inferred rather than PS4-captured.
Capture coverage, winding, flat/linear/perspective attributes, depth, endpoint behavior, primitive
restart and wave membership for these cases. CIK register reference: PA_SU_POINT_SIZE,
PA_SU_LINE_CNTL, PA_SC_LINE_CNTL, SPI_INTERP_CONTROL_0.

### Enhanced quality antialiasing

Decode scan coverage, depth anchors, exposed coverage, pixel-shader iteration, export-mask width
and stored color fragments as separate quantities. Keep coverage bits in raster order and carry
the per-pixel coverage-to-fragment map with the color storage. An entry can reference a stored
fragment or represent an undefined sample. The map is part of the attachment state and must be
snapshotted, validated and committed with color. A pixel-ordered set of blend events updates mapped
fragments and coverage together. Resolve, texture reads and depth-anchor tests consume the same
map instead of treating coverage IDs as Vulkan attachment sample IDs.

The reference implementation in fragment_eqaa.h now decodes the independent register counts,
explicit packed slot maps (entry width and undefined code supplied by the profile), and models
independent physical color fragments and depth/stencil anchors. Coverage-weighted resolve uses
the explicit color mapping and rejects undefined slots. Atomic reassignment accepts an explicit
next mapping plus logical writes, checks aliased slots for conflicting values, preserves unused
physical bytes, and publishes neither aspect if either fails. These operations do not infer the
hardware allocation/eviction policy or FMASK tiling. The renderer now stages physical depth and
stencil using their own anchor count, expands each coverage sample through a candidate
nearest-position anchor map, and feeds the expanded logical samples to the existing ordered
merger. The candidate uses the first A sample locations as anchor positions, chooses the nearest
squared-distance anchor per pixel parity, and breaks ties toward the lower anchor ID. A one-anchor
depth surface uses image copy instead of the multisample transfer kernel. After merging, all
ordered fragment events update one logical sample and immediately propagate its depth/stencil to
other coverage IDs sharing that anchor. Later events therefore test against the earlier physical
anchor update. A final consistency check rejects any aliased values that disagree before writeback.
Color planes with a raw FMASK address, including unequal fragment counts, now import the packed
per-pixel map, stage the image at the physical fragment count, expand coverage through that map,
and compact color classes back to physical slots after merging. The existing candidate allocator
preserves slots where possible, keeps the most frequent resulting colors when slots are
insufficient, and breaks ties by first
coverage ID. It rewrites the updated map and tiles the full FMASK range back through the new buffer
tiler. This path requires readable FMASK bytes and the supported 1D-thin or 2D-thin metadata layout; undefined
FMASK entries, compressed color metadata, CMASK, DCC, depth HTILE and unequal exposed-color counts
still reject. These allocation, tile-layout and writeback choices remain candidate policies pending
PS4 evidence.

The first PS4 comparison needs identical overlapping triangle draws with 8 coverage samples,
4 depth anchors and 4 stored color fragments. Capture the AA registers, per-sample coverage exported
by the shader, color, FMASK and resolved output before and after each draw. Repeat with sample
locations permuted, depth enabled and partially covered pixels that previously shared a color
fragment. Those results determine reassignment order, undefined-sample behavior and depth-anchor
selection. The virtual renderer now admits only the bounded candidate profiles above; PS4
comparison is still required before treating them as verified behavior. [Mesa GCN EQAA register
and FMASK notes](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/refs/heads/upstream/main/src/gallium/drivers/radeonsi/si_state.c)

#### PS4 Base and Neo capture matrix

| Run | Draw sequence | Capture and comparison |
| --- | --- | --- |
| Baseline | Clear, draw A, then draw overlapping triangle B. Use unique flat colors, disabled blending and controlled 8-coverage / 4-depth-anchor / 4-color-fragment state. Run A and B in both orders. | At clear and after each draw, record the AA registers, sample positions and masks, Color Buffer bytes, FMASK bytes and resolve output. Compare pixels covered by neither, either or both triangles. |
| Slot reassignment | Move B through subpixel offsets so it covers successively more of the samples already assigned by A. Repeat with permuted sample positions. | Compare per-pixel FMASK transitions, reused and untouched color slots, undefined samples, and the contributions to resolve at the same pixel. Retain raw data and the decoded mapping. |
| Depth anchors | Replay the overlap with depth writes enabled and depths chosen so A, B, or both pass. Include a stencil-marked run where available. | Capture depth and stencil alongside color and FMASK. Check which coverage samples share an anchor and which fragment updates survive. |
| Native and virtual comparison | Replay the captured register state and draw sequence on a Wave64 GPU and on GTX 1660 Ti. Keep cases where the two PS4 models differ as separate profiles. | Compare sample coverage and per-stage outputs before attachment merge, then color, FMASK and resolve. Synthetic reference tests exercise explicit maps. Only the console capture establishes slot assignment, raw layout and observable results. |

### Software binary64 arithmetic and comparison

Virtual execution now lowers plain register-pair VOPC binary64 quiet comparisons and
finite binary64 ADD/MUL/TRUNC/CEIL/FLOOR/RNDNE, without shaderFloat64 or shaderInt64.
The stage FP64 rounding/denormal register fields are supplied separately from FP32 and
included in the virtual compute code cache key. For comparisons the integer ordering key
handles signed zeros, infinities, NaNs and input denorm flushing; the 16 predicates map to
less/equal/greater/unordered bits, and CMPX updates logical EXEC as well as VCC. Signaling
CMPS and exception-state updates, constants/modifiers, non-VOPC compare forms remain gated.
The arithmetic reference uses 53-bit significands with three guard/round/sticky bits; multiply
forms the full 106-bit product in four little-endian U32 limbs. Only the final rounding uses
the requested mode. Input and output denorm controls are independent. Both the serial and
cooperative dispatches can execute this path; cooperative currently delegates the instruction
to the serial wave step. Nonfinite arithmetic operands reject the private replay before writes.
The new micro-op ABI is 55. The scalar path also implements immediate multiply, signed first-bit
scans and 64-bit bit set/clear without altering SCC where not written by the guest operation.
Capture actual PS4 Base/Neo modes, signed scan all-sign-bit cases, pair aliasing, SCC, FP64
subnormal/overflow/tie behavior, NaN classification and VCC/EXEC across lane 31/32. Differential
CPU/Vulkan tests are authored. FMA, reciprocal/divide/sqrt, width conversions and general source
modifiers still need implementation and verification. `V_CLREXCP` and `TRAPSTS.EXCP[8:0]` now
have wave backing in CPU/Vulkan execution; individual exception sources and trap delivery remain
unimplemented, so status reads after FP or memory operations fail closed until the next clear.

### FP64 conversions, fused operations and restricted division

The diagnostic CPU and GLSL reference paths now accept finite width conversions
(I32/U32/FP32 with FP64 in either direction), explicit FP32/FP64 mode fields,
and fused binary64 multiply-add using a 106-bit exact product aligned in 128-bit
limbs. The product is not rounded before the addition. The reference quotient
uses integer long division. V_RCP_F64 is a numerical candidate, not an
assertion about the guest approximation table. DIV_SCALE uses the published
GCN exponent branches for normal operands: F32 compares numerator and
denominator biased exponents at a 96-step gap and adjusts the selected input
by 64; F64 uses a 768-step gap and a 128-step adjustment. The low-numerator
and high-denominator branches are included, and VCC is set from the absolute
exponent gap. DIV_FMAS with VCC set applies the fused result's exponent
adjustment before its single final rounding: ±64 for F32 and ±128 for F64,
selected by whether the addend magnitude is at least one. With VCC clear, it
uses the unscaled fused operation, including the existing candidate handling
for NaN, infinity, invalid infinity-times-zero and opposite-signed infinite
addends. The scaled path requires normal operands because the exponent
adjustment is defined for that path; the unscaled path can pass exceptional
values to the fused evaluator. CPU and GLSL implement these same candidate
rules. This follows public GCN/Vega descriptions plus the IEEE exceptional
behavior of the existing FMA evaluator; it is not confirmed PS4 behavior.
Denormal and nonfinite DIV_SCALE inputs, and scaled results that leave the
normal range, remain rejected.
DIV_FIXUP now uses the public operand-sign distinction: denominator-zero and
denominator-infinity results use `sign(S0) XOR sign(S1)`; numerator-infinity
and numerator-zero results use `sign(S1) XOR sign(S2)`. For finite nonzero
inputs the S0 candidate, including its sign, is retained; a NaN candidate is
repaired by the integer divider. CPU and GLSL apply the same rule after MODE
input flush. The NaN priority and canonical invalid-pair result are also
implemented. These are public-GCN candidates, not PS4 observations. Guest exception-bit updates
and trap behavior remain unverified; currently affected status reads fail closed as described above.
See the [Vega DIV_FIXUP operand and result rules](https://docs.amd.com/api/khub/documents/7wRUzLpZ~JcaXrupC32ZVA/content#page=169).

The FP64 DIV_FIXUP path uses the same signed zero/infinity and candidate
selection rules as FP32 while retaining 64-bit NaN payload width. The public
Vega and GCN descriptions agree on the large-gap denominator adjustment in
DIV_SCALE. Other finite-normal scale branches follow the GCN reference formula
and remain PS4-unconfirmed; exceptional DIV_SCALE inputs remain outside
admission.
[Vega scale rule](https://docs.amd.com/api/khub/documents/7wRUzLpZ~JcaXrupC32ZVA/content#page=171)
[GCN 1.0/1.1 scale description](https://github.com/CLRX/CLRX-mirror/wiki/GcnInstrsVop3#v_div_scale_f64)

Capture PS4 Base/Neo RCP results near significand boundaries, division macro
sequences including VCC, scale selection, zero/subnormal/overflow cases,
conversion saturation, NaN policy and all rounding/denorm modes. Compare exact
bits and masks with the GTX 1660 Ti reference backend. Do not broaden normal
routing on the basis of the mathematical RCP candidate alone.

### DPP and SDWA

The DPP adapter retains the raw control and FI in the decoder. Supported
flag-free VOP1/VOP2 operations use a logical 64-lane source snapshot, quad/row/
wave permutations and row/bank masks. Inactive, out-of-range and bound-control
behavior are explicit; FI and flag-writing operations are rejected. SDWA
extracts byte/word fields, applies supported sign extension, and implements
PAD, SEXT and PRESERVE for selected flag-free integer operations. ABI 77
also accepts finite FP32 add, subtract, reverse subtract and multiply with
full-dword selectors, source ABS/NEG and the stage FP32 mode. FP32
sub-dword selectors, output modifiers, flag-writing forms and unknown
encodings still reject. A compiled DPP or SDWA operation can select normal
virtual Compute on hosts without the native Wave64 and int64-atomic path,
subject to the existing dispatch admission and resource checks. FP16 VOPC forms
additionally accept SDWA word0/word1 selection, source ABS/NEG, and VCC or
SGPR-pair predicates; both execution paths select the half before denorm
handling and preserve the logical Wave64 mask.
Virtual DPP VOP1/VOP2 and DPP VOPC now honor FETCH_INACTIVE by sourcing a valid
inactive Wave64 lane when its VGPR is defined; invalid or undefined lanes still
follow bound-control behavior or reject. Native translation continues to use
virtual execution for non-identity DPP permutations.
See [AMD's GCN SDWA instruction format](https://gpuopen.com/download/GDC2017-Advanced-Shader-Programming-On-GCN.pdf#page=66).

Native translation can eliminate the DPP permutation in a plain V_MOV_B32
when the quad selector is the identity and every row and bank is selected.
An executing destination always sources itself, so neither inactive fetch
nor a boundary condition changes that read. Native integer SDWA uses the
selected operands before V_CNDMASK_B32 reads VCC or V_MBCNT computes a
guest lane count. Destination selection applies after the result.

Capture all DPP controls on sparse EXEC and partial waves, especially lanes
31/32 and 63, bound-control behavior, inactive sources, row/bank masking and
aliased registers; capture SDWA signed extraction and destination merge.
Extend the profile only after the hardware contract is verified.

### Wide integer and dynamic register semantics

Inline 64-bit constants retain raw bit identity and FP64 sign modifiers use
explicit operand token bits. Wide integer comparisons cover signed/unsigned
relations and CMPX EXEC updates; shifts mask the count to six bits and MAD
models unsigned carry or signed overflow in VCC. No new typed IR opcode was
introduced. The relative-move micro-op resolves M0 once per wave; ordinary
SGPR/VGPR indices are checked before addition and writes. Scalar pairs require
even base/offset, scalar moves ignore EXEC, vector moves preserve inactive
lanes. Undefined M0/source and out-of-range dynamic indices reject; special
register and immediate forms are outside this candidate. Actual per-shader
allocation-specific limits and dynamic resource descriptor resolution remain
open. Compare M0 overflow, pair alignment, allocation boundary behavior,
SGPR and VGPR aliases, empty EXEC and lane 31/32/63 on PS4 Base/Neo.

FP32/FP64 CLASS and CMPX_CLASS classify original IEEE bits into ten classes
using the explicit mask operand; no denormal flush or native FP64 conversion
is used. Capture NaN payload/signaling behavior, denorm modes, VCC and EXEC.
### Scalar guest address resolution

ABI 70 implements the five SMRD `S_LOAD_DWORD*` widths using a 64-bit SGPR
base. The 8-bit immediate supplies a dword offset and an SGPR supplies a byte
offset. The executors align the sum down and resolve the complete read within
the buffer snapshot, independently of EXEC. Addresses outside the emulator's
40-bit buffer aperture, reads without a containing snapshot, conflicting
backing, and undefined address operands fail before any destination changes.
The literal form still requires a confirmed offset unit.

ABI 72 discovers constant ranges and buffer or image descriptors in the
invocation-independent scalar prologue. Resolve each load in instruction
order through the GPU-visible buffer cache. A pointer loaded by the prologue
can address a subsequent read. The prologue can follow forward branches
with a defined scalar condition and read through a linear, read-only buffer
descriptor using `S_BUFFER_LOAD_DWORD*`. Both private execution paths replay
the original instructions against the captured ranges. A later resource
operation must match an admitted descriptor for its SGPR slot. Record the
four descriptor words at each reachable buffer instruction in the scalar
prefix. An SGPR tuple reused for a different buffer can bind both descriptors
without aliasing their storage. Complete discovery tracks writes per
descriptor. Partial discovery keeps conservative slot-level write tracking,
and both executors reject mutations of read-only snapshots.

If uniform discovery stops and the dispatch supplies workgroup IDs, replay
the scalar prefix for each distinct enabled ID tuple within the raw table
budget. Seed those registers with the same layout as GPU execution. Combine
the resulting buffer descriptors and coalesce the bytes read during
discovery. The renderer reads indirect dispatch dimensions through the
GPU-visible buffer before this step. Images capture the descriptor at its
use site and require one consistent descriptor per slot across the dispatch.

Compute merges constant reads with overlapping raw snapshots and rejects a
merged range containing writes. It compares the data used during discovery
with the private GPU snapshot before committing any writes. Experimental Draw
owns the constant bytes in the stage snapshot, checks overlapping raw
buffer snapshots for identical bytes, and rejects framebuffer aliases.

GDS has its own binding and address space. For the admitted Compute read
form, order a transfer from the renderer's GDS backing before replay and
reuse that copy across the dispatch's private batches. Each wave checks
the byte interval in M0, then adds the VGPR byte address and instruction
offset within that interval. ABI 85 extends indexed dword GDS stores
to multiple waves in a single workgroup. The renderer orders writeback
through the same Vulkan scheduler as PM4 GDS copies. The private
snapshot carries a per-dword wave access mask and barrier generation.
Cross-wave read/write or write/write conflicts in the same generation
reject the dispatch. Admission uses a full workgroup barrier immediately
following `S_WAITCNT lgkmcnt(0)`, with no branch that enters the barrier
directly. GDS atomics, cross-workgroup writes and queue operations still
require their own guest ordering contracts.
`DS_ORDERED_COUNT` performs one add or swap per active guest wave using the
first active lane's value and broadcasts the pre-operation counter value to
all active lanes. `wave_release` releases the current ordered operation without
advancing the software wave-order cursor; `wave_done` (which requires release)
retires that wave's slot and advances the cursor. The current software
candidate treats OFFSET0 as the GDS byte address and orders workgroup
waves/graphics participants by construction order. Public LLVM/Mesa sources
indicate M0 participates as an ordered wave ID, but its PS4 mapping and its
relationship to the counter address remain unverified. Ordering across
independent workgroups or queues also remains PS4-unconfirmed.
Image and metadata aliases are excluded from the scalar buffer-cache provider.
Wave-dependent, control-flow-dependent and otherwise unresolved descriptor
bindings fall back when the transaction cannot satisfy a lookup.
See [Sea Islands SMRD sections 7.1 and 7.2](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/sea-islands-instruction-set-architecture_0.pdf#page=58).

### Native wide LDS admission

Native Compute B96/B128 records the original byte address before emitting the
typed U32 transactions. After the Compute prologue and CFG edges are in place,
a forward dataflow pass proves the address and M0 at each recorded access.
A worklist revisits loop headers as backedge facts become available. At a
join, keep an SGPR, VGPR, or M0 fact only if the incoming paths agree. Track
whether EXEC is known to enable all invocations. With unknown EXEC a vector
write kills its previous fact unless the value is unchanged. Relative writes
kill VGPR facts. Pre-SSA temporary facts stay local to their block.

Addresses may be exact nonnegative affine expressions over local invocation
coordinates with checked 32-bit addition, constant scaling and shifts. For up
to 1024 invocations, the analysis also evaluates exact per-coordinate tables
for bitwise AND/OR/XOR and nonconstant products. It rejects arithmetic
overflow and checks sorted address spans for overlap when a table is used.
Require a constant M0, 16-byte alignment for the entire coordinate domain,
full-span bounds against both M0 and the allocation, and a register tuple
inside the known allocation. For stores, sort the active coordinate axes by
stride and require each stride to separate the entire lower-stride span.
A failed proof stops native compilation before the IR is optimized or emitted.
Unmodeled and loop-variant expressions, branches back to the entry prologue,
allocation-edge behavior and unverified misaligned transactions still need
separate handling. GDS and graphics retain separate execution contracts.

### Native narrow LDS admission

Compute B8 stores and I8/U8/I16 loads use a proven effective address,
including natural alignment, M0, and the workgroup's LDS allocation. The
entire host dword must fit in both bounds. B16 stores and U16 loads use
the same proof when the host lacks the explicit 16-bit workgroup layout.
With one invocation the translator
uses a typed U32 load and bitfield extraction or insertion.

With multiple invocations, the restricted packed path requires every LDS
access in the shader to use this lowering. Enumerate the exact address
for each invocation and track access to each guest byte across all sites.
Reads may share bytes. A byte that is written must have only one accessing
invocation, even across branches or iterations. The host uses atomic AND
and OR to update the relevant bits and atomic OR with zero to read the word.
A different invocation can access a different byte in the same host word
without losing either update. No other invocation can observe the transient
cleared bits of the two-operation store under the byte ownership proof.

The shader can still use the virtual Compute path for admitted cases outside
this proof. Mixed-width transactions with ordinary LDS, communication
through a byte written by a different invocation, GDS and Graphics require
separate implementations or existing fallback contracts. No virtual ABI
change is required.

### Virtual sampler custom border tables

Custom floating-point sampler borders are captured from `TA_BC_BASE` into a
read-only `SamplerBorderTable` resource when a virtual program samples an
image. The table is bounded to 4096 four-word entries, aligned to four words,
and is excluded from writable and image aliases before replay. The CPU and
Vulkan reference executors validate the table index and finite RGBA words,
then use the selected component for all out-of-range taps, including layer
edges. Custom borders admit fixed-size formats handled by the storage codec,
identity physical channel selection, and masks contained in the format's
component count. The resource is immutable in parallel read-only dispatches
and uses the same raw-buffer header ABI as the other virtual resources. For
admitted 1D, 2D and array depth comparisons, each out-of-range tap compares
the reference value with the table's red component before filtering; 1D-array
layers remain nearest-selected. Custom red borders outside the admitted
normalized depth range are rejected. 3D depth comparison and all 1D gathers
remain rejected by the sampler profile.

Sampler address modes 3--7 are replayed explicitly: mirror-once reflects the
integer tap, half-border modes clamp the Q8 coordinate to the texel edge, and
volume Z filtering selects its own point or linear interpolation. Gather and
offset combinations that would observe an unmodelled prefilter border are
rejected before any destination register is changed.

Nearest half-border samples now use the same clamped Q8 coordinate and
per-tap border lookup as linear samples. At the upper edge an exact boundary
tap can select the border texel; the lower half-texel clamp selects the edge
texel. Gather and explicit-offset combinations remain rejected for these
modes until their prefilter footprint is characterized. This is a candidate,
not a PS4-verified rule.

### Virtual point-sprite interpolation

For point-list replay, `SPI_INTERP_CONTROL_0` is decoded into the guest's
zero/one/S/T/attribute selectors. Pixel-rate MSAA uses the pixel center for
sprite coordinates while coverage still uses each configured sample position.
Sample-rate shading uses the selected sample group's first configured position
for sprite coordinates; this candidate mapping has not been verified on PS4.
The fragment compiler redirects
only the original adjacent I/J interpolation pair to private S/T VGPRs,
rejecting dynamic control flow or intervening vector writes that could change
the pair. S and T are populated from the clipped pixel rectangle with the
guest top-origin bit, while constant sprite components are materialized in the
interpolation context. The clamped point-size rectangle is shared with point
coverage. Geometry/tessellation combinations remain gated by their existing
stage and output-layout admission.
