# Guest tessellator and domain-wave builder detailed design

2026-12-04. Design-only continuation of gpu_tes_compute_replay_design.md. User selected full logical Wave64 TES compute fallback. The software structure is specified now; uncertain guest hardware parameters are isolated, not prerequisites for writing the design. No production source edits. Distinguish a selected candidate for validation from certified PS4 behavior.

## 1. Sources and confidence
- AMD US8854374B2, description around Figs 5-10, https://patents.google.com/patent/US8854374B2/en : sectional traversal across adjacent levels, coordinate-based reuse with limited history; example h=3 and reuse depth=14. These are embodiments, not measurements of Liverpool or Neo. Example counts in patent do not constitute expected counts for our candidate. Do not reproduce patent figures as if tested. Patent status/legal applicability requires review before copying any claimed algorithm; design uses independent reference geometry and replaceable traversal.
- AMD JP5657671B2, description of modules 704/706/708, Figs 8-9, https://patents.google.com/patent/JP5657671B2/en : fixed-point coefficient processing, inner/outer edge streams and ring connectivity. Distinct earlier embodiment; not evidence it and the later walk pattern coexist in PS4.
- AMD US9390554B2, description around Fig. 3, https://patents.google.com/patent/US9390554B2/en : HS output residency and DS wave routing can depend on tessellation thresholds. CU routing occurs at wave granularity in the described embodiment; no exact guest lane packing rule. Do not infer that all patches remain in the same CU or that same-CU implies same wave.
- Mesa Asahi tessellator.cl, https://sources.debian.org/src/mesa/25.0.7-2~bpo12%2B1/src/asahi/libagx/tessellator.cl/ : floatToFixed, ComputeTessFactorCtx, PlacePointIn1D, triangle/quad/isoline generation, index stitching and count/fill. Public reference for baseline geometry and boundary cases. Not a PS4 implementation. Review licenses/notices before code reuse, no code copied in this design.
- Vulkan tessellation specification https://docs.vulkan.org/spec/latest/chapters/tessellation.html and Microsoft D3D11 tessellation https://learn.microsoft.com/en-us/windows/win32/direct3d11/direct3d-11-advanced-stages-tessellation : baseline API geometry semantics, not guest packing.
- Main baseline 8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1: regs_vertex.h defines LsHsConfig (num_patches, input/output CP count fields), TessellationType (Isoline=0, Triangle=1, Quad=2), TessellationPartitioning (Integer=0, Pow2=1, FracOdd=2, FracEven=3), TessellationTopology (Point=0, Line=1, TriangleCw=2, TriangleCcw=3), TessFactorClamp (hs_max_tess, hs_min_tess); regs.h stores these. runtime_info.h includes offchip_lds_enable, LS/HS stride, hs_output_base, tess modes. info.h ReadTessConstantBuffer obtains guest constants; hull_shader_transform.cpp:706 includes OffChipTessellationFactorThreshold. Capture these raw values; exact guest clamp/threshold interpretation still requires validation. Pow2 added to design scope; earlier three-mode list incomplete.

## 2. Interfaces and ownership
GuestTessellator = FactorProcessor + DomainGenerator + PrimitiveAssembler + TessellationWalker; VertexReuseBuffer and DomainWaveBuilder act on emitted primitive stream. VirtualWaveExecutor consumes WaveRecords only, not factor math or VGT internals. HostCapabilities must not change the guest topology model. Base and Neo guest profile keys are distinct.
Proposed logical contracts (not final C++ storage layouts):
- TessInput: PatchRecord identity (draw/subdraw/instance, global and VGT-local patch IDs); raw edge[4], inner[2], written masks and original guest bits; domain/partition/output modes; min/max clamp bits; patch resource residency/epoch, group and boundary metadata.
- TessProfile: version, guest variant, factorRules, coordinateRules, connectivityRules, walkRules, reuseRules, packingRules, residencyRules; evidence per field. Defaults are candidate-only. Model hash in cache and diagnostics; no hardware vendor branch.
- FactorPlan: valid/cull state, processed factor bits, per-edge segment counts, spacing context, interior ring/center plan, conservative maximum counts. Unknown definedness not implicitly zero.
- DomainPoint: stable patch-local point ID, fixed U/V/W representation or raw coordinate bits, edge/ring identity and occurrence metadata. DomainMesh: point table and canonical ordered vertices per primitive; connectivity orientation not changed by traversal.
- PrimitiveEvent: stable guest-candidate primitive ordinal, patch identity, oriented point references, provoking slot; traversal may reorder primitive events but must preserve the chosen canonical connectivity. DomainInvocation is allocated per reuse miss, not per unique mathematical point.
- ReuseEvent: point key, hit/miss, prior/new output slot, eviction reason. WaveRecord = logical slots[64], valid and initial EXEC (separate), wave scalar context, admitted invocation refs, residency group and evidence. ReplayPrimitive references invocation output slots, not domain point IDs.
- PlanStatus: Verified, Candidate, Unsupported. For Candidate choose deterministic policy for CPU/diagnostic validation; strict production path requires evidence or explicit later compatibility policy approval, not silent fallback.

## 3. FactorProcessor and DomainGenerator
Use reference geometry route first, not a new unverified mathematical tessellator. CPU oracle and GPU implementation independently compared using serialized input/outputs. Initial coordinate candidate uses fixed-point fractional width 16, round-to-nearest candidate and explicit intermediate integer widths based on Mesa reference. Keep conversion, reciprocal, rounding and edge/corner handling replaceable. No assumption of PS4 bit-exactness. FactorProcessor:
1. Read written bits and raw floats, classify finite/NaN/infinity/zero/sign before conversion. Apply relevant outer-factor culling and per-mode bound/clamp order according to selected reference policy; keep guest register clamps separate. Never cast NaN/overflow to integer.
2. Normalize spacing mode. Integer uses ceiling of clamped valid factors in baseline reference. Fractional odd/even use respective parity and fractional point placement; do not merely round and place uniform points. Pow2 candidate rounds upward to a power of two within limits; exact order of clamp/rounding and guest support unverified. Mark Pow2 not certified rather than silently mapping to integer.
3. Compute edge spacing contexts and interior factors with reference-compatible rules, including minimum-factor corner cases. Isoline density and line detail handled separately. Evaluate shared-edge in canonical orientation; reverse indexing for opposite edge, keep exact same fixed coordinate values. Transform to domain coordinates; triangle barycentric W construction follows selected precision.
4. Generate domain with outer boundary then interior ring/center cases. Triangle rings, Quad rectangular rings (including collapsed center line), Isoline independent lines (density vs detail). Use reference stitch between unequal edge counts, not regular grid or arbitrary fan. Support point, line and winding-qualified triangle output using legal domain/mode combinations. Use independent reference output for differential tests. Store geometry point IDs and orientation independent of traversal; validate legal index bounds, reference counts, boundary matching, degenerate behavior and all written attributes.
5. Count/fill uses identical factor plan and immutable inputs. Allocate bounded sizes with checked 64-bit arithmetic. Avoid fixed 4225-point/8192-primitive bounds as universal PS4 limits: validate actual domain, mode and hardware constraints, include repeated invocation and generated index counts. Factor cull produces no events. GPU-produced factor counts must be resolved without stale CPU reads.

## 4. Traversal and reuse candidate
Select reference geometry mesh generation for initial model, then a deterministic traversal policy, independent of connectivity. ReferenceOrder = retain generator order. SectionOrder candidate = classify primitives by domain section and adjacent levels, choose deterministic local traversal keys; explicit per-domain section boundaries, center cases, tie handling must be implemented/tested against chosen reference, not claimed exact AMD patent walk. Start with ReferenceOrder for arbitrary nonuniform/fractional domains until SectionOrder is specified/tested. For uniform integer Quad diagnostic prototype use three-row bands: y0=0,3,...; for each x, visit y in band; emit two oriented triangles per cell. This is our independent locality experiment, not actual patent or PS4 geometry. Triangle/Isoline traversal starts from reference order. Keep original guest-observable primitive ordinal separate; reorder only under verified order semantics or explicitly in candidate model.
Reuse candidate: per patch/resource epoch FIFO of last R newly admitted vertices, hit by exact fixed coordinate/point identity within patch, no refresh on hit; key includes patch/instance and relevant shader input context, no cross-patch reuse; capacity R=14 candidate based on public example, compare R=0/4/14/32. True hardware age metric, hit refresh, buffer resets, boundary scope and reuse semantics unknown. On miss assign unique InvocationId and output slot; push into wave builder, record eviction, and generate replay indices. A hit retains prior invocation result even across waves if allowed by cache; never overwrite live replay output when cache evicts. Reuse may change observed effects/membership; not assumed safe for arbitrary shaders.
For production design keep alternate FIFO/LRU/distance-on-events policy as enum with version, explicit reset events. Do not tune to visual outcome and claim accuracy. No title-specific special casing. Candidate primitive order and reuse evidence needed when observable.

## 5. Wave packing and CU model
Select deterministic initial candidate: one patch at a time in draw/instance order, consume newly admitted domain invocations in traversal order, fill low slots 0..63, flush on patch end (no cross-patch packing by default), group end, instance/subdraw end, or residency context change. Initial valid mask is occupied slots; initial EXEC=valid as candidate only. Empty waves not dispatched. Candidate uses full capacity 64; no applying VS_HALF_PACK automatically to TES. Alternative allow cross-patch packing only within compatible execution/resource context and explicit policy; separate patch-local and global identity. Invariant: every admitted invocation appears exactly once in waves, every primitive references correct emitted output slot, no duplicate execution on hit, no lost partial tail. A different lane order, fill/flush rule or reuse policy may alter shader behavior; candidate explicitly unverified.
DomainWaveBuilder handles wave membership before physical scheduling. Routing model receives wave, associated patch group, HS residency, threshold settings and guest variant; returns logical residency requirements, not a physical host CU number. For on-chip patch data preserve same guest LDS context/access and relative patch ID. For off-chip, backing storage can be shared with distinct guest addresses and synchronization; preserve guest layout/aliasing and effect order. Patent threshold routing is a candidate separate from membership; do not use speculative threshold value. If all needed data and observable state replicated equivalently, host workgroup placement arbitrary. If shader observes HW IDs, barriers, shared aliasing or relative patch positions, explicit guest context required. Do not duplicate guest side effects.
VirtualTES consumes 64-slot records, maps to any supported P physical workers, maintains full guest registers/masks/collectives; never split logical wave to separate physical reductions without combining results. Compute export and native replay per previous design. A candidate profile must never pass strict equivalence solely because its outputs look reasonable.
Implementation ordering for later authorized product work: build CPU oracle geometry and candidate trace first; GPU count/fill generation; replay index/output ABI; VirtualTES integration; compare against guest measurements and supported host reference; promote only validated profile properties. No producer-invariant proof for e942b202 as prerequisite.

## 6. Design-only runnable model and evidence
Synthetic uniform integer Quad only: 288 cases, 1004016 primitives and 1521626 admitted invocations across all test configurations, all invariants passed. Independent row-major mesh topology versus band traversal; repeated index references reconstructed through reuse FIFO, validate oriented primitive multiset and patch identity; check no lost/duplicated invocation, full/partial waves and patch flush. Does not verify fractional/triangle/isoline geometry, original primitive order, actual GCN or PS4 behavior.
At n=64, R=14, single patch, synthetic results: [{"band":1,"primitives":8192,"invocations":8320,"waves":130},{"band":3,"primitives":8192,"invocations":5590,"waves":88},{"band":5,"primitives":8192,"invocations":5005,"waves":79}]. Reuse candidate changes invocation count and therefore membership: this is why the policy must be isolated. Not benchmark/FPS or patent reproduction. Two small patches: isolated wave sizes [4,4], mixed [8]. Exact grouping difference despite identical geometry. 
```javascript
// Design-only uniform integer Quad subdomain test, not a PS4 tessellator.
// Independent fixed grid topology; three-row bands are a candidate traversal,
// not a reproduction of patent figures. FIFO counts new admissions, not hits.
function reference(n){
 const out=[];for(let y=0;y<n;y++)for(let x=0;x<n;x++){
 const a=y*(n+1)+x,b=a+1,c=a+n+1,d=c+1;out.push([a,b,d],[a,d,c]);}
 return out;
}
function walk(n,band){
 const out=[];
 for(let y0=0;y0<n;y0+=band)for(let x=0;x<n;x++)
 for(let y=y0;y<Math.min(n,y0+band);y++){
 const a=y*(n+1)+x,b=a+1,c=a+n+1,d=c+1;out.push([a,b,d],[a,d,c]);}
 return out;
}
function build(patches,depth,band,flushPatch){
 const inv=[],waves=[],replay=[],cache=[];let pending=[];
 const flush=()=>{if(pending.length){waves.push(pending);pending=[];}};
 for(let p=0;p<patches.length;p++){
 const n=patches[p];cache.length=0;
 for(const tri of walk(n,band)){
 const indices=[];
 for(const v of tri){
 let hit=cache.find(x=>x.v===v);
 if(!hit){hit={v,id:inv.length};inv.push({patch:p,v});pending.push(hit.id);
 if(depth){cache.push(hit);if(cache.length>depth)cache.shift();}
 if(pending.length===64)flush();}
 indices.push(hit.id);
 }
 replay.push({patch:p,indices});
 }
 if(flushPatch)flush();
 }
 flush();return {inv,waves,replay};
}
function check(x){if(!x)throw Error("invariant");}
function verify(patches,res,flushPatch){
 const flat=res.waves.flat();check(flat.length===res.inv.length&&new Set(flat).size===flat.length&&flat.every((v,i)=>v===i));
 check(res.waves.every(w=>w.length>0&&w.length<=64));
 if(flushPatch)check(res.waves.every(w=>w.every(i=>res.inv[i].patch===res.inv[w[0]].patch)));
 for(let p=0;p<patches.length;p++){
 const a=res.replay.filter(t=>t.patch===p).map(t=>t.indices.map(i=>{check(res.inv[i].patch===p);return res.inv[i].v}).join(",")).sort();
 const b=reference(patches[p]).map(t=>t.join(",")).sort();check(JSON.stringify(a)===JSON.stringify(b));
 }
}
let cases=0,primitives=0,invocations=0;
for(const n of [1,2,3,4,7,8,15,16,31,32,63,64])
 for(const depth of [0,4,14,32])for(const band of [1,3,5])for(const flush of [true,false]){
 const patches=[n,Math.max(1,n-1),2];const res=build(patches,depth,band,flush);verify(patches,res,flush);
 cases++;primitives+=res.replay.length;invocations+=res.inv.length;
 }
const stats=[1,3,5].map(b=>{const r=build([64],14,b,true);return {band:b,primitives:r.replay.length,invocations:r.inv.length,waves:r.waves.length};});
const one=build([1,1],14,3,true),two=build([1,1],14,3,false);
check(one.waves.length===2&&two.waves.length===1);
return {cases,primitives,invocations,stats,patchBoundary:{isolated:one.waves.map(w=>w.length),mixed:two.waves.map(w=>w.length)}};
```

## 7. Validation and remaining work
Design decisions fixed for candidate implementation: factor/geometry reference-based, independent traversal, configurable reuse and packing, separate residency routing, full logical execution, replay. Open hardware facts tracked per profile: exact numeric precision/clamps, reference-vs-PS4 connectivity and walk order, reuse depth and age/reset, patch packing and partial-wave rules, initial EXEC, guest relative IDs, offchip thresholds and stage routing. Exact PS4 data not discovered. CPU reference test matrix triangle/quad/isoline, all modes including Pow2, nonuniform edges, invalid factors and bounds, center/winding/edge cases, multiple patches/instances, reuse and wave membership; compare ordered primitives and coordinate bits to guest probes rather than only image appearance. GPU tests and performance remain unperformed. GATE-4 validation open; design work can progress with explicit hypotheses, not requiring all physical internals before defining interfaces. Other gates (opcode semantics, memory, renderer integration) remain as previous architecture design.

## Integrated remaining-workstream design (2026-12-04)
[Integrated detailed design](gpu_remaining_detailed_design.md) specifies candidate tessellation geometry for all four partition modes, reference traversal/FIFO14/patch-isolated wave packing, native/fallback plans for all 424 baseline IR declarations in the expanded ledger, virtual-wave state machine and synchronization, renderer scheduling/ABI, and layered verification. The reference traversal is the default candidate; section traversal is experimental. 6000 virtual mapping cases, 512 barrier sequences, 512 reuse traces, 2144 illustrative edge samples and six negative checks executed successfully. Candidate hardware profile assumptions are unverified; individual guest ISA verification, actual graphics shader proof, GPU and PS4 tests and remaining validation gates are not closed. No production code change. This record supersedes inconsistent earlier candidate choices and any suggestion that synthetic model counts establish PS4 equivalence.
