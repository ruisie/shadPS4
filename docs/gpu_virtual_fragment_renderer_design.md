# General fragment-to-compute renderer design

2026-12-04. Design-only follow-up to gpu_graphics_wave64_design.md and gpu_remaining_detailed_design.md. Native graphics remains default when guest observations equivalent. Full virtual fragment path is a separately planned graphics execution mode, not an SPIR-V fragment shader with workgroup barriers. User asked to design, not to implement product source. Proposed candidate is executable architecture, not proof all PS4 effects are supported.

## 1. Source grounding and boundary
Baseline 8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1. regs_primitive.h:25 ClipperControl,71 PolygonControl,125 LineControl,140 Scissor,168 ViewportScissor,188 ViewportDepth,202 ViewportControl,223 AaSampleMask,227 AaConfig. regs_depth.h:14 ZOrder (LateZ/EarlyZLateZ/ReZ/EarlyZReZ),27 DepthShaderControl (depth/stencil exports, kill, coverage, exec_on_hier_fail, exec_on_noop, depth_before_shader, conservative_z_export),54 DepthControl incl nonordinary color-on-depth-fail/pass bits,69 StencilFunc incl ReplaceTest/ReplaceOp, clamp/wrap/logic,88 StencilControl,97 StencilRefMask,104 DepthRenderControl,168 Eqaa,188 AlphaToMask. regs_color.h:16 BlendControl factors and separate alpha, NeedsSelfScale;69 ColorControl ROP3, operation modes,106 ColorBufferMask. Preserve these raw fields; Vulkan-equivalent state alone loses guest details. Read actual source when implementing field semantics; enum name alone not a guest behavioral proof. 
Public references: https://docs.vulkan.org/spec/latest/chapters/primsrast.html (rasterization and interpolation), https://docs.vulkan.org/spec/latest/chapters/fragops.html (depth/stencil/coverage/order), https://docs.vulkan.org/spec/latest/chapters/framebuffer.html (color blend), https://docs.mesa3d.org/drivers/llvmpipe.html (software rasterizer precedent), https://research.nvidia.com/publication/2011-08_high-performance-software-rasterization-gpus (ordered GPU software rasterization precedent). These do not disclose Liverpool sample layout or wave assignment. No source imported. 
Do not use nearest-visible-only buffer for arbitrary FS; it loses occluded shader executions, overlapping alpha layers, early/late effects and helper inputs. Native capture route restricted to proof of exact coverage, invocation identity, dynamic helper state reconstruction, effects and ordering. No shader helper writes required for primary software path.

## 2. Selected pipeline and immutable state
VirtualFragmentDrawPlan: guest draw/state snapshot, primitive source plan (native output capture if exact, otherwise virtual LS/HS/TES/VS/GS), RasterProfile (Base/Neo; numeric and sample rules), FragmentTopologyProfile, DepthScheduleProfile, AttachmentFormatProfile, guest compiled VirtualWaveExecutor, resource graph, effect eligibility, scratch upper bounds, query plan, status/provenance.
Stages: ResolveDraw -> GuestGeometryOutputs -> ClipAndSetup -> StableTileBins -> RasterizeCandidates -> QuadBuilder -> FragmentAdmission/Scheduler -> VirtualFS -> OrderedOutputMerger -> AttachmentCommit. Raster and execution separated; tile bins are storage/work scheduling only, never implicit guest wave boundary. Reuse existing ExecutionPlan/StageInputProvider/StageOutputLayout and virtual executor. Initial candidate profile tile 16x16 aligned to even framebuffer origin, scan primitives in guest primitive ordinal and quads in tile row-major order, wave packing of 16 whole quads, flush at primitive/instance/sample-frequency/context boundary (initially also tile end). Candidate only, not claimed hardware. Replace with observed guest wave packing; arbitrary cross-tile wave support through explicit records. Profile version/cache key mandatory.
Records:
- PrimitiveRecord: draw/subdraw/instance, primitive ID and ordinal, GS stream, oriented vertex slots, provoking slot, viewport/layer, clip/cull, original position and raw exports; clipped subprimitive ordinal distinct; clipping must not change original flat attribute or primitive identity.
- SetupRecord: fixed subpixel vertices, edge equation and inclusion bits, bbox, front/back, reciprocal W and interpolation coefficient planes; original vertices and clip-induced attributes; checked wide coefficients.
- RasterCandidate: primitive/subprimitive IDs, pixel x,y, layer, sample coverage mask, sample coordinates, initial depth, face, interpolation context, raster-order token per sample; candidate exists before depth elimination; distinct invocation ID not just xy.
- QuadRecord: four slot IDs in fixed logical (0,0),(1,0),(0,1),(1,1), primitive/sample-rate context, coverage per lane, helper availability, validity, initial EXEC and effect eligibility distinct; each quad includes reconstructible noncovered neighbors with correct interpolation/extrapolation. Group across primitives only when profile explicitly establishes semantics.
- FragmentWave: 16 quads /64 slots, valid/EXEC/helper/coverage/effect masks, guest wave scalar state, admission dependencies, original lane map. Partial wave keeps missing slots undefined, not helpers by default. For sample-frequency FS retain distinct sample or defined sample group, do not merge same pixel.
- FragmentResult: per invocation raw color exports for all MRT/components, dual source, depth/stencil test/operation refs, sample mask, kill/helper state, written mask, effect trace; preserve output format/precision until merger.
- AttachmentState: original guest resource ranges, per-layer/pixel/sample raw color/depth/stencil values, sample layout, format, dirty/compression metadata, query counters and alias set. One authoritative copy with explicit transfer/commit; no duplicate side effects.

## 3. Clip, setup, raster and interpolate
GuestGeometryOutputs applies existing stage export conventions exactly once; output merger sees guest viewport/depth convention, not double host conversion. Assemble primitives, restart/instance/strip/fan rules, front-face and provoking vertex from guest regs. Clip against homogeneous planes according to guest clip-space convention and user clip/cull distances; intersection t=d0/(d0-d1) with profile-defined precision, interpolate smooth data at clipped vertices and retain original flat values. Cull invalid/degenerate primitives by profile, no NaN-to-integer unchecked casts. Transform to viewport, depth range, scissor, polygon mode; handle guardband, depth clamp, points/sprites, line width/caps/diamond and stipple as distinct RasterProfile kernels (exact PS4 rules not established). Triangle candidate uses signed fixed subpixel coordinates, CCW edge E=(bx-ax)*(py-ay)-(by-ay)*(px-ax), inclusion on zero via consistent directed top-left convention (coordinate orientation explicit). Use bounded widened arithmetic; reject overflow before irreversible effects. Backface and winding before reorienting triangles. Adjacent shared edge accepted by exactly one oriented triangle. Choose initial pixel center (x+0.5,y+0.5), fractional bits=8 candidate; guest MSAA/EQAA coverage/sample location tables require actual regs/profile. No guessing a sample table as exact. Compute candidate mask per coverage sample from all edges, viewport/scissor and static sample mask in required stage. 
Binning uses primitive bbox to count tile intersections, prefix scan, stable fill sorted by (draw order, primitive order, clipped subprimitive order) with explicit tie policy; no atomic append order as raster order. Fine raster count/fill uses same immutable inputs, emit all overlaps (including depths later rejected), coverage per sample. Adjacent clipped pieces must preserve coverage uniqueness and original identity, no duplicated effects on internal edge. Bins optimize memory locality, not shader grouping.
Interpolation: screen barycentric lambda_i=E_i/area, smooth attribute A=(sum lambda_i*A_i/W_i)/(sum lambda_i/W_i); noperspective=sum lambda_i*A_i; flat from original provoking vertex; depth/window coords and reciprocal W per guest export convention. Evaluate interpolation position at pixel center, selected covered centroid, or exact sample as requested, centroid selection is profile-dependent, including uncovered helpers. Store raw positions and coefficients for explicit interpolation operations. Preserve guest precision and modifier rules; perspective quotient not linear across pixels. Fixed sample rate versus per-sample shading derived from guest regs and shader requirements; EQAA coverage and storage sample mapping separate. 
Line/point algorithms: line setup as directed segment with endpoint inclusion and profile-width/cap rules; candidate sample acceptance by guest-profile distance/diamond intersection, interpolation parameter from projected position, line strip shared endpoints by profile; point setup axis-aligned square around center, point size, coverage and sprite coordinates via normalized offsets, clip rules. Do not silently substitute triangle coverage for lines/points until reference comparison; specific hardware rules are validation data.

## 4. Quad construction, derivatives and virtual execution
QuadBuilder creates aligned 2x2 quads per primitive occurrence and sample-frequency class, reconstructs all four interpolation states including helper positions outside coverage/scissor/early-test pass where needed and allowed. Dynamic coverage and helper/EXEC masks independent. Guest WQM/whole-quad control may expand execution into helper lanes, but memory stores/atomics/export obey effect eligibility per originating instruction and actual guest masks, not blanket EXEC. Preserve kill/demote distinction; already executed effects cannot be undone. Dynamic quad derivatives use snapshot of the same SSA value at same dynamic execution instance: fine dx for lanes 0/1 = v1-v0, 2/3=v3-v2; fine dy for 0/2=v2-v0, 1/3=v3-v1. Coarse select reference pair via guest profile. No use of neighbor pixel belonging to another primitive or wrong sample. Divergent missing source follows guest-definedness rule; do not fabricate values or force uniform LOD. Explicit texture gradients: generate matching OpImageSampleExplicitLod Grad for implicit samples if original sample operation/LOD bias/clamp/comparison/anisotropy/sampler semantics can be preserved. ImageQueryLod and gather separate exact contracts, not just replace with LOD=0. If equivalent native sample cannot express guest behavior use independently verified software texture kernel (address, mip, texel conversion, filtering); otherwise unsupported. 
Run VirtualWaveExecutor from previous design, all 64 slots and scalar once. Guest min/OR/ballot and lane reads across full wave. Wave profile includes primitive, tile, sample group, quad order and membership, partial fill and helper rules. Any topology-dependent op with unverified membership is diagnostic/candidate only in strict mode. R09/R12 native proof still prioritized; no title-specific shader hash bypass.

## 5. Depth/stencil scheduling and ordered merge
Cannot universally run all shaders first then resolve: early tests change effect execution and potentially wave membership. Cannot universally test depth early: discard, shader depth export, alpha coverage, shader stencil refs may alter result. Compile DepthScheduleProfile from raw DepthShaderControl and state; distinct phases:
- Candidate EarlyCommit: per-sample earlier relevant operations -> early depth/stencil and defined writes/counters -> determine shader admission and helper lanes; execute shader; apply subsequent coverage/color only, do NOT rollback committed depth/stencil on late discard unless guest mode specifically requires. 
- Late: admit shader before depth/stencil; execute effects even for later failed samples when guest rules require; apply exported depth/reference/mask and coverage; run ordered stencil/depth, update, merge color.
- EarlyTestLateCommit/ReZ: speculative read-only test where allowed, retain failure/noop shader execution controls, re-evaluate final coverage/depth/stencil at legal commit phase. Distinguish early cull, early commit, retest. Map guest enum LateZ/EarlyZLateZ/ReZ/EarlyZReZ and depth_before_shader/exec_on_hier_fail/exec_on_noop/kill/conservative export to actual hardware rules via evidence; don't assert names imply exact sequence. For candidate profile support defined simple early/late test cases; other combinations explicit unsupported until decoded. Do not approximate ReZ by always early/late. 
For each sample maintain ordered events using original primitive order plus subprimitive/sample identity. Use dependency DAG: early read/write waits on prior required depth/stencil writes for same sample; late merge waits on FS result and prior sample merger events; independent samples/tiles parallel if guest effects allow. Form waves only after required admission predicates are available (profile may instead define pre-admission membership with inactive slots). If a wave would require a later admission that depends on its own unexecuted shader, do not split arbitrarily: choose profile-defined admissible issue ordering or flag unsupported dependency cycle. For initial per-primitive waves, issue primitives in original order with early/late phases separated by dispatch barriers; expensive but bounded candidate for side-effect-independent workload. Optimize independent wave batches only if DAG proves no conflicting dependencies and no change in membership. Guest global resource communication, atomics/interlock/feedback require explicit ordering and progress contracts; cannot just sort final color records to restore effects. No GPU cross-workgroup spinlock, no undefined global barrier; schedule finite kernels and device memory dependencies, resumable work queues only with proof. Unknown feedback or cross-wave progress is unsupported strict until verified; general architecture handles modules, not certified arbitrary shader execution.
Per-sample stencil: select face, compare masked test ref versus stored, choose fail/depthfail/pass op, combine generated and old using write mask; distinguish ReplaceTest and ReplaceOp and all guest bitwise ops, explicit width/clamp/wrap. Depth compare uses exported depth if applicable, correct quantization, bounds and NaN behavior; depth write if enabled and mode passes; unusual guest color-on-depth-fail/pass flags handled independently. Track sample query increments at correct stage, not merely visible pixel count. Alpha-to-coverage/dither profile and shader coverage mask apply at guest-prescribed stage. Resolve of multi-sample attachment is separate guest operation, not automatic after every draw.
Color: for enabled component and covered sample, decode stored format to blend domain, choose Src/Dst factors and separate alpha, source1 for dual source, apply add/sub/reverse/min/max with exact guest factor behavior (NeedsSelfScale special condition requires explicit semantics), apply guest ROP3 where selected (bit truth-table and brush operand if used), quantize/clamp/sRGB encoding in guest order, merge write mask preserving old bits. Per sample serial order; MRT independent only when no alias/feedback. Guest compressed/fast-clear/depth metadata imported/decompressed before reading and restored/coherently invalidated after write. ColorControl resolve/decompress/fast-clear modes route to existing verified special operations, not ordinary blend. Explicit attachment format implementations; unknown format/alias combinations reject. Never bind unsupported storage image formats: buffer staging with exact format/address and legal copy or graphics transfer path, depth/stencil aspect-specific legal transfers; verify multisample import/export paths per device. No averaging samples when preserving storage. 
Full draw effects once; no fallback retry after partial updates. Resource binding snapshots, guest barriers, BufferCache/TextureCache coherence, attachment layout/load-store and query lifecycle maintained; internal dispatch not guest CS registers. Preflight bounded capacity including all candidates, waves, sample states and effects, checked 64-bit sums. If no safe count bound before side effects, staged plan must reserve enough or report failure before any irreversible effects. Batching only at complete wave/dependency-safe boundaries; no tile-split changing wave membership. Candidate data size illustration: 1920*1080*32 bytes for single-layer records alone is ~63.3 MiB, overdraw/MSAA increase; plan by real bounds and enabled limits, not fixed budget guesses. Hold transient buffers until timeline completion. Do not claim performance.

## 6. Verification and policy
Software geometry tests independent CPU reference and actual GPU; edge coverage, clip and perspective interpolation, point/line/triangle, viewport/scissor, MSAA/EQAA, centroid/helper, partial wave, discard before/after writes, depth/stencil exports, all compare/ops/ROP/blend/format combinations, MRT and feedback, resource alias/ordering, query and fast-clear. Compare per-sample trace and architectural state, not only image; actual guest raster/quad/wave/sample order probes Base/Neo. Test negative eligibility and DAG cycle, descriptor bounds, allocation overflow, attachment transfer feature, device loss without retry. GPU validation and timing on real Wave32/Wave64 hardware; not yet done.
Selected path ordering: native proof -> restricted native capture replay if equivalent -> explicit virtual rasterizer + virtual FS when all required profile/effect/format contracts admitted -> Unsupported with reason. Candidate diagnostic profiles separate from strict rendering; user has not authorized relaxing strict equivalence. No claim every arbitrary FS can run now. Core architecture no unresolved choice of renderer approach; profile and per-feature contracts require verification and individual implementation.
Design-only executable checks this turn: {"limbs":4096,"coverage":512,"quad":1024,"resolve":1024,"negative":3,"shiftComparisons":786432}. 4096 random limb operand pairs (add/sub and all 64 shifts, 786432 shift comparisons); 512 rectangular coverage configurations split into two triangles and check shared-edge ownership; 1024 quad snapshot cases (derivative algebra only; the original mask assertion was tautological and is removed; no helper effect validation); 1024 ordered simple single-sample resolves comparing early/late with reference (no stencil, MSAA or full blending); 3 counterexamples/capacity checks. These are synthetic models and not GCN/PS4/GPU validation. 
```javascript
// Independent design-only reference checks; no product implementation.
const assert=(p,msg)=>{if(!p)throw Error(msg);};
let seed=274;
const rand=n=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%n;};
let limbs=0,coverage=0,quad=0,resolve=0,negative=0;
const mask=(1n<<64n)-1n,U=0xffffffffn;
const pack=(l,h)=>(BigInt(h>>>0)<<32n)|BigInt(l>>>0);
function shift(l,h,k,kind){
 l>>>=0;h>>>=0;
 if(!k)return [l,h];
 if(kind==="L")return k<32?[(l<<k)>>>0,((h<<k)|(l>>>(32-k)))>>>0]:[0,(l<<(k-32))>>>0];
 if(kind==="R")return k<32?[((l>>>k)|(h<<(32-k)))>>>0,h>>>k]:[h>>>(k-32),0];
 return k<32?[((l>>>k)|(h<<(32-k)))>>>0,(h>>k)>>>0]:[(h>>(k-32))>>>0,h&0x80000000?0xffffffff:0];
}
for(let i=0;i<4096;i++){
 const a=rand(2**32),b=rand(2**32),c=rand(2**32),d=rand(2**32),x=pack(a,b),y=pack(c,d);
 const l=(a+c)>>>0,h=(b+d+(l<a?1:0))>>>0;
 assert(pack(l,h)===((x+y)&mask),"add carry");
 const sl=(a-c)>>>0,sh=(b-d-(a<c?1:0))>>>0;
 assert(pack(sl,sh)===((x-y)&mask),"subtract borrow");
 // all shifts, signed and unsigned, including 0/32/63.
 for(let k=0;k<64;k++)for(const kind of ["L","R","A"]){
 const z=shift(a,b,k,kind);const want=kind==="L"?(x<<BigInt(k))&mask:kind==="R"?x>>BigInt(k):(BigInt.asIntN(64,x)>>BigInt(k))&mask;
 assert(pack(...z)===want,"shift");}
 limbs++;
}
// Fixed half-pixel grid, y-up coordinates; CCW edge positive interior.
// Directed edge equality accepted iff dy>0 or dy==0 and dx<0; opposite
// ownership of shared edge is the property under test, not PS4 convention.
function inside(t,p){
 return t.every((a,i)=>{const b=t[(i+1)%3],dx=b[0]-a[0],dy=b[1]-a[1],e=dx*(p[1]-a[1])-dy*(p[0]-a[0]);return e>0||(e===0&&(dy>0||(dy===0&&dx<0)));});
}
for(let w=1;w<=16;w++)for(let h=1;h<=16;h++)for(let diag=0;diag<2;diag++){
 const a=[0,0],b=[2*w,0],c=[2*w,2*h],d=[0,2*h];
 const ts=diag?[[a,b,d],[b,c,d]]:[[a,b,c],[a,c,d]];
 for(let y=0;y<h;y++)for(let x=0;x<w;x++)assert(ts.filter(t=>inside(t,[2*x+1,2*y+1])).length===1,"shared edge ownership");
 coverage++;
}
// Complete quad snapshots incl helper lanes, mask affects effects not derivative input.
for(let t=0;t<1024;t++){
 const v=Array.from({length:4},()=>rand(128)-64),covered=1+rand(15);
 const dx=[v[1]-v[0],v[1]-v[0],v[3]-v[2],v[3]-v[2]];
 const dy=[v[2]-v[0],v[3]-v[1],v[2]-v[0],v[3]-v[1]];
 const wave=new Array(64).fill(null);const base=4*(t%16);for(let j=0;j<4;j++)wave[base+j]=v[j];
 for(let j=0;j<4;j++){const q=base+(j&2),r=base+(j&1);assert(wave[q+1]-wave[q]===dx[j]&&wave[r+2]-wave[r]===dy[j],"derivative");
 // Coverage is intentionally not tested here; only derivative snapshots.}
 quad++;
}
// Single-sample reference subset, no stencil/MSAA/feedback. Early mode commits
// depth before shader discard; late mode after. Order-sensitive alpha blend.
function serial(fs,early){
 let depth=100,color=0,effects=0;
 for(const f of fs){const pass=f.z<depth;
 if(early){if(!pass)continue;depth=f.z;}
 effects++;if(f.kill)continue;
 if(!early){if(!(f.z<depth))continue;depth=f.z;}
 color=(f.c+color)/2;
 }return {depth,color,effects};
}
function planned(fs,early){
 let depth=100,color=0,effects=0;
 const sorted=fs.slice().sort((a,b)=>a.id-b.id);
 for(const f of sorted){const e=early&&f.z<depth;if(early&&!e)continue;
 if(e)depth=f.z;
 effects++;
 const cover=!f.kill;
 const accept=cover&&(early||f.z<depth);
 if(accept){if(!early)depth=f.z;color=f.c*0.5+color*0.5;}
 }return {depth,color,effects};
}
for(let t=0;t<1024;t++){
 const fs=Array.from({length:8},(_,id)=>({id,z:rand(100),c:rand(256),kill:rand(7)===0}));
 const shuffled=fs.slice().reverse();
 for(const early of [false,true])assert(JSON.stringify(serial(fs,early))===JSON.stringify(planned(shuffled,early)),"ordered sample resolve");
 resolve++;
}
const f=[{id:0,z:20,c:64,kill:true},{id:1,z:40,c:128,kill:false}];assert(serial(f,true).depth===20&&serial(f,false).depth===40,"early late differ");negative++;
const a=[{id:0,z:50,c:255,kill:false},{id:1,z:40,c:0,kill:false}];assert(serial(a,false).color!==serial(a.slice().reverse(),false).color,"order matters");negative++;
const cap=64n*1024n;const required=1000n*1000n*32n;assert(required>cap,"must reject insufficient capacity");negative++;
return {limbs,coverage,quad,resolve,negative,shiftComparisons:limbs*64*3};
```
