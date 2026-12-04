# Guest graphics topology model and proof-driven selection

Design-only follow-up to gpu_graphics_invocation_replay_design.md. Baseline 8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1. No production implementation. Goal: avoid requiring exact PS4 microarchitecture simulation where shader observations are invariant to it, and never fabricate topology where it is observable.

## 1. Evidence and register extraction
Public AMD CIK register reference (September 2012), IA_MULTI_VGT_PARAM pp.4-5: https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/programmer-references/CIK_3D_registers_v2.pdf#page=4 . Parsed text available; screenshot retrieval failed. Register data is CIK family evidence, not PS4-specific scheduling evidence. Bits 15:0 primitive group count minus one; CIK treats programmed zero as two primitives internally, subject to documented mode restrictions; bit16 partial VS wave, bit17 IA switch on packet end, bit18 partial ES wave, bit19 IA switch on instance end, bit20 WD switch on packet end. Partial VS/ES wave mode permits issuing at group completion rather than accumulating across groups of the same draw. Do not confuse frontend/WD routing with lane packing. PAL metadata corroborates field roles: https://github.com/GPUOpen-Drivers/pal/blob/dev/inc/core/g_palPipelineAbiMetadata.h . RADV chooses settings based on topology, shader stages, instancing and hardware generation: https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/e3ad09a3c0428f6142a245edd7cbd507daf69dea/src/amd/vulkan/radv_cmd_buffer.c .
CIK SPI_VS_OUT_CONFIG bit6 VS_HALF_PACK (register byte address 0x286c4) limits vertex loading to half the wave; logical width remains 64. CIK VGT_LS_HS_CONFIG contains NUM_PATCHES and CP counts. SPI_PS_INPUT_ENA and INPUT_CNTL specify position, perspective/linear interpolation modes, sample coverage, front face, ancillary inputs, attribute mapping/default/flat behavior. They do not specify exact pixel wave membership. See same reference pp.193-195. AMD public vertex-group discussion https://gpuopen.com/learn/mesh_shaders/mesh_shaders-from_vertex_shader_to_mesh_shader/ explains grouping/reuse generally; newer architectures not evidence of PS4 behavior.
Baseline source:
- regs.h:23-25,170: raw array, context base 0xA000 and uconfig base 0xC000 in dwords. PM4CmdSetData in pm4_cmds.h uses low16 register offset and high4 index. liverpool.cpp:359-364 and 448-451 write raw array using low16 offset; index selector is not used there. gnmdriver.cpp:1488-1500,1995-2024 emits Base context 0x2aa, Neo compat context 0x100002aa, Neo noncompat uconfig 0x40000258. Thus raw array slots 0xA2AA / 0xC258 are acquisition points, not interchangeable registers by assumption. Track raw packet selector (0,1,4), variant and last writer; resolve aliases only when verified; unknown conflicting aliases must invalidate topology evidence. Capture reset, direct PM4 writes and other register-load paths. Existing register array alone loses selector metadata.
- regs_shader.h:90-97 defines half_pack, regs.h:85 has vs_output_config; gnmdriver.cpp:1727/2052 writes context offset 0x1b1 (0xA1B1).
- Preserve raw group controls, mode, shader stage, reuse state, patch data, draw boundary and hardware variant in DrawInputSnapshot. Do not assign unverified PS4 reset/default values from public PC docs.
- Fragment: RuntimeInfo and Translator prologue supply input formats and initial VGPR semantics, with baseline approximations previously identified. These are data ABI evidence, not exact wave scheduling.

## 2. Selected architecture: topology demand rather than unconditional VGT reconstruction
Let M be a guest-allowed mapping of invocation identities to waves, lanes, masks and ordering. A shader observation O includes exported values and definedness, memory addresses/writes/atomics and multiplicity, control decisions leading to effects, and stage outputs. A mapping-independent route requires O(M1)=O(M2) for every relevant guest-allowed mapping, with outputs compared by guest invocation/primitive identity, not by lane. For native Wave32 route additionally prove equivalence of lowered execution for the actual host partition/topology and helper/convergence rules. Use an overapproximation of allowed mappings for safety: unknown facts may prevent proving equivalence; a sampled equality is not proof. Native64 also needs applicable topology evidence; width alone is insufficient.

TopologyDemand fields: lane index (including demanded bits), wave membership, wave ID, active/valid mask, quad membership/slot, invocation multiplicity/reuse, order and memory dependencies, stage interpolation/coverage. Backward slice from observable roots through SSA/phi/control dependencies and address/descriptor values; propagate data and control demands through mask materialization, scalar branches, cross-lane operations, and loop carried state. Mark effect roots even if return unused. Unknown opcode/alias/loop/definedness => conservative unknown. Scoped equivalence rule engine then tries constant/uniform substitution, mask roundtrip elimination, lane-local arithmetic, quad-local mapping, and partition-independent waterfall. Do not erase scalar stores or side effects once per guest wave. Proof must discharge input validity/active source conditions, control flow, stage capabilities, and memory/derivative constraints. For nontrivial candidates, use bounded symbolic bitvector equivalence with counterexample (SMT solver optional design tool, not required runtime); bounded proof is valid only for established bounds, timeout is unknown. No test-based declaration of equivalence.

Selection:
A. native graphics if all relevant demands eliminated/proven for actual stage capabilities and native mapping;
B. compute prepass/replay if needed demands can be reconstructed or proven invariant over a documented conservative set; verify resource ABI, stage execution and output identity;
C. full virtual draw/fragment fallback only if relevant guest invocation, coverage, effect ordering and rasterization semantics modeled/proven;
D. diagnostic if unknown. Strict no bogus modulo32, half-wave reduction or guessed grouping. Unsupported is not rendering success. Compatibility approximation, if ever introduced, requires separate explicit policy and cannot satisfy strict design gate.

## 3. VGT candidate algorithm (configurable, not certified)
Input assembler resolves index occurrences and topology, restart, adjacency, instances, base IDs and primitive order. Group builder segments the primitive stream by decoded count and relevant boundary rules. Router assigns groups to VGT blocks using variant-specific policy (group, packet, instance boundaries); routing/number of blocks, initial phase, reuse/eviction policy and dispatch order are parameters until established. Per-block vertex reuse resolves occurrence->admitted invocation->output reference; do not deduplicate or duplicate guest-observable executions without proof. Keep pending VS/ES queues per frontend; append admitted vertices, emit when capacity reached, and flush at group boundary if partial-wave policy applies, or at documented draw boundary. VS_HALF_PACK candidate capacity 32 rather than 64, retain explicit validity and lane placement. Physical layout of the active half and EXEC initialization need evidence; do not assume first32 for production. For LS/HS use patch grouping and stage-specific input layout; GS/TES use primitive/domain mapping separately. Each emitted WaveRecord has exact logical slots, valid and initial EXEC masks as distinct fields, invocation references and evidence status. Never conflate group count in primitives with vertex count. No cross-draw carry without verified contract.
Candidate packer below consumes already-admitted ordered invocation lists and explicit routes, not actual index streams; it validates bookkeeping only. Distinct parameter choices remain explicit rather than choosing one arbitrarily.

## 4. Fragment candidate algorithm
Use native rasterizer and fragment stage if possible. Otherwise represent candidates per primitive, layer, viewport, sample/invocation rate, coordinate and interpolation state; never collapse overlapping primitives merely because coordinates match. Group four quad slots by same primitive and correct sample mode; coordinate alignment is a candidate, not a substitute for actual PS4 quad rule. Missing coverage slots may require helper inputs; reconstruct from the same primitive and appropriate interpolation location, not another primitive's pixel. Store coverage, helper, valid, initial EXEC and later discard/export state separately. A helper cannot generally publish its own SSBO record; capture through eligible covered lanes or reconstruct inputs, proving equivalence. Preserve undefined inputs rather than inventing values. Vulkan quad and helper requirements: https://docs.vulkan.org/spec/latest/chapters/shaders.html ; https://docs.vulkan.org/spec/latest/chapters/fragops.html . AMD cross-lane quad operations: https://gpuopen.com/learn/amd-gcn-assembly-cross-lane-operations/ .
Quad packer consumes an ordered list of known logical quads and places up to 16 complete quads in a logical wave. Exact PS4 selection/order of quads and scheduling across primitives, partial waves, shader engines, sample frequency and early depth are not established. Tile row-major order, one primitive per wave, or atomic append order are not certified models. AMD patents https://patents.google.com/patent/US10832465B2/en and https://patents.google.com/patent/US20230206381A1/en discuss possible grouping/locality designs, not proof that Liverpool implements them. Candidate packing only becomes eligible if demand analysis proves invariance or relevant PS4 mapping established. Fragment final resolve follows prior replay ABI, including side effects, sample order, depth/stencil and blending.

## 5. Practical implications for encountered shaders
Existing integration-branch corpus audit (gpu_graphics_compute_feasibility.md) identifies e942b202 VS full-wave min/OR and four FS dynamic ReadLane waterfall candidates. No fresh dump execution in this revision. Min/OR are lane-permutation invariant within a fixed membership, but not partition invariant: min of 32 values 7 and 32 values 3 is 3 for full wave, whereas separate minima 7 and 3; OR with halves 1 and 2 gives 3 versus 1/2. If min only determines a base address and later offsets cancel it, an observational-equivalence proof may eliminate it, but no such proof for this shader yet. For FS waterfall, key regrouping is safe only for proven per-lane pure bodies with same results, derivative/helper semantics and resource lifetimes; cannot infer from matching structure alone. Prioritize actual demand slices, not title-specific exceptions.

## 6. Ground truth acquisition design
Public open toolchain discovered: PS4-OpenGNM/opengnm-psbc https://github.com/PS4-OpenGNM/opengnm-psbc (README describes -4 Base GFX7 and -n Neo GFX8); its plan reports VS/PS validation on Base firmware 9.00, not our own verification. https://github.com/PS4-OpenGNM/vulkan-ps4 and https://github.com/kaaburgh/shadps4-open-test provide open synthetic workload infrastructure. Inspect build/version and emitted GCN; do not assume reported Vulkan subgroup feature flags or binary-format tests imply execution correctness. Use authorized PS4 homebrew test or existing reproducible measurements, no commercial assets required.
Probe ABI: fixed-size records per known input occurrence/pixel where possible, storing draw/subdraw/stage, original vertex/instance/primitive/sample identity, logical lane ID, full original EXEC (two words), per-lane input tag, selected lane tags and wave membership signature. Capture lane ID with ISA-valid mask-count sequence independent of EXEC, and save EXEC before modifying masks/WQM. Verify generated assembly; READLANE on undefined lanes not used as evidence. Avoid atomics to identify waves in baseline probes; optional wave counter experiment may perturb scheduling and must be compared against non-atomic output probes. Repeated vertices and overlapping fragments require distinct observation identity or explicitly flag ambiguity. Encode covered outputs with neighbor values to observe helper/quad inputs without requiring helper stores. Compare instrumented versus noninstrumented draw output and multiple repetitions, Base/Neo separately; stable observed rules are scoped evidence not universal contracts.
Matrix: nonindexed points/triangles, indexed repeated/permuted IDs, strips/restart, base offsets, instance/step rate, 1/31/32/33/63/64/65/127/128/129 vertices, group sizes 2/16/32/64/128/256 (valid configuration only), partial flag, half_pack, stage variants. FS large/small/overlapping triangles, shared edges, clipped/scissored, pixel vs sample rates, MSAA, early/late depth, discard and derivatives, quad tags. Capture actual PM4 register snapshots and firmware/device, raw records and disassembly. Model comparison should test membership/validity separately from lane order and invocation multiplicity. Negative tests deliberately change grouping and demonstrate observation differences. No actual PS4 access in this turn; exact mapping remains open.

## 7. Reproducible synthetic experiment
Results: 4096 vertex scenarios (1650415 admitted invocations), 4096 fragment scenarios (155226 quads); all model invariants passed. Vertex scenarios varied 32/64 fill limit, partial flush and 1-4 frontend queues, including empty groups. Fragment scenarios varied quad order, valid coverage and 1-16 quad capacity. Tests verify no lost/duplicated records, per-block order, partial flush counts, no slot above capacity, complete quad grouping and unchanged coverage counts. They do not validate actual PS4 scheduling, initial EXEC, rasterization, GCN execution, SPIR-V or GPU performance. Run with JS interpreter by wrapping following code in a function (contains return).
```javascript
// Synthetic design model; NOT a Liverpool/Neo simulator.
function pack(groups, cap, partial, blockCount, route) {
  const pending = Array.from({length:blockCount},()=>[]);
  const waves=[];
  function flush(b) {
    if(!pending[b].length)return;
    const items=pending[b];pending[b]=[];
    waves.push({block:b, slots:Array.from({length:64},(_,i)=>items[i]??null)});
  }
  for(let g=0;g<groups.length;g++){
    const b=route[g];
    for(const x of groups[g]){
      pending[b].push(x);
      if(pending[b].length===cap)flush(b);
    }
    if(partial)flush(b);
  }
  for(let b=0;b<blockCount;b++)flush(b);
  return waves;
}
function quadPack(quads, order, quadLimit){
  const out=[];
  for(let start=0;start<order.length;start+=quadLimit){
    const q=order.slice(start,start+quadLimit).map(i=>quads[i]);
    const lanes=q.flatMap(x=>x);
    out.push(Array.from({length:64},(_,i)=>lanes[i]??null));
  }
  return out;
}
let seed=274;
function rng(n){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed/4294967296*n);}
function check(c){if(!c)throw Error("model invariant");}
let vCases=0,fCases=0,vertices=0,quadsTested=0;
for(let t=0;t<4096;t++){
  const cap=t&1?32:64, partial=Boolean(t&2), blocks=1+((t>>2)&3);
  const ng=1+rng(16);let id=0;
  const groups=Array.from({length:ng},()=>Array.from({length:rng(97)},()=>id++));
  const route=groups.map(()=>rng(blocks));
  const w=pack(groups,cap,partial,blocks,route);
  const expected=groups.flat();
  const actual=w.flatMap(x=>x.slots.filter(y=>y!==null));
  check(actual.length===expected.length && new Set(actual).size===expected.length);
  check(actual.slice().sort((a,b)=>a-b).every((x,i)=>x===expected[i]));
  for(const x of w)check(x.slots.length===64 && x.slots.slice(cap).every(y=>y===null));
  for(let b=0;b<blocks;b++){
    const a=w.filter(x=>x.block===b).flatMap(x=>x.slots.filter(y=>y!==null));
    const e=groups.flatMap((x,i)=>route[i]===b?x:[]);
    check(JSON.stringify(a)===JSON.stringify(e));
    if(partial){
      const expectedCounts=groups.flatMap((x,i)=>route[i]===b?Array.from({length:Math.ceil(x.length/cap)},(_,j)=>Math.min(cap,x.length-j*cap)):[]);
      check(JSON.stringify(w.filter(x=>x.block===b).map(x=>x.slots.filter(y=>y!==null).length))===JSON.stringify(expectedCounts));
    }
  }
  vertices+=id;vCases++;
}
for(let t=0;t<4096;t++){
  const n=1+rng(75),qLimit=1+rng(16);
  const q=Array.from({length:n},(_,i)=>{const mask=1+rng(15);return Array.from({length:4},(_,j)=>({id:4*i+j,quad:i,slot:j,covered:Boolean(mask&(1<<j))}));});
  const order=q.map((_,i)=>i);
  for(let j=n-1;j>0;j--){const k=rng(j+1);[order[j],order[k]]=[order[k],order[j]];}
  const w=quadPack(q,order,qLimit);
  const seen=w.flat().filter(x=>x!==null);
  check(seen.length===4*n && new Set(seen.map(x=>x.id)).size===4*n);
  for(const wave of w)for(let i=0;i<64;i+=4){
    const a=wave.slice(i,i+4);
    if(a[0]===null)check(a.every(x=>x===null));
    else check(a.every((x,j)=>x!==null&&x.quad===a[0].quad&&x.slot===j));
  }
  check(seen.filter(x=>x.covered).length===q.flat().filter(x=>x.covered).length);
  quadsTested+=n;fCases++;
}
return {vCases,fCases,vertices,quadsTested};
```
## 8. Design status
TopologyDemand/selection interface specified; source register acquisition identified including half_pack and alias selector issue. Candidate packing algorithms and model tests specified. PS4 topology-sensitive residual path and full fragment coverage/ordering remain unvalidated. Production design gate GATE-4 remains open; no production code or hardware tests. Continue with topology-observation demand audit and guest probe feasibility before closing gate.
