# Actual shader R09/R10 feasibility and corrected execution-stage audit

Design-only review, 2026-12-04. Source: user-provided dumps(3).zip, final and pre-res-discover IR/ASL and SPIR-V, integration revision 994539f5cf58af49d23ca0a40f7b352c9c07d5da. Baseline main remains 8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1. No production code changes; no PS4/GPU execution. This record supersedes earlier file-prefix stage descriptions and limited opcode count.

## 1. Corrected corpus
Read all 257 final graphics IR files and matching _0.spv OpEntryPoint execution model. VS 93, TCS 1, TES 1, FS 162. File prefix vs denotes guest hardware stage and not necessarily SPIR-V Vertex execution model. e942b202 is TES (model 2), confirmed by final IR lines 15-16 TessellationEvaluationPointU/V and GetTessGenericAttribute and GetPatch. The other four targeted shaders have Fragment model 4.
Previous 17/257 count was for the 15 listed wave/mask/counter tokens only. Expand to all Group* opcode names; GroupUMin32 occurs in six FS (22d378cd, 361a48f5, 551d6087, 6d1490f4, 8d32401e, 8e743c8e). Five overlap prior set; 361a48f5 is newly identified. Expanded count 18/257 (17 FS and 1 TES, 0 VS/TCS). This is a textual residual-opcode inventory, not correctness coverage, and may miss already-lowered topology observations. Remaining 239 are not certified.
Exact integration source evidence: ir/opcodes.inc:485-493 adds group reduction ops; backend/spirv/emit_spirv_warp.cpp:84+ emits GroupUMin32; ir/passes/wave_reduction_pass.cpp:285+ TryLowerGraphicsWorklistReduction matches min/OR two half-wave readlanes and butterfly, substitutes physical subgroup reduction and can replace a winning-half comparison. Its comment explicitly identifies it as compatibility partitioning, not general Wave64. The shape check is not an observational proof of the downstream worklist. Do not port it unchanged into strict architecture. Existing dump is after some transformations; pre-res-discover already includes GroupUMin32 in 22d378cd lines 3218-3238 alongside old ReadLane instructions, so even early named dumps are not pristine guest IR. Regenerate guest-semantic pre-lowering dump before final proof.

## 2. R09 waterfall: site-level data/control obligations
Inspect each final IR ReadLane, FindILsb64, mask Phi, selected path, mask update, and implicit sample coordinate def-use slice. All six selected regions have no literal StoreBuffer/ImageWrite/Atomic/Discard/Barrier op in the inspected ReadLane-to-mask-removal ranges (not an exhaustive effect proof). Each uses a stable key defined before loop, selects via equality and reduces pending mask with AND NOT ballot. Five sites have representative ReadLane used only by equality; one uses it for buffer addresses too. No runtime binding/texture contents or PS4 helper trace available.
| FS | read / pending mask | sample sites (final IR line) | coordinate dependency finding | design decision |
|---|---|---|---|---|
| 836253ca | 55 / %51 | 71,95 | both same coord from pre-loop %43, constant 0.5; bitcast + composite only inside loop | R09-A candidate |
| 22d378cd | 1931 / %1756 | 1946 | pre-loop %1754,%1755 | R09-A candidate |
| b5c898c7 first | 187 / %200 | 203 | pre-loop %196,%199 | R09-A candidate |
| b5c898c7 second | 302 / %300 | 317,327 | pre-loop %296,%298 and %290,%293 | R09-A candidate |
| b5c898c7 third | 384 / %361 | 401 | pre-loop %356,%359 | R09-A candidate |
| 7eaf40ad | 412 / %441 | 524,689,720,818 | 524/818 depend on %459 ReadLane, buffer reads and arithmetic; 689/720 on in-loop Phi values %682/%686,%683/%687 | R09-B, more complex |
A total of 11 implicit sampling sites; 7 in five A regions have coordinates built only from preheader-or-earlier SSA values, 4 in B region need deeper symbolic substitution and control/alias proof. Descriptor handles in A sample instructions are literal in final IR (#0, #131076, #1, #65537); this does not establish immutable resource contents or actual binding identity. Implicit texture operations include dump type-mismatch annotations, not necessarily invalid SPIR-V; validate actual IR contract and binary, do not assume those annotations prove corruption.
A region plan: eliminate representative selection and iteration when proof establishes initial eligible lanes, one selected body per lane, no live cross-lane mask/representative observation, pre-selection loop-carried state equivalent to initial values, no changed side effects or faults. Preserve each lane's exact predicate, Phi fallback and output. For 836253ca, initial %20=Ballot(true), %55 loop-carried starts zero, selected body uses %55 in a KeepAlive composite; prove all use paths before eliminating, do not treat apparent dead values as safe without analysis. Other masks originate in Ballot(%1678)/Ballot(%178)/Ballot(%346); outer predicate and zero/empty lane behavior must be maintained. A region can use native implicit sampling if full convergence and guest WQM equivalence proven. Alternative: compute coordinate derivatives at a legal converged point, feed explicit gradient sampling at original site, after proving same quad values, derivative precision/mode, bias/clamp/projected coordinates and sampler semantics. A pre-loop SSA definition alone does not establish quad availability. If upstream loop/branch is divergent, hoist to an earlier valid point only with proof; if no such point, retain guest quad execution or fallback. Do not blindly replace implicit with explicit LOD 0.
B region: under selected predicate %460 = (%459 == %88), selected-lane read value equals lane key. Replace representative in selected body address arithmetic (lines 418,453,480,492) by per-lane %88 only on dominated paths and correct lane mask. This is a conditional algebraic equality, not proof of descriptor uniformity or quad-neighbor values. If a neighbor needs coordinate evaluation for a different key, the correct representative/WQM semantics may differ. Derive coordinate slice under guest participation, include all Phi/control predicates and resource lifetime; only then choose quad-uniform execution, explicit gradients or Compute capture. No whole shader certified.
Reference: Vulkan shader spec https://docs.vulkan.org/spec/latest/chapters/shaders.html and VK_KHR_shader_quad_control https://docs.vulkan.org/features/latest/features/proposals/VK_KHR_shader_quad_control.html . Optional extensions require actual enabled features. LLVM AMDGPU WQM pass https://llvm.org/doxygen/SIWholeQuadMode_8cpp_source.html explains compiler tracking of whole-quad execution for derivatives. Model WQM as explicit participation and value availability, separate from guest write EXEC. Reference is not proof of PS4 binary semantics.

## 3. R10 worklist: TES e942b202
Actual final IR:
- lines 679-710 derive spatial cell from coordinates, load U16 #5 at %698, unpack lower/upper bounds %707/%709, %710=cell<<5. %724 selects lower bound or sentinel, then full-wave min.
- lines 724-741 %737 starts shared outer word index %760, reads #6 at cellBase+index. lines 747-769 lane active when previous EXEC and word index < lane upper bound; selects its word mask or zero and OR reduces across both half waves.
- lines 782-845 iterate selected bits by FindILsb, compute item id=32*word+bit, read #7 four 32-bit values, compare squared coordinate distance with squared radius. %845=range/EXEC predicate && spatial test. Crucially, this guard does not test whether the chosen bit is set in that lane's own word. lines 847+ read #8 at item*116 bytes; lines 1510-1512 accumulate FP results; lines 1515-1548 update state, remove bit, advance word and reload #6.
- A per-lane own-mask guard is NOT established. Foreign work item can reach the selected body when another lane supplied its bit and the lane's spatial guard passes, unless external resource invariant forbids it. For generic input tables, design counterexample: same word, partition masks 1 and 2, both spatial tests true, active lanes and nonzero contributions. Whole-wave union visits both items for each lane; partition-local union skips foreign item. Thus shape-only local reduction is not a valid unconditional rewrite. This is counterexample to the abstract guard/worklist contract, not executed full TES nor proof the game produces these table contents. Need producer-side invariant that every potentially nonneutral item is present in every relevant lane's own list, and bounds/order/FP identity, or eliminate via stronger whole-loop proof. Without evidence classify R10 as NOT_PROVEN, reject unconditional native partition lowering.
- Correct fallback design for this shader is TES compute replay (not vertex input prepass). Inputs: patch control points/patch constants, guest tess factors, domain UV, primitive/patch identity, generated tessellation topology and logical wave membership. Native tessellator may supply candidate domain vertices via a capture stage if invocation multiplicity/identity, precision and ordering established; capture then compute, replay generated primitives preserving winding/flat attributes/clip/export ABI. Native capture cannot establish PS4 grouping on its own. Alternative guest tessellator compute route from detailed design. No exact eligibility yet.
- R10 alternatives: prove table invariant from producer shaders/resource dataflow and PM4 snapshots; or preserve full guest membership with TES compute and replay. Do not replace full worklist with per-draw global union; that can add effects similarly. No evidence current DeviceLost is caused by this shader.

## 4. New R12: minimum-key scheduler elimination
All six GroupUMin32 FS have per-lane low-byte candidates merged by local UMin/UMinTri32, group min, sentinel comparison >=255 and equality tests against local candidates. Final IR locations: 22d378cd 833, 361a48f5 222, 551d6087 686, 6d1490f4 644, 8d32401e 652, 8e743c8e 669. 551d6087 also WriteLane at 690; trace this and any selected scalar control separately. Candidate R12, not certified.
Unlike R10, local-key equality can make foreign minimum iterations stutter for a lane. Prove for state S_i with nextKey k_i:
- min over eligible lanes chooses an existing smallest key (sentinel excluded; all-empty exit).
- when global key differs from lane key, all observable lane state, including loop-carried state and memory effects, remains unchanged (stuttering), and lane cannot exit prematurely.
- when equal, transition T_i(S_i,k_i) depends only on that lane's state, key, proven immutable resources and legal derivatives; advances finite stream with same key ordering/tie handling, no group-dependent side effect or winning-half observation.
Then delete other-lane stutter transitions, project global scheduler trace to each lane, compare independent per-lane scheduler (or local subgroup) trace. Require proof of termination, identical selected transition order, state/definedness and no effect of interleaving, not just min equality. Analyze every use incl. addresses and control and original winning-half condition replaced by existing pass. If a uniform scalar output or WriteLane escapes or transition observes foreign key, rule fails. The six sites share shape but remain individually unverified; no title-specific replacement.
Synthetic exhaustive model: four lanes, each two sorted keys from 0..3, all 16 active masks, full group versus two partitions vs independent list. 160000 scenarios matched exactly; model imposes stuttering and own-key guard by construction. Worklist negative model full [3,3,3,3] vs split [1,1,2,2] with foreign guard allowed; own-bit filter yields [1,1,2,2] for both. This illustrates why R12 and R10 are distinct; no full shader execution.
```javascript
// Synthetic exact integer scheduler contract, not a shader or GPU emulator.
const lists=[];
for(let a=0;a<4;a++)for(let b=a;b<4;b++)lists.push([a,b]);
function run(inputs,partitions,active){
 const out=inputs.map(()=>[]);
 for(const group of partitions){
  const p=inputs.map(()=>0);
  for(;;){
   let k=4;
   for(const i of group)if((active>>i)&1)k=Math.min(k,inputs[i][p[i]]??4);
   if(k===4)break;
   for(const i of group)if(((active>>i)&1)&&inputs[i][p[i]]===k){
    while(inputs[i][p[i]]===k){out[i].push(k);p[i]++;}
   }
  }
 }
 return out;
}
let cases=0;
for(const a of lists)for(const b of lists)for(const c of lists)for(const d of lists)
 for(let active=0;active<16;active++){
 const inputs=[a,b,c,d],ref=inputs.map((x,i)=>((active>>i)&1)?x:[]);
 const whole=run(inputs,[[0,1,2,3]],active),split=run(inputs,[[0,1],[2,3]],active);
 if(JSON.stringify(ref)!==JSON.stringify(whole)||JSON.stringify(ref)!==JSON.stringify(split))throw Error("scheduler mismatch");
 cases++;
 }
// Worklist counterexample: foreign item passes geometric guard; no own-bit guard.
function evaluate(masks,groups,ownGuard){
 const out=Array(masks.length).fill(0);
 for(const group of groups){
  let u=0;for(const i of group)u|=masks[i];
  for(let j=0;j<2;j++)if((u>>j)&1)
   for(const i of group)if(!ownGuard||((masks[i]>>j)&1))out[i]+=j+1;
 }
 return out;
}
const masks=[1,1,2,2],whole=evaluate(masks,[[0,1,2,3]],false),split=evaluate(masks,[[0,1],[2,3]],false);
if(JSON.stringify(whole)===JSON.stringify(split))throw Error("expected counterexample");
const guardedWhole=evaluate(masks,[[0,1,2,3]],true),guardedSplit=evaluate(masks,[[0,1],[2,3]],true);
if(JSON.stringify(guardedWhole)!==JSON.stringify(guardedSplit))throw Error("guarded mismatch");
return {cases,whole,split,guardedWhole,guardedSplit};
```

## 5. Decision and design gate
- R09-A five sites (three FS) prioritize native graphics after proof of all preconditions, WQM/gradient preservation; R09-B one site (one FS) requires resource/coordinate/control slicing.
- R10 TES: conditional only; shape-only transformation refused, fallback design needs tessellator outputs + topology; producer invariant evidence or verified grouping required.
- R12 six FS (one overlaps R09): new exact candidate based on stuttering; audit individually before accepting.
- 18 distinct final graphics residual shaders, not 18 proven failures. No shader certified from this review. Whole branch semantic audit and all prior gates remain open. Production implementation remains blocked as requested. Need inspect original guest instructions and real draw/descriptor state, probe guest wave/quad mapping, then verify actual transformed artifacts on native64 and wave32 hardware; these are missing in current environment.

## Selected TES fallback decision (2026-12-04)
The user selected preserving the original logical Wave64 using TES compute replay, not investigating producer-side invariants for partitioning the observed worklist. See [TES compute replay design](gpu_tes_compute_replay_design.md). This supersedes the previous R10 alternative prioritization for this case. Explicit compute tessellation is the primary fallback design; native tessellator capture is an optional proven-equivalent optimization. Actual PS4 tessellation/membership evidence, all semantic audit and design gates remain open. No production changes.
