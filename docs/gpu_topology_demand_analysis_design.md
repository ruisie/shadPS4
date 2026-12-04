# Topology demand analysis and exact partition rewrite design

Design only; no production compiler edits. Baseline 8317cf44e0ac0a8f2bcde36f369ede568a1bc5a1. Builds on gpu_graphics_topology_design.md. Default native graphics, fallback compute + draw only when equivalent. Unknown is not equivalent.

## 1. Existing compiler integration
- IR::Program (ir/program.h) owns blocks/post_order_blocks, syntax_list, decoded ins_list, Info reference. IR::Inst (ir/microinstruction.h) exposes Arg, Uses, PhiBlock, GetParent, opcode, type and flags. IR::Block (ir/basic_block.h) exposes predecessors/successors, branch_cond, immediate_dominator. ASL If/Repeat/Break have explicit condition values (ir/abstract_syntax_list.h). Reuse these structures; no second IR.
- recompiler.cpp performs SSA, constant propagation, ReadLaneElimination, resource discovery/patching, PhiSimplification, InverseBallotElimination, then clears CFG and lowers phis for structurization; subsequently repairs SSA, DCE, Wave64 lowering and hardware intrinsics. Place authoritative guest demand analysis after guest SSA/common legal optimizations and before any host-width or resource-specific approximations; repeat/invalidate after CFG, resource, or stage-plan changes and verify final legalized program. Do not certify a final dump after lossy transformations as evidence of correct guest semantics.
- inverse_ballot_elimination_pass.cpp folds InverseBallot(Ballot(p)) directly to p and pushes projection through bitwise ops/Phi. Need explicit dynamic participation/EXEC/helper and control facts, not syntactic pairing alone. readlane_elimination_pass.cpp resolves immediate read/write chains, assumes certain operands are instruction/immediate, must validate lane index, source definition, EXEC exceptions, phi edge masks and dominance.
- microinstruction.cpp MayHaveSideEffects is an explicit switch; DataAppend/DataConsume and ImageAtomicInc32/Dec32 absent from switch, although defined in opcodes.inc. They might be eliminated or handled elsewhere before DCE; absence is an audit obligation, not proof of a reachable bug. Do not use this switch alone as the new semantic effect registry. Context setters before SSA also require correct handling. Existing DCE roots include ConditionRef and marked effects; demand analysis must additionally track branch/loop/return control, memory ordering and provenance. Unknown effect classification conservatively retained.
- emit_spirv_warp.cpp uses host subgroup builtins directly; WriteLane returns zero; BallotFindLsb uses subgroup operation rather than an explicitly guest 64-bit integer search. Must legalize scope and empty-mask behavior before emission.
- SPIR-V and Vulkan group participation/derivative constraints: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html ; https://docs.vulkan.org/spec/latest/chapters/shaders.html . Helper participation in non-quad group operations is not generally guaranteed. Implicit derivatives have control-flow requirements. Use enabled features and target version rather than assuming latest optional extensions.

## 2. Facts and analysis interfaces
Analysis uses side tables keyed by stable IR instruction IDs plus program revision, not pointer identities serialized to cache. Use typed mask facts for guest EXEC, valid, coverage, helper and dynamic physical participants separately. Values include:
- Uniformity: guaranteed scope equality facts {draw, workgroup, guest wave, guest quad, physical subgroup, lane}; not a total order. Constant proven across all relevant invocations. Host subgroup equality does not imply guest-wave equality.
- Bit facts: known zero/one, demanded bits, unsigned/signed interval, symbolic lane expression when available. For logical mask values track 64 guest bits; guest lane identity and valid source rule attached.
- Definedness: defined, guest-permitted undefined, unknown; per-path/per-lane when needed. A replacement must not make a guest-defined observation undefined or vice versa beyond allowed semantics.
- Effect domain: pure, immutable resource read (only with binding/alias/epoch proof), mutable/volatile read, write, atomic, barrier, stage export/discard, clock, unknown; execution cardinality per guest lane/wave/patch/workgroup, alias range and ordering.
- Convergence: dynamic instance and participating set, quad validity, whether control path is uniform under each relevant scope; no inference from SSA value uniformity alone.
- TopologyDemand: lane bits, identity, membership, lane order, full/partial mask, quad mapping, wave identity/count, reuse/multiplicity, execution order, helper/coverage, derivative, resource and memory scopes. Union of independent demands, Unknown dominates; per-observable provenance.
Proposed interfaces AnalyzeGuestTopology(IR::Program&, GuestContract) -> TopologyFacts; FindRewrites(program,facts) -> RewriteCandidates; ProveRewrite(candidate, facts, target) -> ProofResult; RecomputeDemands(program) -> RequirementSet; SelectExecution(requirements, capabilities, mappingEvidence) -> ExecutionPlan. ProofResult {RuleId, Proven/Refuted/Unknown, preconditions, source IDs, invalidation dependencies, counterexample/diagnostic}. Proofs scoped to precise program revision, guest modes and host capabilities; not persistent across mutated facts. No assertion of exact GPU semantics from random tests.

## 3. Algorithm
1. Validate instruction semantic registry (424 baseline entries + added opcodes; every accepted decoded GCN opcode independently covered). Preserve pre-SSA register domains, EXEC and scalar side-effect cardinality in explicit guest semantic metadata.
2. Build CFG/ASL control edges and dominator/postdominator, including loop exits and Phi incoming edge conditions. Mark all observable roots: stage exports/definedness and emit order, memory writes/atomics even if return unused, synchronization and relevant reads/faults, discard/coverage, control reaching effects/exit. Include guest-visible scalar effect count, address/descriptor dependencies. Unknown effects root conservatively.
3. Forward fixed-point facts: for ordinary operation intersect operand scope guarantees, apply operation-specific range/bit transfer; Phi merge only guaranteed equal incoming values or proven scope-uniform edge choice and value equality. At a loop SCC use monotone weakening of guarantees, bounded iterations with conservative unknown if not converged. Memory facts require no may-alias intervening write/atomic or relevant external mutation. Track derivatives and helper convergence in effect summaries even if purely numeric outputs.
4. Backward demands: worklist (value, demanded bits, observation context); union new demands, propagate through data and control, mask membership, relevant addresses and memory dependencies. Bitwise known masks can remove irrelevant bits; carry/add/sub propagate demand to lower bits; variable shifts propagate range-dependent demand or all bits. Phi propagates to incoming values and edge conditions. Cross-lane op adds source selection and participation obligations. Do not remove an op with side effects just because result unused. For cyclic graphs iterate to fixed point with unknown on budget exhaustion.
5. Match exact rewrite rules, verify preconditions and stage legality; rewrite transactionally and repair SSA/CFG, invalidate all affected facts, recompute. Prevent rewrite oscillation with decreasing unresolved-topology metric or finite rule budget. If no proof, leave operation unchanged.
6. Derive remaining demands on every observable root. Choose native graphics only with verified mapping and feature support for residual demands; then compute prepass/replay or virtual draw if enough mapping/ABI evidence; else structured unsupported. No vendor heuristic overrides proof. Final verifier rejects residual guest operations accidentally emitted as physical subgroup ops. 
7. Keep diagnostics: shader hash, stage, guest PC/origin IDs, demanded fact, affected observation (e.g. buffer address/branch/output), attempted rule and failed precondition, required feature/mapping. Add counters by rule/proof result, not a misleading single coverage number.

## 4. Exact rewrite obligations
| Rule | Transformation | Preconditions / blockers |
|---|---|---|
| R01 | bit(Ballot(p), i) -> E_i && p_i | logical eligible bit E_i at original ballot, same guest lane identity at use, defined p for eligible lanes; drop E only if proven true |
| R02 | bitwise mask projection through AND/OR/XOR/NOT | full guest width and bit identity preserved; complement restricted to proper 64-bit mask domain and subsequent EXEC rules; keep other live mask users |
| R03 | projection through Select/Phi | same selected value per observation, correct edge/dynamic instance/definedness; cycles handled with SSA proof |
| R04 | ReadLane(constant or uniform x,k) -> x | source valid/defined under guest read semantics; uniform across relevant guest wave, not merely host subgroup; otherwise no fold |
| R05 | ReadLane(WriteLane(v,x,k),k) -> x | normalized lane equality, source/target valid semantics including EXEC exceptions, same state and no intervening conflicting write; nonmatching read -> old value only with proven inequality |
| R06 | local shuffle / quad | prove guest partition and logical-to-physical lane mapping, target in legal source set, matching active/convergence and quad/helper semantics; no arbitrary modulo |
| R07 | full mask FindLSB -> pure 64-bit integer operation | preserve full mask, empty case, type; no dependency on host subgroup width |
| R08 | lane-ID bits projection | only demanded bits proven equal under all allowed guest/host mappings; low 5 bits alone not a proof of mapping |
| R09 | Waterfall grouping -> per-lane or per-partition grouping | exact key equivalence, progress, body observations per eligible lane, no group observable multiplicity/order, immutable inputs or legal ordering, derivative and helper proof |
| R10 | wave-union worklist -> partition-local worklist | prove per-lane own work items all included, added foreign items cannot change that lane's observable state, preserve per-lane item order, termination and all effects; otherwise full wave membership remains demanded |
| R11 | eliminate whole-wave reduction | prove result constant/uniform, not observed, or all downstream observations invariant; associativity alone not enough |
R01 algebra: ballot(p)=sum over i of 2^i*(E_i && p_i). Projection yields E_i && p_i, not universally p_i. R02 bit projection is homomorphism for individual bitwise operations only, not shifts/add/LSB search automatically. R09 loop proof: finite pending set R, choose k from a defined active representative, S={i in R:key_i=k}, S nonempty, remove S. Each eligible lane processed exactly once with same key and state regardless partition, if body independent of others and no cross-iteration effects. When shader body contains implicit derivatives, cannot classify as pure lane function merely because no stores. Either prove required quad participants converge with matching values, or reconstruct explicit gradients at correct dynamic instance and validate actual texture semantics; no blind hoist. 
R10 model: each lane has own set S_i; original wave iterates union U. A partition iterates union U_P. Equivalence holds if each lane's effective update trace is exactly ordered S_i and all U\S_i extra iterations observationally inert (including floating point signed zero, NaN, rounding, exceptions and state/early exits); reads must obey bounds and effects/alias. Accumulating +0 is not universally neutral at bit level. If body depends on foreign work items, union difference is an actual semantic difference. A general proof requires invariant for nested loops, table addresses and memory snapshot. Never assume lighting/worklist operations are harmless extra iterations.

## 5. Actual shader dump trace (fresh inspection in this turn)
Source: user-provided dumps(3).zip, final IR files from integration branch 994539f5cf58af49d23ca0a40f7b352c9c07d5da; not main or a complete game corpus. Textual SSA reference inspection only, no shader execution.
- VS e942b202 lines 710-726: select input -> %724, five XOR butterfly min steps -> %734, ReadLane31/63 -> %737, address %738 = %737 + %710, LoadBufferU32 #6. Lines 739-755: %737 feeds SGPR44 Phi %760, loop/range compare %772, shift %775 = %760<<5. Lines 755-769: another five XOR butterfly OR steps -> %791. Lines 782-824: SGPR46 Phi %812, nonzero test, FindILsb32 %820, item %821=%820+%775, constant-buffer reads and floating-point lane test %844. Lines 1510-1548: FP accumulation, clear selected bit %813, advance base %761 and reload next word. Both reductions flow to live Param5 exports (textual def/use reachability, not proof each dependency is observable for every input). This is a nested wave worklist, not a standalone reduction. Need R10 proof for foreign-item neutrality, base/range coverage, per-lane accumulation order and read-only data lifetime. The visible body guard includes range and spatial test; no proof it tests own worklist membership. Do not replace full reduction with local reduction just because pattern matches. If proof fails, compute replay requires guest wave membership.
- FS 836253ca: ReadLane %70 line55 used only in IEqual32; mask Phi %51, Ballot %72, removal lines112-119; selected path has implicit samples lines71,95 and explicit sample81. R09 candidate, derivative proof pending.
- FS 22d378cd: ReadLane %1767 line1931 used only in equality; implicit sample1946; mask removal1959-1966. R09 candidate, derivative proof pending.
- FS 7eaf40ad: ReadLane %459 line412 used in equality and four IMul32 (418,453,480,492) to form constant-buffer addresses; body includes implicit samples lines524,689,720,818; mask removal873-877. Need representative key substitution under selected-lane predicate, resource alias/epoch and derivative proof.
- FS b5c898c7: three ReadLane at187,302,384, each equality-only direct user; implicit samples203,317,327,401 in respective selected paths, mask removal213-220,335-342,407-414. R09 candidate for each loop, not certified.
- All six dynamic ReadLane sites across these four FS use FindILsb64 of loop-carried Phi and equality/ballot. No complete CFG/alias/derivative proof for any of the five shaders; no claim they need compute or can already stay native. Other residual FS (quad/ballot/write lane) and all baseline opcode contracts still require semantic review.

## 6. Design-only algebra experiment
Exhaustive synthetic 4-lane domain split into 2+2, 4096 mask input combinations, 1296 waterfall combinations (three keys, all active masks), 4096 worklist combinations (two bits, all per-lane masks and active masks), 5 counterexample sanity checks. Passed all. Tests confirm algebra of simplified contracts under stipulated hypotheses; not actual GCN semantics, real shader execution, 64-lane hardware mapping or Vulkan performance. Worklist tests compare ordered lane item traces, not numerical or memory effects. Negative examples show loss of foreign work, inactive predicate projection, min/OR differences and wave effect count. Counterexample sanity checks for the latter cases are simple assertions, not compiler tests.
```javascript
// Design-only algebra tests, synthetic 4-lane wave split into two 2-lane groups.
let maskCases=0,waterfallCases=0,worklistCases=0,negativeCases=0;
function check(x){if(!x)throw Error("contract failed");}
function bit(x,i){return (x>>>i)&1;}
for(let eligible=0;eligible<16;eligible++)for(let p=0;p<16;p++)for(let q=0;q<16;q++){
 const a=eligible&p,b=eligible&q;
 for(let i=0;i<4;i++){
  check(bit(a,i)===(bit(eligible,i)&bit(p,i)));
  check(bit(a&b,i)===(bit(a,i)&bit(b,i)));
  check(bit(a|b,i)===(bit(a,i)|bit(b,i)));
  check(bit(a^b,i)===(bit(a,i)^bit(b,i)));
  check(bit((~a)&15,i)===(1-bit(a,i)));
 }
 maskCases++;
}
function waterfall(keys,active,groups){
 let out=Array(4).fill(null),visits=Array(4).fill(0);
 for(const group of groups){
  let rem=group.filter(i=>bit(active,i));
  while(rem.length){
   const k=keys[rem[0]], chosen=rem.filter(i=>keys[i]===k);
   for(const i of chosen){out[i]=17*k+31*i;visits[i]++;}
   rem=rem.filter(i=>keys[i]!==k);
  }
 }
 check(visits.every((v,i)=>v===bit(active,i)));return out;
}
const partitions=[[0,1],[2,3]];
for(let k=0;k<81;k++)for(let a=0;a<16;a++){
 const keys=Array.from({length:4},(_,i)=>Math.floor(k/3**i)%3);
 check(JSON.stringify(waterfall(keys,a,[[0,1,2,3]]))===JSON.stringify(waterfall(keys,a,partitions)));
 waterfallCases++;
}
function worklist(masks,active,groups,ownFilter){
 let out=Array.from({length:4},()=>[]);
 for(const group of groups){
  let u=0;for(const i of group)if(bit(active,i))u|=masks[i];
  for(let j=0;j<2;j++)if(bit(u,j))for(const i of group)
   if(bit(active,i)&&(!ownFilter||bit(masks[i],j)))out[i].push(j);
 }
 return out;
}
for(let m=0;m<256;m++)for(let a=0;a<16;a++){
 const masks=Array.from({length:4},(_,i)=>(m>>>(2*i))&3);
 const x=worklist(masks,a,[[0,1,2,3]],true),y=worklist(masks,a,partitions,true);
 check(JSON.stringify(x)===JSON.stringify(y));
 worklistCases++;
}
const bad=worklist([1,1,2,2],15,[[0,1,2,3]],false);
const bad2=worklist([1,1,2,2],15,partitions,false);
check(JSON.stringify(bad)!==JSON.stringify(bad2));negativeCases++;
check(bit(15&0,0)!==1);negativeCases++; // predicate true but lane not participating
check(Math.min(7,3)!==7);negativeCases++;
check((1|2)!==1);negativeCases++;
check(1!==2);negativeCases++; // single wave-scoped side effect vs two half waves
return {maskCases,waterfallCases,worklistCases,negativeCases};
```

## 7. Completion criteria and remaining facts
Design defines topology analysis, proof rules and selection interface. Before production code: finish per-opcode effects/semantic registry with actual ISA references, control and mask proofs, real dump-specific R09/R10 obligations, actual guest mapping evidence for residual topology demand, review resource ABI and all gates. No PS4 or host GPU test in this turn; no claim of complete graphics coverage. Prefer native exact transforms if proven; otherwise fallback must reproduce observable guest input membership rather than guessed grouping.

## Corrected execution-stage and equivalence review
See [actual shader equivalence review](gpu_graphics_shader_equivalence_review.md), which supersedes earlier prefix-based stage labels and residual counts. e942b202 executes as TES (SPIR-V model 2), not ordinary vertex; the compute fallback must include tessellation input generation. Expanded final IR scan includes GroupUMin32: 18/257 (17 FS, 1 TES). Five R09 sites have pre-loop coordinate dependencies, one needs representative/address/Phi proof; R10 own-bit neutrality is unproved; six FS GroupUMin32 sites are R12 stutter-elimination candidates. No actual shader is certified; no GPU tests or production code. Design gates remain open.
