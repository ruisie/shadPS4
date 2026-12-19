# Graphics 同期と ordered GDS の実装仕様

対象は `refactor/gpu-shader-architecture` の `cc935b74`。TES・FS・LS/HS の GWS、Graphics の GWS/GDS 併用、draw/dispatch 間の引き継ぎ、Graphics の `DS_ORDERED_COUNT` を通常 PM4 経路へ接続する。本書は [統合設計](gpu_draw_dispatch_integration_design.md)、[GWS 永続化](gpu_cross_draw_gws_fmask_encoding_design.md)、[ordered count と共有割当](gpu_remaining_execution_cases.md) の実装手順を定める。物理 Wave 発行順の情報がない入力には、以下の host 非依存の互換モデルを選ぶ。

## 1. 通常入口と状態の寿命

1. `liverpool.cpp` の `ProcessGraphics` と `ProcessCompute` から `Draw`、`DrawIndirect`、`DispatchDirect`、`DispatchIndirect` に `{context_epoch, queue_id, map_generation, packet_sequence}` を値で渡す。Graphics ring の dispatch と親子 IB は Graphics の ID 0 を共有。ASC は `SubmitAsc` の 1-based queue ID と map 世代を coroutine の生成時に固定する。再開時も同じキーを使う。内部 API の診断用呼び出しは明示の私有 scope を渡す。
2. 世代と sequence は Liverpool が発行する。sequence は draw/dispatch の PM4 命令ごとに単調増加し、retry は再発行しない。間接 draw の record index は packet 内の入力配列順を使い、0 頂点・0 instance は実行を省略して元の index を保つ。ASC の map 成功で世代を払い出し、unmap は旧世代の新規受付を閉じる。旧世代の coroutine と参照が退役してから破棄する。割当が再利用されても新旧の state は独立。title context の生成・破棄と明示 GPU reset で context 世代を切り替える。IB、`SubmitDone`、レジスタの ClearState は同じ世代を使う。
3. `vk_rasterizer.cpp` の virtual 経路選択前に全有効 stage を確認する。native translator は GWS または ordered count を検出したら virtual 必須として返す。native pipeline・HLE・空 scissor の早期 return が VS/LS/HS/TES/GS の有効な副作用を飛ばさないよう順序を調整する。空 scissor では必要な前段を実行し、FS cohort と attachment 更新は空。zero dispatch と zero-work indirect record は同期状態も変更しない。
4. Renderer の packet 単位の作業状態は `{queue key, base versions, GWS working entries, private GDS, writeback plan}`。record を順に実行し、成功した record の出力を次 record の入力とする。retry は開始時の snapshot に戻し、観測済みの resource discovery 情報だけ引き継ぐ。timeline 上のゲスト可視更新は最後の record まで成功してから行う。

## 2. GWS の保存・復元

- `virtual_gws.h` に永続状態の import/export を追加する。通常 allocation は base 0/count 64、各 ID は `{mode, counter, version}` で初期値は Uninitialized/0/0。partition 付きの診断経路は別 allocation identity。既存の Compute の `virtual_gws_storage` と groups/waves/base/count による再利用判定をこの方式へ置換する。
- stage 開始時に `MakeGwsStorage(groups,waves,partition)` を呼び、参照する ID に Neutral/Semaphore の mode と counter を書く。待機枠、producer、head/tail、barrier 世代、ownership mask は新規に生成。完了時に `GwsQuiescent` を確認して永続化対象を抽出する。Barrier はローカルに閉じ、同じ ID の次 stage 利用には再 INIT が必要。Barrier 使用後はその ID の永続状態を Uninitialized として公開する。Neutral のままの INIT は後続 stage の semaphore 使用に渡せる。
- `SynchronizedStageContract`、`DrawSynchronizedBatch::{Create,Output}`、`ExecuteCertifiedStage`、CPU/Vulkan backend の同期 API に seed と結果を渡す。既存の明示参加者 API は seed 未指定なら空で開始する。Compute も同じ import/export を使い、group 数の違う dispatch が同じ counter を読める。
- `CompileVirtualProgram` の `Op::Gws` から PC、function、offset、静的に列挙できる M0 由来 ID を記録する。同期前に列挙された ID を確認し、実行時にも `GwsRelativeResource` の結果を照合する。解析が有限集合を絞れない queue-local 入力では 64 ID 全体を snapshot し、実際に到達した命令の時点で範囲と初期化を検査する。別 queue の共有を推定するときは全参照 ID の静的列挙を必須にする。
- INIT は ID ごとに stage 開始から最初の有効な同期操作として 1 回許可する。初期化済み ID も stage 開始時点で参加者が未使用なら再 INIT できる。実行中は touched/initialized-by-wave を stage scratch に持ち、2 回目の INIT、別の操作後の INIT、未初期化のまま到達した使用を失敗とする。active wave の最低レーンが既存の値入力を供給する。空 EXEC は状態を変えない。初期化の必要な producer を後段に置く依存は、前段の終了前に解決できなければ失敗する。
- ready wave を安定した参加順で巡回する。待機の発行と解除は既存 GWS ABI の PC 照合を使う。全 wave を一巡して新規退役・PC の進行・待機登録/解除・counter 変化がどれもなく、全未終了 wave がブロック中なら進行不能とする。通常命令だけのループには既存 instruction budget を使う。待機中の barrier や semaphore は packet をまたいで持ち出さない。

### 別 queue を結び付ける場合

`gpu_remaining_execution_cases.md` の優先順を採る。明示 allocation を最優先、次に一意に観測できた PM4 の signal/wait、最後に queue-local。Liverpool の PM4 signal が実際に書き込んだ range・bit/mask・値・書き込み世代を記録し、wait の成功時に実際の writer と照合する。初期メモリ値、別世代の書き込み、競合 writer は推定に使わない。signal 時点で公開済みの INIT を候補にし、一意な producer と consumer ID を同じ ledger slot に結び付ける。明示 allocation は registry 入力の scope/base/count/寿命を検証する。推定による結合は consumer に独立した初期化済み state がある場合は行わない。再 INIT・unmap・reset で世代を切り替え、既に lease を取得した packet が退役してから旧 binding を解除する。PM4 wait 中に registry lock を保持しない。

## 3. Stage ごとの組み立て

参加者は実際の replay planner が作った index 順を使う。各 planner で参加者の数、各 wave の lane 数、stage-local LDS・scratch の上限を検査し、先頭 wave の起動前に参加の列挙を完了する。stage に参加者がなければ成功として先へ進み、ledger を変えない。参加集合と実行時の wave の数・順・幅の不一致は結果公開前に失敗する。

| Stage | 参加者を確定する位置と変更箇所 |
| --- | --- |
| VS/ES | `BuildTriangleDraw` の record ごとの plan に `NextVertexWave` を適用する。`EvaluateVertexStage` の参加順と共有する。 |
| LS/HS | `ExecutePatchTriangleDraw` から実際の `PatchWork` を record→instance→residency→patch 順で列挙。`PatchExecution::PrepareLocal/PrepareHull` が作るその phase の workgroup を使用する。 |
| TES | `ExecutePatchTriangleDraw` の `BuildReplay` の成功直後、`replay.waves[].count` で参加表を作り、`wave_contexts` と同じ順に `TessellationStage` へ渡す。 |
| GS | 前段の final primitive list が揃った時点で `ExecuteGeometryStage` が列挙する。patch 境界と stream 容量で切る wave 分割を一つの helper にし、Renderer の再計算を削除する。tessellation 後も同じ生成関数を使う。 |
| FS | `CollectTriangleFragments` の `DeferredFragment` と `participants` を使用。raster→sample/quad→実際の `PrepareDrawFragment` の順で全参加者を作り、収集完了時に参加表を確定する。 |

### Stage 接続の詳細

- VS/GS の現行 Renderer の `ReplayShaderAdmissible` では同期許可引数が既定値のままなので、参加者作成より前に GWS が拒否される。最初の変更で「当該 stage に同期実行計画を必ず供給する」判定を前置し、最後の同期許可引数まで伝える。実行時の再検査には実在する plan を要求する。
- LS/HS はどちらか一方だけが GWS を使えるよう、`SynchronizedPatchStages` の両ポインタ必須条件を phase 単位へ変える。同期 phase は全 residency の独立 workgroup を batch に並べ、非同期 phase は既存実行ルートを使う。LS 完了後に同じ residency の LDS と offchip を保持して HS を用意し、HS 完了後に因子を検査する。複数 patch を同じ group に詰める既存 residency では `EvaluatePatchResidency` の merged LS/HS 入力構築を helper に分け、同じ merged group を同期実行にも渡す。LS と HS で wave 数が違う場合、phase を分け、後段ごとに ABI の参加者を作り直す。group 当たり wave 数が混在するときは参加 wave の prefix table で global wave index を割り当てる。CPU/GLSL の group×固定 wave 数の計算を同じ lookup へ更新する。
- TES は culled patch を除いた replay plan を使い、`EvaluateSynchronizedTesStage` に patch ごとの LDS と read-only offchip scratch をそのまま渡す。LS/HS の scratch を付け替える時点で GWS は mode/counter のみ引き継ぐ。
- FS の同期指定を「予定 count を既に持つ入力」と「raster 完了時に count を決める入力」の両方に対応させる。後者は collection 中に `GwsMaxGroups`、quad/event 上限、保持 bytes を検査。空 scissor/全 cull は FS の空 cohort。LateZ では先に全 cohort を起動し、既存の consume 順で event を発行して merger に渡す。EarlyZ/ReZ は [既存の depth/副作用規則](gpu_remaining_graphics_cases.md#rezearly-判定と-shader-副作用) の admission mask で参加者を作り、順序を決められる early Z/S 更新は private attachment 上で行う。後続 fragment の admission が前の shader 出力に依存する形では、その依存で確定する cohort ごとに実行し、別 cohort の参加者を必要とする barrier は進行不能として扱う。
- FS の同期命令に限り、互換モデルの副作用マスクを `EXEC & export_lanes` とする。helper は quad 計算に残るが、同期命令の値入力と counter 変更には参加しない。待機登録時に PC と資格マスクを保存し、再開時に一致を確認する。`WaveState` の FS 専用フラグを GPU ABI に渡し、CPU `ExecuteGws` と Vulkan 参照 kernel の GWS 経路を同じ処理にする。FragmentLanePrivate LDS は波の checkpoint 内で独立して保持し、GWS との併用を許可する。レーン別 LDS の `S_BARRIER` は既存どおり拒否する。非 FS と Compute のマスク規則は維持する。
- 複数 record の同期処理では `ExecuteTriangleDrawBatch` の単一 record 制約を packet journal で置換する。従来の record/primitive/sample の event 順を維持して次 record へ進む。同期 release の可視性や attachment を参照する次 record は、先行 record の private 結果を確定してから snapshot を構築する。

## 4. Graphics GWS と GDS を同時に使う

実装中の通常モデルでは、GWS と `DS_ORDERED_COUNT` は異なる shader stage であれば併用できる。
Renderer が持つ stage 順に各 stage contract を一つずつ実行し、GWS ledger と ordered GDS payload は
それぞれの private state に保持する。LS/HS は同一 patch の LDS 引き継ぎ順で実行するため、
GWS を使わない側には GWS state を import/export しない。どちらの state も draw transaction の
commit までゲストから見えない。通常 GDS は複数 stage で共有し、可換 reduction の分類と draw-wide
ownership/access plane で競合を処理する。通常 GDS を使う stage が draw 内に一つだけなら、同一 stage の
GWS と通常 GDS も許可する。その stage の GDS binding を shader resource table から外し、
`SynchronizedStageContract::gds` に渡す。`DrawSynchronizedBatch` が新しい `GdsDispatchSnapshot` と
ownership/access plane を作り、同じ batch 内で GWS と GDS の競合を検査する。ordered GDS と GWS の
同一 stage 併用、同一 stage GWS+通常 GDS と別 stage の GDS の併用、ordered と通常 GDS の混在、
間接同期 cohort は拒否する。stage の実 wave 発行順は互換候補で、PS4 実機では未確認。

1. `ExecuteVirtualGraphics` の snapshot 取得を packet の private GDS payload と stage の mutable metadata に分ける。payload の初期値は `BufferCache::GetGdsBuffer()` から先行コマンドの可視化後に一度読む。通常 draw の GDS 追跡を使う stage と同期 stage の両方が、同じ private payload の最新値から開始する。同期 stage の GDS は `SynchronizedStageContract::gds` に渡し、同じ GDS を VMEM bindings に挿入しない。
2. 同期 stage は `DrawSynchronizedBatch::Create` が作る `GdsDispatchSnapshot` を使う。payload と access/owner/last-group の 4 plane は CPU と Vulkan で同一。取り込み時に metadata を 0 で初期化し、stage 内 checkpoint の間はそのまま保持する。終了時に exported payload の長さを検査し、private GDS のみ更新する。GDS の論理順が確定した stage 終了で ownership を閉じ、次 stage のローカル ID が前段と衝突しないようにする。
3. `waitcnt` による drain の証明は compiler の全 predecessor 分析を使う。既存 `GwsGdsMetadata`、full/partial barrier、semaphore producer の検証に従って GDS ownership を更新する。VMEM/image の phase 間共有は `DrawSynchronizedBatch::ProveIndependent` の range 記録で検証し、release/acquire fence は既存の明示的な可視性条件が成立する箇所だけ登録する。別 stage の token に producer group ID や ownership を流用しない。
4. `Snapshot::View` を stage 内検証用 snapshot と draw 全体の private backing に分ける。`CertifiedDrawTransaction` に通常の stage と同期 stage の両方の journal を登録し、GDS の物理 byte 範囲は一度だけ保存する。静的に解決できない descriptor fault は {`stage, record, PC, wave`} で外側の retry に返す。途中の stage は再公開せず packet を先頭から再実行する。元の実行器の coherence ポインタを単に外して mutable snapshot を共有する方式は使わない。

## 5. DS_ORDERED_COUNT

### Decode・値・アドレス

- `format.cpp` の DS opcode 63、`decodeInstructionDS` の `src[0]`（word 1 の bits 7:0）を value VGPR として保存する。旧 `GdsAccess32` の固定 +1 経路から新規 `Op::GdsOrderedCount` へ移す。命令表現は `dst=VDST, a=value VGPR, b=0, imm=offset0 | offset1<<8`。hardware stage は dispatch 側の明示値で検査する。旧エンコードの `offset0` は 4-byte aligned で最大252、`offset1[7:5]` は0、done は release を伴う。CS=0、PS=1、VS=2、GS=3 は公開 LLVM の値。通常モデルでは stage=2 を VS/ES/TES と LS/HS の頂点処理群に割り当てる。stage=3 は GS 専用。LS/HS の割り当ては互換モデルの仮定とし、対応表に実機 profile の差し替え口を設ける。stage 不一致は PC 付きで診断する。
- wave は M0 と、`EXEC` の最低 set lane の VGPR を読む。Graphics の FS は §3 の副作用マスクを使用する。空のマスクは PC のみ進む。M0 上位16 bit を byte base、下位16 bit を byte size とし、64-bit に拡張して base が4-byte aligned、offset が size 内の完全な 4 byte を指す、base+size が snapshot 範囲内であることを検証する。物理 word は `(base+offset0)/4`。ソースの definedness、VDST レジスタ番号、GDS ownership をすべて検査し、old を返す選択 lane の defined bit を立てる。VDST の旧値は入力に用いない。
- ordered request の状態は APPEND/CONSUME と別管理。同一物理 word を読む通常 GDS 命令には同じ payload を見せる。ordered と通常 GDS access の同一 word への競合が既存 GDS ownership 規則で順序付けられない場合は、結果を公開する前に失敗させる。

### 順序・checkpoint・退役

- 各 stage が `{record, stage ordinal, cohort/group ordinal, wave ordinal}` で immutable な参加表を構築。前段の出力依存がある stage は前段終了後に登録する。実行器は wave を host 到着順で並べ替えない。アドレス候補が静的に列挙できる場合は各 counter に先頭未退役 wave と owner を持つ。動的で列挙不能な割当は stage の ordered 命令を一つの参加順に直列化する。M0 によって割当範囲も変わり得る場合は、その stage の GDS 全体を同じ予約対象とする。通常命令はほかの wave も実行できる。動的経路でも done は当該 address のみを退役させるため、wave の最後の address 未確定なら wave END まで次 wave を進めない。
- 要求状態は `{wave, pc, dynamic_ordinal, address, lane, value, flags, phase, old}`。phase は Pending/Granted/Retired 相当。先頭 sequence かつ owner が空または自身のときだけ grant する。grant は old を読み add（U32 wrap）または swap を一度だけ private payload に反映し、old を checkpoint に残す。retire は同じ PC と動的番号で照合して選択 lane に old を書き、PC を進める。CPU、serial GLSL、cooperative GLSL は同じ ABI version と検査を使う。cooperative は wave leader が state を更新し、既存 barrier を通して selected lane だけが書き込む。
- release は owner を解除、done は当該 counter に対する wave の枠を終了する。release だけでは同じ wave の再要求が可能なまま枠を維持する。owner も pending もない wave が END したら残りの枠を退役。owner/pending を残した END、done 後の同じ address への再要求、同一 checkpoint の PC・動的番号不一致は失敗。先行 wave が GWS 待ち、後続 wave が ordered grant 待ちなどの循環は §2 の進行不能判定へ返す。
- GDS word は packet commit 後に次 packet が再取得する。sequence cursor、owner、pending、返却スロットは毎回新規に作る。独立 queue で同じ範囲に到達した場合の順序は PM4 同期と existing buffer hazard を使う。GWS ledger の queue key や stage code を物理 GDS アドレスに足さない。

packed state は `virtual_wave_gpu_abi.h` の raw binding に新規 kind として追加する。U32 の並びを次のように定め、`AppendRawBuffers`、binding 検査、`virtual_wave_reference.comp` の両 variant が同じ範囲検査を行う。

| 領域 | U32 の並び |
| --- | --- |
| Header | version, group_count, wave_count, domain_count, slot_count, stage_code, flags, reserved=0 |
| Group table | group_count+1 個の wave prefix。先頭0、末尾 wave_count |
| Wave record | pc, dynamic_ordinal, word_address, domain_index, lane, vdst, value, flags, phase, old。phase は 0 idle、1 pending、2 granted、3 ended |
| Domain record | word_address, slot_first, slot_count, next_slot, owner_wave。動的割当の address と owner 無しはそれぞれ `UINT32_MAX` |
| Slot table | wave_index, retired（0/1）。domain ごとに wave_index 昇順。動的割当の done/owner は GDS word index ごとの表で保持し、所有者・done をその allocation の先頭 wave に限定する |

Header flags の bit0 は動的 address 予約、bit1 は FS 副作用マスク。Wave flags の bit0/1/2 は release/done/swap。動的モードの Slot table の直後に GDS payload の word 数だけ U32 を置き、bit0 を owner、bit1 を done に使う。次 wave への進行時にそこを全消去する。他の bit と reserved は0。PC は virtual 命令 index、動的番号は wave 内の単調増加値。dynamic_ordinal があふれる前、または既存 storage/人数上限を超える前に失敗する。CPU と GLSL の trace には raw GCN PC も program metadata から戻す。旧 packed profile は ABI mismatch で停止する。

## 6. 公開と実装順

1. 結果の公開前に GWS version、allocation 世代、GDS と VMEM の書き戻し範囲、attachment、query、全 staging/descriptor を検査して確保する。共有 slot は短い lease で確保し、競合 version の旧結果は破棄して必要なら再実行する。既存 guest resource の Vulkan 更新は検査済みの command list として記録し、packet が成功した時点で ledger version と query を進める。失敗し得る処理を最初の guest 書き戻し命令より前に移す。Vulkan device loss は device 全体のエラー経路へ送る。
2. 独立変更の単位は (a) Renderer の同期許可引数と queue ledger、(b) GS/TES/LS/HS の参加表、(c) FS deferred cohort、(d) GDS 私有 payload と publish、(e) ordered 専用 op と packed scheduler、(f) PM4 による別 queue の共有。ordered の decode/CPU は (a)～(d) と並行できる。通常 entry の許可条件は対応単位が Renderer、CPU、Vulkan の全境界で接続された段階で切り替える。
3. 既存 Vulkan draw を確認する際の独立した前提修正。現行 fragment merger ABI v7 の mask word 28 は色配列の MRT6.r と重なる。出力 stride を37、mask index を36、ABI version を8に更新し、host と GLSL を同時変更する。C++ 側は全 sample の検査後に mask と attachment を反映し、CPU 側も同じ成功時のみの publish とする。8 MRT の色と cover mask が同時に保持される fixture を使う。

| 確認 | 期待値 |
| --- | --- |
| queue・形状の変更 | draw INIT 1 → 同じ Graphics queue の別形状 dispatch ACQUIRE → 次 draw SIGNAL。counter は 1→0→1。Graphics IB・SubmitDone を挟んでも同じ値。ASC slot 再利用と title reset は初期状態。 |
| stage と FS | LS→HS→TES→GS→FS で producer 完了後に同じ ID を使える。全 cull は FS の操作 0。helper のみ・空 EXEC は操作 0。後段の signal を前段が待つ場合は packet 失敗。 |
| GDS | drained GWS で公開条件を満たす書き込みを後続 wave が読み、別範囲の owner は保持。後段の export/merge が失敗したら guest GDS、attachment、query、ledger はすべて旧値。 |
| Ordered | 初期値7、先行 wave +1、後続 +256 が先に到着しても old は7/8、最終264。次 dispatch の +3 は old 264・最終267。release のみ、done 後の再要求、swap、U32 wrap、空 EXEC、VDST/value alias、checkpoint 再開、別 word の並行 grant を個別比較。 |
| 別キュー | 同じ世代の PM4 signal/wait と一意な INIT がある場合のみ ledger slot を共有。別 signal 世代と競合 INIT は独立。共有後に一方の publish が失敗しても counter は消費されない。 |

CPU、serial GLSL、cooperative GLSL の比較対象は VGPR の値と defined mask、PC、request/retire、GDS payload、GWS mode/counter とする。Renderer では直接/間接 PM4 と資源書き戻しまで確認する。GTX 1660 Ti の実行と PS4 の実 wave 発行順・FS helper の同期関与・混成 stage の物理割当の照合は別記録とする。
