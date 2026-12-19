# メモリ・シェーダー実行の残ケースの設計

基準 `95621078`。本書の通常モデルは [命令・メモリ・画像の規則](gpu_remaining_execution_decisions.md)、[代替処理と入力境界](gpu_fallback_input_design.md)、[通常 draw・dispatch の統合](gpu_draw_dispatch_integration_design.md) に接続する。

## Graphics と複数コマンド間の DS_ORDERED_COUNT

実命令の `offset0/4`、`offset1` の `release/done/stage/swap` は既存 decoder と [Sea Islands/LLVM の対応](gpu_guest_semantics_resolution.md#ds_ordered_count) に従う。旧 ABI の `inst.a=inst.b=0` に依存する単一 wave の wave-counter 形とは分離する。新しい virtual op は実命令の value VGPR と VDST、raw offsets、stage の宣言を保存する。M0 は動的に読む。初期モデルは `M0[31:16]` が allocation base、`M0[15:0]` が byte size、counter は `base+offset0` の 32-bit GDS word。ステージ値を物理アドレスへ足さない。異なる stage の counters が同じ word を指せば値を共有し、順番は packet/stage の依存順に従う。allocation base/size は GDS snapshot の mapped 範囲と照合する。

1. 受付順のキーは `{context epoch, queue, packet sequence, indirect record, stage ordinal, cohort/linear group index, logical wave index}`。`DrawSynchronizedBatch` と virtual Compute planner は予定の wave を stage 開始時に列挙する。stage 間で後段 wave の生成が前段 export に依存するとき、前段が完了してから次 stage を登録する。同一 queue の次 packet は先行 packet の publish 後に開始する。実 GPU の CU 数や host workgroup の到着時刻は順序の入力にしない。
2. 順序の namespace は `{queue epoch, GDS allocation generation, counter byte address}`。使用し得るアドレスが CFG と実効 M0 から列挙できる場合は各 namespace に予約枠を置く。動的アドレスで事前列挙できない場合はその allocation の全 ordered work を wave 単位の列挙順で直列化する。どちらも最前の未退役 wave の要求から処理する。値を読むレーンは EXEC の最下位、空 EXEC は進行枠の登録以外にメモリ・VDST を変えない。入力・VDST の definedness を確認してから `old=word`、add は `old+value mod 2^32`、swap は `value`。選択した old を EXEC の全 lane に返す。
3. 要求は `{wave identity, PC, dynamic iteration, address}`。待機時は PC と結果を維持。grant 後に旧値と新値を journal に記録し、再開時に同一要求を二重適用しない。release は lock holder を外し、done は同じ counter の当該 wave の順番を退役させる。release のみでは後続の wave に進めない。残す要求のない wave が END に到達したら枠を退役。保持した lock や pending request がある END は guest protocol failure。予定にない request や done 後の同一 slot への新規 request は失敗。
4. 次の draw/dispatch へ保持するのは、`BufferCache` が所有する GDS word の値。同一 context の同じ backing 範囲であれば、先行コマンドの snapshot と writeback により継承する。scheduler の予約枠、lock、pending、return slot は各 packet の開始時に作り直す。`DS_APPEND/CONSUME` の wave counter 状態へ変換しない。明示 GDS コピー・初期化・リセットは既存の物理 word 更新として次の snapshot に反映する。独立 queue の同じ GDS word へのアクセスは既存 PM4 同期と byte hazard が順序を要求する場合に限り関連付ける。
5. 値を供給する命令形の根拠は公開 ISA/LLVM の value 入力。旧 PS4 互換形の in-place 遷移を残す場合は、固定 opcode/operand/出力形の一致を先に判定し、同じ raw 命令を二つの意味に割り当てない。実装の通常モデルは add/swap の value を保持する上記の方式とする。既存 save/restore の version を上げ、CPU、通常 GLSL、協調 GLSL の planner が同じ pending ABI を使う。

期待値は GDS 初期値7。最初の draw の wave 0 は +1、wave 1 は +256。wave 1 が planner に先に要求を出しても、返り値は `[7,8]`、終了は264。次の dispatch の +3 は264を返して267。先行 draw の publish に失敗したとき、次の dispatch は7を読む。空 EXEC・release のみ・継続・swap・reset・別 address を別 fixture にする。生成順の採用はホスト独立の互換モデルで、PS4 が同じ順で wave を発行することの証拠としない。

## 別キュー間の GWS 共有

最終モデルでは `GwsAllocationSnapshot` の世代と同期元を識別する allocation registry を使い、producer/consumer の関係が確定した物理 resource ID だけを共有する。現行 renderer には、その registry がまだない間の互換候補を実装した。GFX7 `GWS_VMIDn` が明示した範囲、または実験用 partition の同じ物理 ID を、Rasterizer 所有の ledger で共有する。完了済み dispatch の後に投入された次 queue の操作は先行値を読む。仮想実行を mutex で直列化し、queue reset は最後の参照 queue が reset した ID の値だけを消す。この候補は PM4 signal の address/generation と GWS `INIT` の関係を証明しないため、PS4 の割当・同期を再現した証拠ではない。consumer を止めたまま producer を進める同時 queue scheduler、pending wait、allocation generation/lease は未実装であり、そのケースは失敗として返す。

次段階の registry は `Liverpool` context が所有し、物理 profile と仮想 profile で同じ形式を使う。`GwsAllocationSnapshot` の epoch を resource ID に必ず付ける。共有割当の登録は次の2方式を許可する。

- **割当レコードがある場合**。対象 `{context, allocation identity, base, count, scope queues, effective sequence, end}` をそのまま使う。上書き前に古い lease が完了していることを確認。物理 counter の capture から取り込めるのは waiters のいない初期化済み entry。raw の HEAD/INDEX だけから range 所有者を作らない。
- **仮想割当の推定**。同一 title context 内で、producer `INIT` から consumer までの順序が既存 PM4 `WAIT_REG_MEM`/semaphore とその実際の書き込み先・世代から確定する場合に限る。その区間内の両 queue の完全な GWS 参照 ID 集合が静的に得られ、同一 ID に競合 INIT がなく、consumer の依存 INIT が一つだけの場合に、その ID を共有する互換モデルを採用する。予約する範囲は single ID、共有キーは `{context, canonical sync physical span, sync event generation, relative id}`。同じ数字の ID だけ、同じ shader hash だけ、時刻の近さだけでは束ねない。consumer の先行条件が未確定の場合は submission を保留し、既存 PM4 wait の予算と停止状態を使う。

### 通常起動での共有選択と公開

1. PM4 の signal は `{context epoch, backing range, bit/mask と値または semaphore token, signal generation, producer queue/sequence}` を残す。wait は実際に条件を満たした signal と結び付ける。同一 address の別世代、初期値だけで成立した wait、writer を一つに絞れない wait は自動共有の根拠に使わない。producer には、signal より前に同じ queue で公開した GWS `INIT` の `{relative id, init PC, allocation generation, ledger slot}` を記録する。
2. consumer の最初の GWS 操作前に候補を求める。明示 allocation を優先し、次に、対応する signal と一意の producer `INIT` による共有を採用する。consumer に独立した初期化済み entry がある場合や候補が複数ある場合は queue-local を使用する。未初期化なら通常の GWS の初期化要件に従い失敗する。推定共有に物理 VMID の割当を要求しない。
3. registry entry は producer がすでに持つ同じ ledger slot を参照する。後から consumer が判明した場合も、counter をコピーして二つに分岐させない。両方の queue/ID を同じ entry へ結び付ける際は、先行 operator が未公開の結果を持っていないことと、`INIT` の generation が変わっていないことを調べる。該当 slot を取得した packet は version 付きで snapshot し、既存の GDS/VMEM/renderer の公開条件を満たしたときだけ更新する。成功前に失敗した操作は counter を消費しない。
4. 共有は同じ割当世代の両 queue が参照を続ける間維持する。`INIT` による再利用、free/reset、queue mapping の失効は、保留中の操作が退役後に binding を破棄する。別世代の signal が自動で旧 allocation を再利用しない。待機中に producer queue を進行できるよう scheduler は host lock を保持しない。VMEM/GDS への可視性は元の PM4 同期と range fence に従う。

### 公開 GFX7 資料から復元できる割当

- Linux `gfx_v7_0_ring_emit_gds_switch` は Graphics と Compute の両 ring に同じ切替を使う。`WRITE_DATA` の register destination (`DST_SEL=0`) に `GDS_VMIDn_BASE/SIZE` と `GDS_GWS_VMIDn` を書く。公開ヘッダでは register 番号は dword 単位で GDS base `0x3300+2*n`、size `0x3301+2*n`、GWS `0x3320+n`。GWS raw は `base=raw&0x3f`、`count=(raw>>16)&0x7f`。count=0 は無割当、範囲外や予約 bit が立つ入力は診断する。GDS base/size の別フィールドを GWS の base/count に変換しない。 [発行コード](https://github.com/torvalds/linux/blob/v6.12/drivers/gpu/drm/amd/amdgpu/gfx_v7_0.c#L3998-L4034) · [ビット定義](https://github.com/torvalds/linux/blob/v6.12/drivers/gpu/drm/amd/include/asic_reg/gca/gfx_7_2_sh_mask.h#L15085-L15092)
- `ProcessGraphics` と `ProcessCompute` の `WriteData` は、Linux GFX7 ring switch と一致する `0x3300..0x333f` の GDS base/size、GWS、OA VMID registers だけを whitelist として queue-local に記録する。各 register の defined bits 以外は拒否する。switch register の VMID 添字を追跡し、最後に観測した VMID の GWS raw base/count と GDS base/size を、その queue の実行対象として使う。GDS base/size は dword 単位という候補で解釈し、GDS snapshot の byte base/limit に変換する。M0 の相対範囲も割当内に制限する。対象 VMID の base/size が不完全または size=0、割当が物理 GDS を越える、あるいはアクセスが割当外なら shader の admission/execution を拒否する。OA は捕捉のみで sampling/profiling 効果には使わない。任意の register write は受理しない。`PM4CmdSetBase::GdsPartition` は列挙値だけが確認でき、現行 `ProcessGraphics` では indirect 用 `SetBase` しか処理しない。
- publish された VMID assignment と各 ring の実行文脈（仮想 VM mapping）を対応させてから `GwsAllocationSnapshot` を作る。同じ assignment epoch かつ同じ物理 resource ID のみ共有。例は VMID2 の register `0x3322` に base=8/count=4 の `0x00040008` を書き、relative 0..3 を physical 8..11 とする。別 VMID の重複範囲は allocation identity が明示共有を示す場合だけ許可する。PS4 側がこの switch を出す経路、queue と VMID の対応、再割当時の初期化タイミングは別の入力観測が要る。

例は Graphics が ID3 を INIT 1 して VMEM flag を公開、ASC は対応 flag の同じ世代を待って ID3 を ACQUIRE。既定の scope が異なる別 title/別 sync flag の ID3 は共有しない。競合 INIT が二つある場合は推定割当を作らず、実際の allocation 情報が必要なケースとして残す。同期なしでも PS4 の物理 partition が共有されている入力と、その base/count の取得は未確定。

## 知っている opcode の未対応 variant

既知 opcode は共通 bounded decoder と既存 SSA/virtual ALU を使用する。命令に現れる operand の形、modifier、出力に応じ次の処理に決める。raw encoding 自体の判定は [GWS・FMASK・修飾子仕様](gpu_gws_fmask_modifier_design.md) と [VOP3/VOP3P 追加設計](gpu_cross_draw_gws_fmask_encoding_design.md) が優先する。

| 形 | 通常モデルでの計算順・接続 |
| --- | --- |
| `V_CMP_LT_U16` の不足 format 行 | VOPC の unsigned 16 比較として有効な PS4 variant を登録。`DecodeIntegerCompare16` の field type から `u16(lhs)<u16(rhs)`。既存 VCC 更新を用い、到達できる inactive lane に結果を作らない。opcode の alias と selector は隣接 opcode の raw 格納を比較する。 |
| plain／OP_SEL の `V_SUBREV_F16`・`V_LDEXP_F16` | half の選択→MODE input flush→reverse subtract または指定 exponent による scale→round/output flush→half merge。LDEXP の指数は浮動小数点値へ変換せず、命令の signed 整数 operand として保持。幅は既存 half オペランド宣言に従う。 |
| `V_LOG_LEGACY_F32`・`V_EXP_LEGACY_F32`、`S_SETKILL` | 既存 evaluator の category/type を format table の同型命令から埋める。legacy の数学的 special value と rounding は既存 virtual op を使用。SETKILL の raw immediate bit0 を `Op::SetKill` へ渡し、discard の lowering に変換しない。 |
| SDWA/DPP の known width・known selector | decoder が normalized operands を生成し、[修飾子仕様](gpu_gws_fmask_modifier_design.md#3-sdwadpp-の命令別実装表)の実装順を選択。比較・carry、VCC/EXEC、SGPR pair の side effect がある形は、ベクタ値と副宛先を同時更新。非対応 native operand はそのまま virtual へ引き渡す。 |
| `S_GETREG_REGRD_B32`・`S_MOV_REGRD_B32` | 通常の非 debug shader で REGRD backing が供給されない形は起動時の `UnsupportedGuestState`。debug context を導入する場合の operand と read timing は context の入力仕様に依存する。通常の SGPR へ alias しない。 |

### 近縁世代で一致する既知命令を採用する

1. 共通 decoder のキーを `{guest variant, raw family, raw opcode, extension kind}` とし、target の format 行があればそれを優先する。format 行が不足している場合、現行の enum/format、公開の近縁世代資料から互換行を**事前に**作る。opcode 番号だけの一致は採用条件から外す。両側で命令長、op/selector の位置、入力幅と型、副宛先、EXEC/VCC/SCC、例外、メモリ効果が一致し、target table の別命令・予約値と衝突しない組だけ登録する。参照資料と対象 guest variant を行に記録する。実行中に別世代の decode を順番に試さない。
2. 互換行は正規化した operands を既存 virtual evaluator へ渡す。`V_CMP_LT_U16` は VOPC op `169` の unsigned 16-bit の比較として比較群に接続する。サイズや宛先を命令群から確認できる既知の half、legacy FP、SETKILL は上表の計算規則へ接続する。SDWA/DPP の追加は [修飾子表](gpu_gws_fmask_modifier_design.md#3-sdwadpp-の命令別実装表) の operand/ABI と同じ判定を通す。互換行ごとに plain、有効 modifier、予約 selector、長さ不足、CPU/GLSL の raw bits と状態を比較する fixture を追加する。fixture を合成できる既知行に PS4 capture は必須としない。
3. 既知の演算で副作用の候補が割れる行、命令群を特定できない token、target の予約領域は互換行を作らない。到達時は shader/stage、PC、raw words、`UnsupportedOperand`／`UnknownEncoding`／`ReservedEncoding` を返す。到達不能ブロックを許容する条件は [bounded decode の CFG 判定](gpu_fallback_input_design.md#3-未分類エンコードで実行経路が止まる条件) を使う。失敗時は他命令の副作用を公開しない。
