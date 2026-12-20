# 残項目の実装詳細 — 命令、Wave64、メモリ、テクスチャ

基準は `13ee5a3d`。[残項目の一覧](gpu_remaining_implementation_spec.md)の 1〜4 節を
具体化する。以下の新しい型と関数名は実装時の提案。既存型と同じ用途なら既存型を拡張する。
テスト値は、明記した候補モデルの期待値、現在のコードの期待値、実機で期待値を採取する
入力を区別する。

## Wave64 の状態と命令実行

| 対象ファイル | 変更箇所と処理 |
| --- | --- |
| `frontend/translate` と `virtual_gcn_compiler.h` | opcode、encoding、修飾、stage、利用可能な guest state を照合。native の拒否で PC と理由を保持し、個別の virtual 適用条件を判定する。同じ命令を二度発行しない。 |
| `virtual_wave_executor.h` | `WaveState` の EXEC、valid、VCC、definedness、SGPR、VGPR、export mask を使用。命令の前に read-set を固定し、ソースを全て評価、定義域を検査した後に書く。失敗時は PC と宛先を維持。 |
| `virtual_wave_reference.comp` | 64 レーンを論理 index 0..63 で参照。共有 scratch は `source[dword][logical_lane]`、defined/active は各二語。cooperative では scatter → 同一 workgroup 内の全 invocation が barrier → gather → barrier → 更新。inactive ホスト側も barrier に参加する。 |
| `virtual_workgroup_executor.h` | `Step` の barrier で各 wave の待機世代と fence 種別を保存。参加マスクと arrival mask が一致したときのみ該当スコープを公開し、待機 wave を一斉に次世代へ。停止と guest の完了を別状態にする。 |
| `virtual_wave_gpu_abi.h` | 新規 checkpoint 項目が必要なら既存固定 offsets の末尾に配置し ABI 更新。書き出し/復元のテストは low/high、PC、停止、branch-stack、definedness、未公開 write の全項目を比較。 |

動的 barrier の判定にホスト invocation ID を使わない。既存 Workgroup 内の全参加 wave
から、仕様上完了済み wave を除いた集合を使う。待機世代が割れた状態で runnable が
なくなれば同期失敗。外部待機が予約済みなら checkpoint を返す。GPU の cross-workgroup
spin は使わず既存 GWS dispatcher へ戻す。予算切れでは未公開変更を破棄できることを要求。

固定入力例は VGPR に lane index を入れ、EXEC が lane 31 と 32 のみなら ballot が
`{0x80000000,1}`。全 lane 定義済みの cross-lane read 31←32 と 32←31 は同時に
`32,31` を返す。空 EXEC の scalar add は一度実行する。待機 wave が世代 0 と 1 に
割れ、他が完了なら世代 0 の公開を行わない。既存 reference と別の単純な逐次モデルで比較する。

## 命令ごとの追加実装

- **Dynamic SGPR/MOVREL と修飾**。既存 `RelativeMove` と `DppAlu`/`SdwaAlu` の
  validation を使い、opcode ごとに source/destination 範囲、M0 添字または selector、
  signed extend、書き戻し mask を表にする。MOVREL は base＋index を広い整数で検査し、
  register pair 全体を検査してからコピーする。SDWA preserve の書き戻しは
  `(old & ~field_mask) | ((result << shift) & field_mask)`。DPP は論理 source lane を
  求めてから ALU を評価する。未定義、無効 lane、bound-control による zero、
  宛先保持を別経路にする。例として宛先 `0x11223344` の byte1 に `aa` を書く
  preserve は `0x1122aa44`。row/bank mask で対象外なら元の `0x11223344`。
- **64-bit scalar と SAVEEXEC**。2 語を low/high 順で読み、論理演算を source と old EXEC
  に適用してから、戻り SGPR pair、EXEC、SCC を書く。SCC を変更する opcode は新 EXEC
  の二語の OR で判定する。例として AND_SAVEEXEC の old `{0x80000000,1}`、
  source `{0,1}` は同じ old を戻し、新 EXEC は `{0,1}`、SCC は 1。
- **DIV と浮動小数点**。`vector_alu.cpp` の六形式は現状 virtual を試す。
  `Float32Divide`/`Float64Divide` で、SCALE は result と明示 SDST のマスク、FMAS は命令前の
  VCC と三入力、FIXUP は候補値と元の二入力を扱う。FP 判定は raw bit から符号、
  normal/subnormal/zero/inf/qNaN/sNaN を分け、MODE を適用する順は個々の演算の表に置く。
  「normal なら全形を native」の一括許可は不可。FMAS は VCC=0/1 を半波ごとに変え、
  operands を固定した入力でスケールと丸め位置を調べる。FIXUP は `±0/±0`、
  `±1/±0`、`±0/±1`、`∞/∞`、異なる payload の NaN から例外値表を確定する。
  既存 `FPSqrt64` では `4 → 2`、`-0 → -0`、`+∞ → +∞` を比較し、負有限と −∞ の
  NaN payload・丸め境界は guest 資料に合わせる。RCP/RSQ/TRIG_PREOP は既存 virtual の
  対応域を試験に列挙し、PS4 と差がある区間のみ差し替える。
- **Packed byte と FP16**。`V_CVT_PKACCUM_U8_F32` は F32→U8 変換後に選択した byte
  を置き換える。旧宛先は未選択 byte の保持に使う。丸め・飽和・選択ビットと
  修飾の受理は [ISA 照合と固定入力](gpu_guest_semantics_resolution.md#packed-byte)。
  FP16 は未選択 half の保持を必ず比較し、signed zero、境界 subnormal、
  FMA と乗算→加算で異なる入力を加える。FP64/FP16 の SPIR-V 対応能力も別判定。
- **停止、kill、exception**。`S_SENDMSGHALT` はメッセージ結果を一回確定してから halted、
  resume 位置は実行後 PC。再開で emit し直さない。`SETKILL 1 → SETKILL 0 → EXP` と
  `SETKILL 1 → buffer store → END` の二列で export、store、状態読出しを分離して観測。
  効果が異なれば `scalar_flow.cpp` の discard を virtual に切替。
  `CLREXCP` は public Sea Islands ISA の `TRAPSTS.EXCP[8:0]` に限定して wave backing を持つ。
  例外源ごとの記録は未実装なので、FP/メモリ演算後の read は拒否し、clear で既知のゼロへ戻す。
  `TRAPSTS.EXCP_EN[18:12]`、`EXCP_CYCLE` と trap handler は未実装で、対応する register field は受理しない。
  Retail profile の `STATUS.TRAP_EN=0` では `S_TRAP` を NOP にする。trap handler の遷移は依然未対応。
  `MODE.DEBUG=0`、`STATUS.TTRACE_EN=0` も固定し、`S_TTRACEDATA` は無視する。
  `MODE.LOD_CLAMPED` は texture sample の有効 LOD が sampler 範囲または mip 数で丸められた時に立つ sticky wave bit とする。shader の LOD minimum clamp も含め、成功した sample のみ反映する。`IMAGE_GET_LOD` は texel access ではないので更新しない。bit 10 単独の `S_SETREG` は書込み/clear を許し、`S_GETREG` は現在値を返す。
- **残りの宣言**。GCN 台帳の一行ごとに decoder、operands、modes、state、backend、
  verification の六欄を埋める。エンコード別名は同一意味へ対応付け、空欄は受理しない。
  特権/debug/予約は PS4 shader の実行レベルと観測手段を確認できた行だけ再分類。
  既存 IR の型・副作用と一致する命令を先に接続し、意味が異なる場合だけ IR を増やす。

## LDS、GDS、GWS とリソース

**B128 の更新規則。** `StepLdsConditionalExchange128`、`StepGdsAccess` と
`virtual_wave_reference.comp` の wide conditional 分岐は、置換値の bit31 を
dword ごとに検査し、1 なら当該語を置換、0 なら保持する。これは compare-swap の
128-bit 等値比較とは別の命令。

1. DS opcode 253 の実命令を decode し、16 byte、GDS bit、addr VGPR、Data VGPR、
   戻り VGPR、16-bit offset、既存 wide conditional extension を比較する。
2. active 全 lane 分の address、4 語の source、定義済み byte、ownership と
   戻り先の範囲を先に検査する。範囲エラー時の store/return/PC は全て不変。
3. 1 lane 一つの操作として旧 4 語を保持し、`next[k] = src[k].bit31 ? src[k] : old[k]`。
   dst には旧 4 語を書き、GDS の追跡は footprint と離さず更新する。既存 interpreter の
   lane 番号順は参照モードの期待値に使い、競合する strict 実行は順序の証拠が必要。
4. old `{1,2,3,4}`、src `{0x80000008,9,0xffffffff,0}` に対し、戻りは
   `{1,2,3,4}`、メモリは `{0x80000008,2,0xffffffff,4}`。dst と src を重ねても
   同じ結果。lane 31/32 が同じアドレスで異なる値を書く場合は CPU/両 GPU モードの一致と
   PS4 で許される順を別項目として比較。B64 は各命令固有の述語を再利用して同様に試験する。

**一般 atomic と GDS 予約。** `StepLdsWide`/`StepGdsAccess` と `emit_spirv_atomic.cpp`
では、各幅の arithmetic/compare と戻り値を別関数に置き、アクセスの境界検査と公開は
共通化する。各 wave 内で物理範囲が重なる場合、戻り値を使う、非可換、read/write 混在
なら既存の exclusive 判定に従う。戻り値なしで同一フィールドへの modular ADD/SUB のみ
なら、初期値 `0xffffffff` に +2 と −1 をどちらの順で適用しても最終値は 0。
`DS_APPEND/CONSUME` は既存の wave-counter の返却とゲスト順を独立に確認し、GDS に
アクセスした lane の中に helper が含まれる形を既存の拒否条件で維持する。

**DS_ORDERED_COUNT。** virtual 経路は OFFSET0 で選ぶ 32-bit GDS word に対し、選択した
最下位 active/export lane の VGPR 値で add または swap し、old を EXEC の全 lane に返す。
通常 Compute は OFFSET0 の各 aligned U32 word に独立した workgroup wave cursor を持ち、
生成順で進む。複数 workgroup の資源付き dispatch は、再開可能な slice が group を交互に進める
形で ordered GDS の順序が崩れる場合は拒否する。単一 group と、各 group を完了してから次へ進む
acyclic な複数 group は受理する。release だけでは同じ wave を保持し、done で次 wave に進む。終了 wave は
その slot の次回参照時に飛ばす。Graphics は GDS 操作がすべて ordered count の複数 stage を planner 順に実行し、
stage 間で private GDS payload を引き継いで draw 成功後に公開する。offset1 の stage 値は CS=0、PS=1、
VS/LS/HS/TES=2、GS=3 の候補表と照合し、不一致は拒否する。現在の互換モデルは counter ごと
の独立 queue を replay cohort 間では共有しない。通常 GDS との stage 混在、間接 cohort、別 queue の
scheduler 状態共有は未対応で、その形は明示的に拒否する。GWS と GDS は異なる stage 間で private state を
分けて併用できる。通常 GDS は複数 stage で共有でき、同じ
reduction の原子操作は可換性を確認し、それ以外のアクセスは draw-wide の ownership/access plane で
競合を検査する。通常 GDS を使う stage が一つだけなら、その stage 内の GWS と GDS は
`SynchronizedStageContract::gds` と dispatch-local GDS ledger で併用する。ordered と通常 GDS の混在、
GWS と ordered GDS の同一 stage 併用、同一 stage GWS+通常 GDS と別 stage の GDS の併用、間接 cohort、別 queue は拒否する。
LS と HS は順番に実行し、GWS を使わない側へ GWS ledger を import/export しない。stage 間の順序は
候補モデルで、PS4 の wave 発行順との一致は未確認。

| レコード | メモリ上の U32 順 |
| --- | --- |
| request | domain_id, sequence_id, participant_id, guest_pc, counter_index, addend, destination_lane, destination_vgpr, flags, state |
| counter | value_low, value_high, owner_participant, next_sequence, flags |
| completion | participant_id, guest_pc, result_low, result_high, defined_mask, status |

`flags` の内部 bit0 は release、bit1 は done。ゲストの bit 位置とは独立。
`state` は 0 empty、1 queued、2 completed。内部 counter 幅と sequence 供給規則は
実機 profile が与える。未確定なら opcode admission を閉じる。所有者不在は
`UINT32_MAX`。操作 PC で一回 enqueue し、待機中は進めない。scheduler は profile の
所有者・next_sequence 条件を満たす要求を選ぶ。scratch 上で counter を更新、旧値と
解放条件を completion に記録する。再開時に同 participant/PC で一回消費して PC を進める。
domain の再利用は、全要求の消費と lease 完了後。validation/budget failure は公開前に
request と shadow counter を破棄する。分割 release/done が PS4 で観測される場合は
解放と sequence 前進を別イベントにする。

Sea Islands の順序は wavefront 生成順。内部 sequence は命令の到着時刻やホスト
レーン順から生成しない。[エンコードと試験](gpu_guest_semantics_resolution.md#ds_ordered_count)。
実機では同じ値の二つの wave では順を特定できないため、要求 A/B に `1/0x100` の
別加算値と ID を付け、後発 ID を先に到着させた実行を変化させる。release/done の
00/01/10/11 は各々独立 test、offset の各 bit は baseline から一つだけ反転。
VGPR を lane ごとに変え、lane 0 inactive・31/32 active と空 EXEC を別々に測る。
結果からゲスト生成順を表す ID、所有者引継ぎ、未発行 wave の順序枠の解放条件を判別する。
比較対象の GFX11 Mesa 例から PS4 の lane や offset 値を採用しない。

**MUBUF GLC/SLC。** 通常の raw/typed buffer load/store/atomic は、アドレス幅、LDS、
TFE/status ABI と分離したうえで、GLC/SLC を `BufferInstInfo` から native SPIR-V と
virtual ABI の両方へ渡す。native の load/store は `Volatile`、coherent atomic は
Device scope の `AcquireRelease | CrossWorkgroupMemory` とし、virtual Vulkan の
coherent SSBO は操作の前後で `memoryBarrierBuffer()` を発行する。GLC の atomic old-value
返却は既存の IR 戻り値で維持する。これは Vulkan device 内の可視性を実装する限定 profile
であり、CPU/host との system scope を証明するものではない。`addr64`、`lds`、`tfe` と
geometry/off-chip の専用 ring 契約は従来どおり拒否する。

**MIMG GLC。** storage-image の通常 load/store と atomic は、TFE/LWE と SLC を除き、
GLC を `TextureInstInfo` に保持する。native SPIR-V は image atomic の scope/semantics を
Device + AcquireRelease | CrossWorkgroupMemory にし、load/store は前後の device barrier
で先行・後続の image effect を順序付ける。Virtual Wave も storage load/store の GLC bit を
保持し、CPU の同期実行と reference shader の storage-buffer barrier に接続する。SLC の
CPU/system visibility、packed image と status ABI は virtual 経路に残す。sampled image の
GLC、未知の alias、画像形式変換の可視性はこの限定 admission の対象外である。

`S_WAITCNT` は native でも device memory barrier として受理する。native shader は guest の
VM/EXP/LGKM queue depth を保持しないため、0 以外の valid threshold も全 device-memory
effect を待つ保守的な候補にする。virtual executor は各命令を PC 更新前に同期完了する。
PS4 の pre-GFX9 immediate `0x0f7f` は `vmcnt(15) & expcnt(7) & lgkmcnt(15)` で待ちを
発生させないため native/virtual とも no-op 化し、reserved bits は拒否する。全 queue の
drain は guest より強くなり racy access の観測順を変える可能性がある。no-wait 値を GDS
drain の証明には使わず、`lgkmcnt(0)` を含む既存の predecessor 分析を維持する。

**S_SLEEP/S_SETPRIO。** 仮想経路では wave ごとに sleep tick と優先度を保存し、
`S_SLEEP` は `64 * SIMM16[2:0]` の論理 tick、`S_SETPRIO` は `SIMM16[1:0]` の
0--3 優先度として実行する。workgroup scheduler は runnable wave を round-robin で
走査し、優先度が高い wave を選ぶ。同順位は走査順を維持するため、単なるホスト thread
順には依存しない。CPU executor と Vulkan reference shader の ABI は同じ状態・stride を
持つ。native SSA には guest scheduler state がないため native は明示的に virtual へ
fallback する。これは実機の物理 clock やハードウェア優先度を証明するものではなく、
仮想実行で再開可能な論理 scheduler profile である。

**GWS/off-chip LDS と SRT。** 既存 `SynchronizedStageContract` に、guest 側の
参加者が確定する場合のみ GWS partition lease を与える。barrier/fence の世代、
slot、owner を checkpoint ごとに保持する。off-chip は `base + patch_slot * stride +
field_offset` を 64-bit checked 演算し、patch cohort と resource epoch ごとに
定義済み状態を分ける。SRT の参照は `virtual_resource_prologue.h` で事前に候補 descriptor
とアクセス権を集め、実行時は `{sgpr slot, raw descriptor, epoch}` を照合。
動的な GPU 生成 descriptor をこの方式で列挙できなければ拒否する。隣接 view は
subresource index を区別し、部分重複した物理 buffer の write は overlap byte だけ
公開する。例えば [8,12) と [10,14) は [10,12) の衝突、[8,12) と [12,16) は disjoint。
source descriptor を途中で変更できる write alias の場合は capture 毎の順が証明できるまで拒否。

## Texture と storage image の評価順

操作を `decode → validate/view normalize → LOD/footprint → read/decode →
compare/filter/pack → register/trace commit` とする。入力は `virtual_gcn_compiler.h` の
ImageLoad2D family と raw bindings。共通化するのは mip 選択、offset/address/border、
format conversion の個別段階で、gather と通常 sample で結果の組立を共有しない。
cube では face 選択・face 座標への変換後、既存 `virtual_cube_texture.h` の seam 変換を
tap ごとに適用し、物理 face を footprint に記録する。部分 view の mip/layer も
shader の相対座標と snapshot copy の backing 座標を分ける。

- **CD**。現 CPU は active を含む quad が valid 4 lane で、全 gradient と適用する
  clamp が defined かつ全 lane bitwise 同値の場合だけ受理する。まず GLSL と native
  に同一の受理境界を設計する。native に同値証明がなければ virtual へ送る。試験は
  色の異なる mip 0/1/2 を用意し、同じ座標で勾配を全 lane 同値にした場合に D/CD
  が一致、1 lane のみを変更すると現 virtual は PC/宛先を維持して拒否。
  PS4 では各 lane を異なる mip に対応する勾配にし、各 lane の tap を記録する。
  固定 lane、first active、別の集約を区別するため EXEC と helper を変える。
  確定した規則を quad scratch に実装し、選んだ LOD だけを配布する。
- **Gather**。`vector_memory.cpp` から image operands を追って、C/CL/B/LZ/O ごとに
  比較、clamp、bias、level-zero、offset が落ちていないことを確認する。tap 配列は先に
  四座標を組み立て、ゲスト順で read/compare/pack。2×2={10,20,30,40} と
  次 mip={110,120,130,140} で順と mip を独立判定し、比較を境界と同値にして
  strict/non-strict を分離する。SPIR-V の operands が表現できない場合は virtual。
- **Border、integer、cube/volume**。固定/custom/half border を既存 sampler decode に
  加え、足りない format または address mode の組は拒否する。重み付き filter を
  integer の raw 値に無条件に適用しない。point/linear、min/mag 切替、比較の順を
  edge±ε、正負 offset、array 範囲端、cube face 同値方向で確認する。
- **Storage image**。`ImageStore2D`/`ImageAtomic2D` で dmask が選ぶ物理フィールド
  を求めてから、各フィールドの書き込みマスク、format、offset、atomic width を検査。
  read-only view、未測定の packing、snapshot 間で変換が非可逆な writable alias は
  拒否。有効な R32 の atomic ADD で old=7、addend=2 なら return=7、同期後 read=9。
  値の commit 前に alias trace を preflight して、footprint overflow で既存 byte と
  レジスタが変化しないことを確認する。
