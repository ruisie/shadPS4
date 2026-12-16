# 通常ゲーム経路の代替処理と入力境界

基準は `9ee6d1f7`。本書の決定を [draw 間 GWS・CMASK・追加エンコード設計](gpu_cross_draw_gws_fmask_encoding_design.md) の通常経路に適用する。

## 1. 圧縮 attachment を読む必要のない描画を通す

`Rasterizer` の writeback plan を block 単位に分ける。各 block の入力状態は `RawReadable`（既知の展開済みデータ）、`KnownClear`、`Canonical`（TextureCache が所有する展開済み色と map）、`Opaque`（未復号圧縮データ）のいずれか。gen/tiling/format が異なる同一範囲は alias として照合する。`InvalidateFmaskBytes` の raw prefix は有効な byte 範囲の根拠にのみ使い、prefix がゼロであることから clear 色や圧縮 mode を決定しない。

| 処理 | 旧内容の必要範囲 | Opaque を含むときの通常経路 |
| --- | --- | --- |
| full clear | clear が覆う全 component/sample が置換される block は旧色と map の読み取り不要 | 置換 block のみ展開済み色＋既知の metadata に再生成。隣接する untouched block は raw のまま維持。 |
| draw の full overwrite | 同一 block 内で全 pixel/sample/component が条件なしに更新される場合だけ旧内容不要 | 書き込みを scratch に集め、全 coverage を確認してから commit。1 bit でも不足なら旧内容が必要な分岐へ。 |
| 部分上書き、blend、logic、resolve、sampled read | 保存する component/sample、blend/logic の destination、resolve の元 map | `KnownClear`/`Canonical`/可逆な raw decoder の順で入力を確保。`Opaque` しかなければ対応する旧内容を得られない draw を公開前に失敗。 |
| raw DMA/CPU read、unmap | 要求された生 byte と、その版の metadata | untouched block は元の raw を返す。canonical に置換した範囲は profile に従い materialize。raw を出せない中間表現を正常完了扱いにしない。 |

full overwrite の判定は destination 読み出し不要の blend/logic、全 component write mask、discard/alpha-to-coverage 無し、全 coverage sample の通過を要求する。depth/stencil、predication、shader sample-mask、scissor 等があれば確定した pass 結果を coverage に含める。shader が旧 attachment を read/atomic する場合は read-set として扱う。未復号として保持できるのは old read と全体書き戻しの対象外の block。同一 byte の別 nibble には read-modify-write を行い、同じ metadata address に対応する全 pixel を置換または復元できるときだけその nibble を更新する。

### レガシー CMASK のアドレス計算

同梱 Mesa の AddrLib v1 `AddrComputeCmaskAddrFromCoord` を CPU オラクルとする。`addrlib1.cpp::ComputeCmaskAddrFromCoord` は TC-compatible と非 TC を分岐する。TC-compatible は `r800/ciaddrlib.cpp::HwlComputeCmaskAddrFromCoord` が FMASK の tile 内物理アドレスから CMASK の byte と nibble を求める。非 TC は同じ API で `HwlComputeXmaskAddrFromCoord` を使う。アドレスが求められることから、圧縮 block の内容が復号できるとは判定しない。

1. `regs_color.h` の `cmask_base_address`、`cmask_slice`、`cmask_is_linear`、`cmask_addr_type`、`fmask_compress_1frag_only`、FMASK tile mode と slice 範囲を `Rasterizer` で固定する。`CmaskAddress()` / `FmaskAddress()` の address と tile-swizzle が重なる profile では、先に profile の swizzle mask で分離する。mask が確定していない profile の生アドレスは受理しない。`cmask_addr_type` だけで TC-compatible を選ばず、圧縮 bit と対象世代も照合する。
2. `TextureCache` の画像 pitch・height と `AmdGpu` の tile mode、pipe count、bank count、256-byte interleave から、FMASK の address-in-allocation を既存 tiling と同じ計算で得る。TC-compatible の入力は `{fmaskAddr, bpp, tileInfo, tcCompatible}`。非 TC は `{pitch,height,x,y,slice,numSlices,isLinear,tileInfo}`。AddrLib から得た相対 byte offset に CMASK allocation base を一度だけ加え、bitPosition が 0/4 のいずれかであることを検査する。byte offset と実 allocation の範囲を照合する。
3. 同じ `{layout,extent,slice range}` の byte/bit 対応は cache できる。最初の実装は CPU が対象座標から対応表を生成し、FMASK writeback へ渡す。Vulkan はその表を使い、ホスト GPU の pipe 数で再計算しない。レイアウト変更で表を失効。slice 同士の interleave がある場合は物理 byte の集合で publish 範囲を列挙し、`slice*stride` に置き換えない。
4. 単一 slice、array slice、pipe/bank 境界、address swizzle 変更、同じ byte の異なる nibble を AddrLib と比較する。値の fixture は、4:2 の `0x14` が `{0,1,1,0}`、8:4 の `0x44443210` が `{0,1,2,3,4,4,4,4}`。TC-compatible の zero map を見た場合は raw poison を読まないことを確認する。位置が既知で decode 不可の block も、full clear でその block 全体を置換できれば通す。

TC-compatible で renderer 側に移植する式は、`B=64*bpp/8`、`I=log2(pipe_interleave_bytes)`、`P=log2(pipes)`、`K=log2(banks)` とする。FMASK の相対 byte address `a` の bit `I..I+P-1` が pipe、その次の K bit が bank。pipe/bank bits を抜いて詰めた整数を `B` で割り、商の下に bank bits を挿入する。そこへ低位から `I+1` の位置に pipe bits を挿入すると nibble address `n`。出力は byte `n>>1` と bit `4*(n&1)`。前提は AddrLib の CMASK 分岐と同じ metadata 4-bit、tile split 内 sample 数1、相対 base。`SupportDccAndTcCompatibility()` が Volcanic Islands または force 設定でのみ通る点を profile 選択に反映する。GFX7 相当の識別子だけで force を有効にせず、PS4 の register profile と address fixture が揃う場合に当該経路を採用する。

残る実データ上の境界は、初回参照が旧内容必須で、cache に canonical 値がなく、圧縮 block の復号器もない場合。必要な資料は profile の特定に使える CB regs と、圧縮 block、CMASK、参照される FMASK、展開後の色を同じ座標で揃えたデータ。CPU/Vulkan の同じ出力だけでは、この block の復号規則を確定しない。

## 2. draw・dispatch 間の仮想 GWS と物理 state の入力

既存設計の queue-local ledger を通常起動で選択する。graphics queue 内から発行する Compute dispatch も、同じ GDS/GWS context と同じ scope に属する場合は `GfxQueueId` の ledger を使用する。独立 ASC は `SubmitAsc` が指定する virtual queue と map 世代で区別する。queue の番号再利用だけで過去の semaphore を継承しない。

- 同一 queue の graphics→Compute→graphics は `{context_epoch,queue,id}` を共通にし、producer 完了後の ledger を取り込む。同じ sequence の checkpoint 再開は version を再発行しない。ASC 間の GWS 共有は物理 allocation の証拠がない通常モデルでは行わない。guest VMEM/GDS の既存 queue fence があっても、GWS の allocation identity の代用にはしない。
- 物理プロファイル用の入口を `GwsAllocationSnapshot` とし、`{gpu context, allocation generation, resource base/count, effective queue sequence, entries}` を受け取る。state を読める backend が追加された場合、entries は初期化済みと判定できる slot の mode/counter を取り込む。待機者ありの物理 snapshot は import 対象外として開始順を明示する。allocate/free/reset と index 再利用で世代を進める。通常ゲーム経路では snapshot が無いとき queue-local ledger で動く。
- ケース判定は、同一 gfx queue の draw が `INIT 1`、同じ queue の dispatch が `ACQUIRE`、次 draw が `SIGNAL`、同じ slot の ASC dispatch は未初期化。GDS/VMEM 連携は既存同期点でのみ観測する。前半失敗では token とメモリ双方が旧状態。物理 profile を比較するケースは、同じ resource ID を使う二つの VMID の割当範囲または enqueue 時の allocation 記録が必要。

## 3. 未分類エンコードで実行経路が止まる条件

`GcnDecodeContext` に bounded な decode を置き、`recompiler.cpp`、fetch shader、copy shader、virtual compiler の入力を揃える。現行の `updateInstructionMeta()` は `InstructionFormat(encoding,encodingOp)` を直接引き、未定義の型で assert する。新しい経路では symbol/台帳の case 数ではなく次の順で実命令を判定する。

1. token から encoding と基本長を判定し、入力 dword 数を確認。raw opcode を表の範囲内で調べ、その encoding に適用する extension grammar（literal、SDWA、DPP、VOP3P の second word）を確定する。文法が確定しない token は長さを推定して次に進めない。仮 decode が失敗しても `GcnCodeSlice` の外部 cursor を進めない。診断は `Truncated`, `ReservedEncoding`, `UnknownEncoding`, `UnsupportedOperand` を区別する。
2. alias の共有は `opcode/arity/operand layout/field updates/length` がすべて等しい場合に限る。既知の opcode と modifier では、SDWA/DPP と packed の既存設計を使う。native が modifier を表せない場合は同じ decoded semantics を virtual evaluator に渡す。既知の VOP3P で opcode だけ alias して modifier を落とす経路を用意しない。
3. opcode が既知、raw length も既知で実装できない modifier の場合、専用の `UnsupportedOperand` を PC に結び付ける。確定 CFG でその PC へ到達不能と証明した場合だけ、それ以外の実行を許可する。間接 branch が到達先を確定できない場合はこの回避を行わない。未知 length の区間を跨ぐ reachable decode は拒否し、既知の直分岐がその区間を越えて既知境界へ飛ぶ場合だけ別 block として decode できる。
4. raw fixture は `pc,raw words,guest variant,stage,expected length/status,route,observable effects` で保存。legal plain→同 opcode の raw modifier→truncate→予約値→到達不能→間接 branch の順で比較する。ベンチや game ログでは、遭遇した未分類 variant を stage/PC/raw words で重複排除して記録する。未知 opcode の演算を追加する根拠は、対象世代での opcode/operand/length の資料と、必要な副作用を切り分けた期待値。
