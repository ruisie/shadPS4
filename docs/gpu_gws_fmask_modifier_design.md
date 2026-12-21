# GWS・FMASK・命令修飾子の実装仕様

基準 `01d0a2ed`。本書は [Graphics の決定事項](gpu_remaining_graphics_decisions.md) §2/4 と [命令の決定事項](gpu_remaining_execution_decisions.md) §1/2 の残りを具体化する。推定した通常モデルは PS4 の測定値と分けて記録する。
draw を越える仮想 semaphore、legacy CMASK の raw code、VOP3/VOP3P は
[追加実装仕様](gpu_cross_draw_gws_fmask_encoding_design.md) が本書の初期範囲を拡張する。

## 1. Graphics GWS の割当元

現行の Liverpool は `ProcessGraphics` の PM4 を `Rasterizer` へ渡すが、Graphics GWS の物理 partition を渡す引数がない。Compute には明示の実験用 partition があり、グラフィックスで使える特権割当の根拠にはならない。通常 draw ではまず **shader の初期化で閉じる仮想 partition** を構成する。物理割当を要求する場合の入力は別に保つ。

### draw 内共有 partition

1. `ProcessGraphics` の直接・間接 draw record が final register snapshot を確定した時点で `{graphics_queue, context_epoch, draw_record_id}` を発行する。IB 内の draw も同じ queue を使い、draw record ID は再利用しない。中断と checkpoint は同じ ID を保持する。これを `GwsPlan` の所有キーとする。
2. Virtual compiler は `Op::Gws` ごとに `{stage,pc,function,offset0,possible_m0_ids}` と制御フローの predecessor を host planner に渡す。ID は `((M0 >> 16)+offset0)&63`。既存アドレス解析で単一値を示せる相対 ID を最初の対象とする。物理 base の代用に M0 全体、SGPR の一部、同じ shader hash、host subgroup 番号を使わない。
3. semaphore の ID ごとに一つの初期化 wave と `INIT`→使用側の実行順があることを確認する。最初の段の既存スケジューリング順で INIT 完了が確定してから次段を開始する形を許可する。同一 stage 内は [既存 GWS 設計](gpu_normal_execution_design.md#gws-を使う-graphics)の条件を使う。後段の signal を待つ前段を実行すると、その後段の参加者が前段の export を待つ形は循環なので事前に拒否。branch/loop により INIT を通らない、resource が途中で再初期化される、終了済み producer にしか release できない場合も拒否する。
4. 条件を満たす draw は base 0/count 64 の私有 partition と stage 間で共通の semaphore ledger を作る。stage ごとの `GwsSnapshot` の membership・wait records は分ける。`GwsQuiescent` を確認してから、semaphore resource record から `[mode,counter]` だけ渡す。次段の record は `[mode,counter,0,0,0,0]`。旧 stage ローカルの producer group ID、ticket、head/tail は持ち越さない。barrier の membership と世代は stage ローカルとし、他 stage の参加者を同じ barrier に登録しない。lease は draw の commit または rollback まで保持する。
5. stage 初期化前の GDS/VMEM 書き込みは既存 journal に保持し、consumer と共有する場合は byte/subresource range に明示 fence を作る。semaphore 値と checkpoint は draw-private で、失敗時に GDS/VMEM/色を公開しない。別 draw/dispatch の sema を初期値とする処理は、この推定モデルの範囲外。

受け入れ例は GS の `INIT 1`→FS の `ACQUIRE` で 1 token を消費、同じ ID の別 draw では初期化なし acquire を拒否、前段待ち→後段 signal→前段結果待ちの循環を拒否。異なる VM context で同じ ID を使っても ledger は共有しない。明示 PM4/queue 割当を後から実装する場合は `{context_epoch,allocation_id,base,count,begin,end,initial_state}` の供給元と失効イベントを特定し、同じ `GwsPlan` へ入力する。現行入力から復元できない物理 partition、draw 間の永続性と stage 横断 barrier は未確定。

## 2. FMASK・CMASK・色の所有と圧縮処理

`Rasterizer::FilterDraw` の `FmaskDecompress` は、coverage 数と fragment 数が同じ bijective map で、source/destination の color memory が重ならず、FMASK が source/destination の color memory と重ならず、source/destination に CMASK、DCC、fast-clear、compression state がなく、destination に FMASK がない場合だけ `Resolve()` に転用する。異なる EQAA 数では sample weighting を維持できず、重複範囲では読み書き順を保てず、圧縮 metadata がある場合も state を保存できないため通常 resolve に流さず拒否する。これは依然として FMASK を復号して書き戻す処理ではない。`EliminateFastClear` は既知の clear 値を色に materialize する手がかりになるが、通常 virtual draw の事前処理に直接呼ぶと transaction の外で cache と色を変える。以下の規則を共通入口にする。

| 入力時に権威がある状態 | import | commit と後続 read |
| --- | --- | --- |
| raw FMASK 全範囲が有効、既知 tile/entry | `VirtualFmaskImage::Describe` と `FmaskSizeBytes` を照合し detile。`DecodeEqaaMap` で物理 slot を得る | 可逆 encode を通じて色と FMASK を一括公開。範囲と epoch を `TextureCache` に登録。 |
| cache が該当 slice 全体の clear 値を保持 | `ColorBufferClearValue` を同じ format の全 logical sample に展開。有効な map があれば保持。map を無効化する新規 clear では、推定した map を shader が読み出せるよう内部初期値を全 0 とする | map の guest 表現が既知のときだけ raw FMASK を materialize。未知なら内部に保持し、raw byte が必要な経路を公開前に判定。 |
| 既存 virtual draw の logical state が最新 | subresource key と世代を照合し、color slots・map・depth anchors を継承 | FMASK shader read は logical map を low/high nibble に pack。resolve は同じ map。raw read が発生した場合は可逆 encode、できなければ未対応を返す。 |
| raw compression/metadata が唯一の入力で復号器なし | import 不可 | 既存 special path が同じ可視結果を保証できる形だけ再選択。生バイト、内部状態とも変更しない。 |

- logical state のキーは `{color_addr,fmask_addr,cb_slice,format,coverage,slots,depth_attachment_key}` と cache 世代。アドレスが同じでも新しい CPU/GPU writer が重なる範囲は旧 state を捨てる。`RegisterMeta()` の owner/type/sample-count 変更でも旧 raw-byte prefix を破棄し、別 resource の同一アドレス再利用を引き継がない。FMASK range end は飽和計算し、overflow する fill は記録しない。`InvalidateFmaskBytes()` は prefix をゼロにするだけなので、権威の切替えは既存 invalidation から上記キーへの通知を追加して処理する。`RecordFmaskFill()` は有効 prefix の更新に使用し、全対象 slice の raw bytes が必要な import は区間全体を確認する。
- clear から始めた logical state は renderer に同一資源の後続 consumer を virtual に固定する依存を持たせる。未知 encode のまま CPU readback/unmap、raw byte copy、既存 native attachment へ渡る可能性を動的に排除できない場合は、その初回 draw を受理しない。仮想 map を使うモデルの受理範囲は、cache が所有する資源と、全 consumer が管理できる範囲に限定する。
- 可逆 FMASK encode は `EncodeEqaaMap` から entry の使用 bit だけを取得し、元の detiled texel の padding と未変更 pixel を保存する。`TileManager` の同じ tile profile を writeback に利用する。raw import→export で変更なしの roundtrip を byte 比較し、色、map、CMASK/fast-clear の更新、cache invalidation を一つの publish にする。部分 slice の clear を全体 clear とみなさない。DCC/CMASK/HTILE の未知圧縮から raw pixels を合成しない。
- `FmaskDecompress` と `Resolve` は区別する。decompress は logical sample 内容を保存し、shader read で同じ mapping が観測できる形の materialize。同一 format の resolve は選んだ logical samples を平均し single-sample へ書く。両者を同じ分岐に送れるのは、命令の observable destination と source metadata の保持が判定できる既存条件の範囲。論理 map がある不等 EQAA は native attachment の平均へそのまま渡さない。
- 固定試験は 4:2 map `[0,1,1,0]` の shader nibble `0x0110`、clear 値 `7` の全 sample を `7`、別 slice の padding と map を維持、DCC の未読形式で公開なし、CPU 書込みで旧 logical map を失効、resolve と FMASK read の両方から同じ epoch を観測。raw 圧縮形式の追加に必要なのは format/tiling ごとの decode と逆変換、および metadata の出力 code。そこは現行ソースから取得できていない。

## 3. SDWA/DPP の命令別実装表

`instruction.h` の selector と `decode.cpp` の raw flag を入口とし、`virtual_gcn_compiler.h` の `DecodeModifierFunction` / `Decode*Compare` の family によって選択する。plain opcode が動くことだけで modifier を許可しない。同一命令で DPP と SDWA を重ねる形式、別命令世代の予約 bit、source extension の追加 word が不足する形式は decode failure。

| opcode family | SDWA | DPP |
| --- | --- | --- |
| Move/Not/ReverseBits/FindBit | byte/word/dword→論理演算→dest merge | SRC0 に permutation、旧宛先と source を snapshot。 |
| Add/Sub/SubRev/And/Or/Xor/Shift/Min/Max | unsigned 又は指定 signed の source extraction。shift count は plain 演算と同じ mask | SRC0 のみ permutation、SRC1 は実行 lane。行・bank mask 外は保持。 |
| Carry または borrow を持つ ALU | 抽出後に旧 carry を取り込み算術、dest merge と carry mask は独立に commit | SRC0 だけを permute、carry-in は実行 lane を読む。skip lane は旧 carry 保存。 |
| FP32 add/sub/mul/MAC | dword のみ、sign modifier→MODE→算術/旧 dst→許可 omod/clamp。既存 dest selector 制約を維持 | plain float と同じ MODE、ABS の後 NEG。MAC の旧 dst は実行 lane。 |
| I32/U32→F32、F16↔F32 | 整数の既存 subword 範囲を拡張。half source/dest は word0/word1、F32 側 dword。unsigned source の SEXT は禁止 | opcode が DPP を許すことを raw format が示す場合のみ、SRC0 に permutation して同じ変換。 |
| VOPC/CMPX | F16 は word、F32 は dword、I/U16 は word、I/U32 は selector に従う。FP64 ペアは subword modifier を使用しない。 | F32/I/U32 は raw `ValidDppCompareOperands` の制約を維持した上で FI 対応。ワイドペアの DPP は受理しない。 |
| Lane read/write・memory・control・未分類 | raw ISA が別エンコードを規定する場合に個別追加。共通 decoder で対象にしない | 同左。 |

### ランタイムのフィールドと判定

- SDWA selector `0..3` は `shift=8*selector,width=8`、`4..5` は `shift=16*(selector-4),width=16`、`6` は dword、`7` は予約。SEXT は抽出 field から。dest PAD は field 外 0、SEXT は抽出後の sign を field より上へ、PRESERVE は field 外を旧 dst からコピー。上位配置の SEXT では field より下を 0 とする。PRESERVE で必要な旧 dst が未定義なら命令全体を失敗させる。VOPC は data dest merge なし。VCC/明示 SGPR pair を既存 encoding から検査する。
- DPP の source selector は `DppSource` を CPU と GLSL で互換に保つ。`0x000–0x0ff` は quad、`0x101–0x10f` は row 右側の source、`0x111–0x11f` は左側、`0x121–0x12f` は row 内巡回。`0x130/134/138/13c` は Wave64 shift/rotate、`0x140/141` は mirror、`0x142/143` は前 row または lane31 の broadcast。他は予約。row mask は `lane/16`、bank mask は `(lane%16)/4`。source が valid かつ FI=1 又は EXEC=1 なら読む。範囲外または FI=0 の非実行 source は BC=1 で zero、BC=0 で宛先保持。source が選択され definedness が欠ける場合は失敗。
- ABI は既存の DPP ALU で拒否している上位 bit31 を新 version の FI に割り当てる。比較は `DppCompareFlag` の selector word の bit14 を FI、bits10..13 を従来どおり sign modifiers とする。非 DPP 比較では FI bit の扱いを広げない。CPU/通常 GLSL/協調 GLSL は同じマスクと source 判定を使う。mask 更新は全 lane の operand 検査後、guest EXEC/VCC と宛先を一度だけ更新し PC を進める。
- 固定試験は quad 自己 alias、`0x130` の lane31→32、lane63 で BC 0/1、FI 1 の valid inactive source と invalid source、row/bank mask 外、`0x80` の signed byte、VDST `0x11223344` byte1 PRESERVE、carry と CMPX の VCC alias、half1 変換。結果・definedness・PC を CPU/両 Vulkan で比較する。

この表の適用外にある全 raw encoding の有効性を分類し終えたとは扱わない。特に世代固有の VOP3 拡張と、現行 decode 表にない組合せは、実命令語が得られた行から有効な source/dest の組を埋める。開始点の一覧は [GCN 命令台帳](gpu_gcn_opcode_audit.csv) を使う。
