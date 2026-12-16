# draw 間 GWS・CMASK の展開・追加エンコード設計

基準 `ac62e080`。通常経路の仮想 GWS は §1、FMASK の物理形式と処理の選択は §2、命令と修飾子の組は §3 を使う。旧 [GWS・FMASK・修飾子設計](gpu_gws_fmask_modifier_design.md)の draw 内モデルを拡張する。Mesa の Sea Islands/GFX7 記述は採用モデルの根拠として使い、PS4 dumps での確認とは区別する。

[通常ゲーム経路の代替処理](gpu_fallback_input_design.md) で、旧圧縮値を読まずに通す描画、CMASK アドレス計算、Graphics queue 上の Compute、未分類エンコードでの bounded decode を定める。

## 1. Graphics queue の GWS 永続化

通常の `Liverpool::SubmitGfx` は `mapped_queues[GfxQueueId]` に積む。親 draw と間接 buffer の `ProcessGraphics` は同じ queue 文脈を渡す。`SubmitDone()` は command-buffer の書き込み位置をリセットするので、これを GWS リセットの根拠にしない。`ClearState` も shader/context regs の初期化として扱う。GWS 内部 state は Liverpool の title GPU context 作成・破棄、またはエミュレータの明示 GPU reset で失効させる。

- 通常の代替割当は `{Liverpool instance, graphics context epoch, GfxQueueId}` ごとの base 0/count 64。ASC queue や別タイトルと共有しない。相対 ID は既存 `GwsRelativeResource`。キーに shader hash や draw ID を含めず、異なる shader が同じ相対 ID を使う場合も先行 draw が明示 `INIT` した semaphore を読める。最初は全 ID が未初期化。
- queue ledger の各 semaphore は `{initialized, counter, version}`。`INIT` は従来の counter 範囲で値を書き、再初期化は待機者のいない開始点でだけ許す。draw の前に参照し得る ID を既存 `GwsPlan` で列挙し、ledger の値と version を `GwsSnapshot` の `[mode,counter,0,0,0,0]` に取り込む。その draw の `INIT` より前に参照し得る ID が未初期化なら失敗。複数候補 ID でも候補集合を静的に列挙でき、その全てに同じ事前条件が成立するなら許可する。実行時の ID はその集合で検査する。
- 同じ queue の同一 ID を触る draw は前の ledger publish を待つ。lease は当該 draw の実行期間だけ。draw 完了時に `GwsQuiescent` を検査し、barrier や pending/waiter のない semaphore の state だけを version 照合後に公開する。公開は Renderer の GDS・VMEM・attachment と同じ論理 commit。失敗した draw は旧 ledger を維持する。次の draw で初めて発行される信号を現在の draw が待ち続ける場合は進行不能。cross-draw barrier は許可しない。VMEM/GDS の可視性は既存 queue 同期と range fence を使い、counter だけで可視になると仮定しない。
- 既存 native が同じ key の semaphore を更新しても ledger に反映できないので、通常 Graphics で GWS を含む draw はこの virtual 経路に統一する。試験は draw A が INIT 1、B が ACQUIRE、C の ACQUIRE が停止。A と B の間に IB 境界、`SubmitDone()`、別 queue の同一 ID を挟む。B の publish 前に実行失敗を入れると A の counter=1 を維持し、title GPU context をリセットすると初期化前に戻る。

物理割当について、同梱 Mesa `src/amd/registers/gfx7.json` の `GDS_GWS_RESOURCE_CNTL.INDEX[5:0]` はリソース選択、`GDS_GWS_RESOURCE.COUNTER[12:1]` と `HEAD_VALID[27]` は選択済みリソースの状態。これらのフィールド自体は VMID の所有範囲を示さない。現行 `ProcessGraphics`/`SubmitGfx` の入力に物理割当の所有者・base・count は見つからなかった。物理割当を再現する backend は、割当・解放の実イベントまたは capture を `{context, base, count, epoch, effective PM4 sequence}` に正規化してから利用する。物理割当の忠実な再現、graphics/ASC 間共有はこの通常モデルの範囲に入らない。

## 2. CMASK と FMASK の raw 入出力

同梱 Mesa `src/amd/common/ac_descriptors.h` の `CMASK_MSAA_CODE(fmask,color)` は nibble の低2 bit が FMASK、上2 bit が色。`src/gallium/drivers/radeonsi/gfx/si_compute_blit.c` は FMASK expand を独立した処理として実装し、`src/amd/vulkan/meta/radv_meta_fast_clear.c` は CB の FMASK decompress を実行する。次の表は legacy TC-compatible CMASK を最初の通常入力とする。非互換の実圧縮 block には同じ表を当てない。

| nibble または raw FMASK | 通常経路の読み方 | 書き戻し |
| --- | --- | --- |
| CMASK `0x0` | register の clear 色。論理→物理 slot は全 0。古い色/FMASK byte は読まない | materialize 時に block 全部の必要な色と map を作ってから metadata を更新。 |
| CMASK `0xc` | 色は backing、FMASK は全 0。raw FMASK は参照しない | 全0のままなら code を維持。map が変わるときは未更新 pixel も 0 を materialize。 |
| CMASK `0xd/0xe/0xf` | 2/4/8 coverage で対応する uncompressed code のときだけ raw FMASK を読む | map と色の書き込み計画の成功後に対応 code を一括公開。 |
| その他の nibble、または非互換 CMASK で圧縮状態 | `NeedsColorMetadataDecode`。旧 byte を snapshot に保つ | 同一結果を提供できる backend がある場合だけそちらへ移す。 |

1. profile は `{chip layout,cmask mode,coverage,fragments,color format,tile mode,slice stride}`。まず register と現行 cache が同じ profile を示すことを確認する。CMASK nibble の位置は現行 tiling から範囲を一意に求められる場合に限る。論理 tile 座標の一次元化を物理アドレスとみなさない。DCC が有効な場合、同じ profile で raw 色が展開済みと確認できる block のみ対象。DCC `0xff` は Mesa で uncompressed だが、単独の byte を見て画像全体を解放しない。
2. `CB_FMASK_DECOMPRESS` は CMASK のゼロ map/fast-clear を materialize し、元の sample 対応と色を維持する。`Resolve` はその map と logical sample から単一 sample の色を計算し、別資源へ書く。FMASK expand はさらに physical sample を置き直して identity を作る別操作。既存 `FilterDraw` の互換 MRT1 への処理は、この設計の in-place decompress と同一の実行結果としては扱わない。
3. raw FMASK の 4:2 は 2 bit/entry、8:4 は 4 bit/entry。Mesa の expanded 値 `0xa4` と `0x44443210` はそれぞれ `{0,1,2,2}`、`{0,1,2,3,4,4,4,4}`。`slot==fragments` を expanded raw で扱う場合は sentinel として保持し、物理色の配列に添字として渡さない。shader の raw FMASK load は entry code を nibble で返す分岐を使う。sentinel の色が resolve に必要なときは、coverage と既存 map で参照不要と確定する場合だけ除外し、残りは明示失敗。slot 数を越える値に対して mod や 0 置換を行わない。16 coverage の CMASK code を 8 coverage から外挿しない。
4. 部分更新は raw metadata の対象 block 全体を shadow に取り込み、未更新の色、FMASK、metadata bits を保つ。import→roundtrip→差分生成→逆 tile→`Rasterizer` の writeback preflight→publish の順。CPU copy/unmap と shader raw read は同じ epoch の範囲を読む。例は `0xc`/raw poison に対して shader が map 0 を読む、4:2 raw `0xa4` が byte roundtrip する、raw `0x14` が `[0,1,1,0]` を作る、ブロック末尾で失敗して color/CMASK/FMASK のどれも更新されないこと。

任意の非 TC-compatible 圧縮や未知 CMASK tiling の既存生データを復号するには、その profile の block-address 写像と圧縮 block の復号器が要る。参照した公開 Mesa の処理は CB/DB ハードウェアへの依頼で、ソフトウェア復号器を提供しない。通常描画が最初の writer で cache が色と map を所有できる場合は、既存 logical state と可逆な materialize を使ってこの圧縮への依存を避ける。

## 3. VOP3/VOP3P とデコーダの具体的な追加範囲

`GcnDecodeContext` は raw encoding、opcode、modifier bits、消費した dword 数を保持する。命令表の長さを検査してから format を引く。既存の virtual 明示 case がある形式も、raw 検証に合格してから compiler に渡す。出力は per-lane staging を CPU/GLSL で共有する。

| raw 入力 | decoder と virtual の処理 |
| --- | --- |
| VOP3P op 0..13 `V_PK_*I16/U16/B16` | `decodeInstructionVOP3P` の 7-bit op と 9-bit source fields。各出力 half の `op_sel`/`op_sel_hi` で各 source の half を取る。`PackedInteger16Alu` の signed/unsigned を使い、整数 `NEG/NEG_HI` は拒否。非 clamp は low16 wrap。clamp は演算後に既存 typed saturation を適用する。clamp 付き shift と unsigned SUB の underflow は現行どおり受理しない。shift count は `src0 & 15`、値は src1。二つの half をまとめて書く。 |
| VOP3P op 14..18 `V_PK_*F16` | 各出力 half の `op_sel`/`op_sel_hi`、`neg`/`neg_hi` を別に適用。既存 half MODE の input flush、FMA 一回丸め、output flush と clamp。旧 dest を読む命令では先に保存する。 |
| VOP3P op 32..34 `V_MAD_MIX*` | `op_sel_hi` が half 使用、`op_sel` が half の上下、`neg_hi` が ABS、`neg` が NEG。既存 `MixedFloatAlu` の MODE と結果幅を保持。half 出力は未書込み half を保持。一律に packed 命令の NEG 規則を流用しない。half を選ぶ inline immediate は selector で読む raw half が ISA/format で定義された素材のみ許可し、その他は `UnsupportedOperand`。 |
| VOP3P op 19..31 および現行表の外 | 現行 Liverpool 用テーブルに定義なし。decode の bounds check で止め、別世代の op を alias しない。正式に有効と確認できた encoding は raw fixture と同時に表へ追加する。 |
| VOP3 の 16-bit `op_sel`／VOP3b | 16-bit source は既存 half selection、16-bit dest は旧値マージ。VOP3b で compare/carry/DIV の副宛先は decoder が確定した SGPR pair。VOP3a の ABS/OP_SEL と解釈を混ぜない。F32/F64 の不要な OP_SEL、未登録の OMOD、未定義の第三 source は raw stage で拒否。 |

出荷判定は packed opcode ごとに plain、low/high 対称と非対称、src/dst alias、sparse EXEC、NaN/denorm、合法 clamp、予約 bit、truncated second word の fixtures。公称 GCN 929 行から実装率を推定せず、accepted raw variant に fixture ID と route を紐付ける。異なる ISA 世代にしか情報がない未知の opcode/modifier の全組は、対象 PS4 の入力が得られるまで所定の `UnsupportedOperand` を返す。
