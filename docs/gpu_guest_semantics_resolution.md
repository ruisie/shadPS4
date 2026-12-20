# ゲスト意味論の確定と残る実機入力

対象は `7be3e9f1` の実装詳細。ここに示す raw 入力は資料または現在の実装と照合済み。
PS4 の観測値には未取得と明示する。ゲストの動作を資料に反して推測して選択しない。

一次資料は [AMD Sea Islands ISA Rev.1.3](https://docs.amd.com/api/khub/documents/YO8RUh~LIQ5Cx3M_Kq9qkg/content)。
LLVM の旧世代向けエンコードは
[`SIISelLowering.cpp` の ordered add/swap](https://github.com/llvm/llvm-project/blob/fb6b6295e2eb7d3cfcbcff2e6394db4330c50bf8/llvm/lib/Target/AMDGPU/SIISelLowering.cpp#L12094)
と [stage 値の割り当て](https://github.com/llvm/llvm-project/blob/fb6b6295e2eb7d3cfcbcff2e6394db4330c50bf8/llvm/lib/Target/AMDGPU/SIInstrInfo.cpp#L12040)。
LLVM の生成値は PS4 の silicon trace と区別する。

## DS_ORDERED_COUNT

ISA の 2.3.2、12-146、13-37 は、GDS に ordered append/consume 回路があり、
DS opcode 63 (0x3f) が append counter を **wavefront 生成順**に更新すると規定する。
命令到着順は採用しない。LLVM の GFX10 未満のエンコードは次で再現できる。

```text
offset0 = index << 2                  // index は 0..63
offset1 = release | (done << 1) | (shader_type << 2) | (swap << 4)
shader_type = CS:0, PS:1, VS:2, GS:3
done && !release は LLVM が診断
例: CS, index 5, add, release+done → offsets 0x0314
例: GS, index 5, swap, release+done → offsets 0x1f14
```

これは LLVM が旧世代で生成するビット配置の範囲。GFX10 以降の dword count bits は
旧世代の canonical decode に含めない。index のアドレス空間、counter の初期化、
実行可能な stage、M0 の PS4 固有の値、各 lane の入力と writeback、swap、wrap、
release/done が及ぼす範囲はハードウェア確認が必要。
現在の virtual 経路はこの不確定部分を勝手に埋めず、GDS・単一 logical wave・
有効な 32-bit counter・旧世代の offset/control だけを受理する。複数 wave、複数
workgroup、未確認の stage/slot 引き継ぎは引き続き拒否する。

- **デコーダ**。raw offsets/M0/Value VGPR/VDST/exec/guest PC を失わずに保存する。
  旧世代 LLVM の形は候補 decoder で分離する。予約ビットや shader_type の違いは診断。
  pre-GFX10 の lowering は値を VGPR operand、ポインタ operand を M0 に渡す。
  汎用 DS の ADDR＋offset として実行しない。
- **Scheduler**。creation sequence を持つ domain の wave 生成時点で順序枠を登録。
  domain ごとに `next` を持ち、後続 wave が先に命令を要求しても待機。
  先行 wave の完了/skip が観測から正当化される場合だけ空の slot を進める。
  release と done を一つに畳まず、同一 wave が続けて要求する場合を trace に残す。
  pending と completed は PC/sequence で対応させ、再開時の二重更新を防ぐ。
- **実機入力 GDS-01**。既知の順序で生成された two-wave 対を用意し、先行 wave だけ
  命令への到着を遅らせる。初期 counter C、addends 1 と 256 を別 wave に与える。
  旧値を返す場合は生成順の結果が `{C,C+1}`、到着順なら `{C+256,C}`。
  新値が返る場合に備え、単一 wave で戻りの old/new を先に識別する。
  0/1/3 の release/done、先行 wave の skipped op、lane 0 inactive と 31/32 active、
  同じ index・異なる index、draw/dispatch boundary を別ケースにする。
  creation order の独立な trace が取れない場合は到着順との比較を合格扱いにしない。

## Packed byte

ISA 12-54 の `V_CVT_PKACCUM_U8_F32` は `f32→u8(S0)` を `S1` で選ぶ宛先 byte に
pack する。現在の virtual `Float32::PackByte` と native は `shift=(S1 & 3)*8`、
`dst=(old & ~(255 << shift)) | (byte << shift)`。現 virtual は MODE で丸めを選び、
負入力と NaN を 0、255 以上を 255 に制限し、denorm の入力処理を先に行う。
ビット選択・丸め・例外時の結果は現 CPU/Vulkan と PS4 を別列で照合する。

| S0 | S1 | 旧値 | 現行の期待値 |
| --- | ---: | --- | --- |
| 2.5 | 1 | `0x11223344` | round-even `0x11220244`、+∞ 丸め `0x11220344` |
| 3.5 | 3 | `0x11223344` | round-even `0x04223344`、toward-zero `0x03223344` |
| +∞ | 4 | `0x11223344` | `0x112233ff` |
| qNaN | 0 | `0x11223344` | `0x11223300` |

active lane の operand と old dst を先に確保し、不要な旧 byte を変更しない。VOP2 と
VOP3 の修飾付きの受理を分ける。native の MODE gating を緩めるのは変換ビットと
carry/exception の観測範囲が一致した後。

## Divide、例外と kill

- ISA 12-139 の SCALE は VOP3b の明示 SDST と VDST に書く。S0 は S1/S2 の片方と
  等しくなければならない。既存 virtual compiler の `EncodeVectorMask(inst.dst[1])`
  を使用。FMAS が読む VCC と SCALE の SDST は別。どちらも VCC に決め打ちすると
  SGPR pair に SCALE を書くコードを壊す。alternate pair と VCC に相反する mask
  を準備し、lane 31/32 で FMAS がどちらを読むかを確認する。
- F32 FIXUP の ISA 12-119 の優先順を `virtual_float32.h::DivisionFixup` の
  独立オラクルとして使う。denominator NaN かつ numerator 非 sNaN は denominator
  を quiet、次いで numerator NaN を quiet、0/0 と inf/inf は `0xffc00000`。
  次に denominator zero、denominator inf、quotient NaN の補正。
  ISA の zero/inf 説明に従う候補では、分母 0/∞の符号は
  `sign(quotient) XOR sign(denominator)`、分子 0/∞の符号は
  `sign(denominator) XOR sign(numerator)` とする。後者は以前の CPU/Vulkan 実装と
  一致するが、前者は異なる入力がある。この候補は公開 ISA 由来で PS4 未照合。
  `S0=-1,S1=+0,S2=+1` と `S0=-1,S1=+inf,S2=+1` で両解釈を判別する。
  通常値の結果を無条件に符号修正する現処理も raw 入力で比較。F64 の同項は
  独立に確認し、F32 の NaN payload を上位へ合成しない。
- SOPP の SETKILL は ISA 上 `KILL = SIMM16[0]`。mutable な wave bit を
  native unconditional discard で置換する形は観測可能な差が消える場合に限る。
  ISA 12-72 の CLREXCP は SIMD 内の wave exception state を消去する。公開 Sea Islands
  ISA の TRAPSTS register code 3 と EXCP[8:0] を実装対象にする。例外源ごとの sticky bit
  記録は未実装なので FP/メモリ演算後の読み出しは拒否し、CLREXCP 後だけ既知の 0 を返す。
  TRAPSTS.EXCP_EN[18:12] と EXCP_CYCLE、trap handler は backing を持たず、対応する register field は拒否する。
  Retail profile は `STATUS.TRAP_EN=0` とし、`S_TRAP` を NOP にする。trap ID 0 と上位予約 bits は拒否する。
  `MODE.DEBUG=0` と `STATUS.TTRACE_EN=0` では `S_TTRACEDATA` を無視する。

## CD と Graphics 実機データ

ISA 13-54 は opcode 104–111 の CD すべてを **LOD per quad** と記載する。
scalarized native の各 lane `Grad` にそのまま対応させる根拠はない。導入時の明確な
判定は `all valid & defined & same derivatives and applicable clamp`。
異なる入力の profile は「選んだ勾配」と「選んだ後の LOD」のどちらを共有するか
から決める。cube の face が異なる場合や sampler の view/寸法が異なる場合は両方式が
違う結果を出し得る。

| 観測 | 入力と必須の出力 | 結果の反映箇所 |
| --- | --- | --- |
| CD-01 | mip 0/1/2/3 を異色にし、quad 各 lane にそれぞれ整数 LOD に対応する勾配を与える。全 lane active、lane 0 inactive、helper のみ lane 0 を分け、quad の四色を採取。 | 選択規則を virtual CPU/GLSL の quad prepass に実装。LOD の最小・最大と固定 lane/first-active を識別できなければ unequal-gradient を未許可にする。 |
| CD-02 | 同じ勾配で lane ごとに clamp 値を変え、mip 色を採取。cube face をまたぐ入力は別試験。 | clamp の共有または per-lane を決定。cube の face 補正を共通 LOD 計算の前後どちらに置くか決定。 |
| TES-01 | domain/partition、raw factor の境界値、二 patch、shared edge。因子と DomainLocation bits、順序つき primitive corners、relative patch、wave/lane/EXEC を同時に採取。 | geometry の量子化と traversal を確定し、reuse 検証前でも観測済み形の geometry profile を使用。 |
| TES-02 | 同座標を含む再参照列、容量超過、patch/instance 境界、65 以上の miss。各 vertex の invocation token と wave/lane を採取。 | FIFO/LRU/no-reuse を区別し、異なるなら trace に合う離散規則を追加。画面だけで wave packing を決めない。 |
| FS-01 | 2×2 の corner を sample ごとに異なる coverage にし、WQM 前後の EXEC、helper の値を使う derivative、discard 前後の counter、sample export を取る。 | QuadRecord の helper、side-effect、frequency と merger の early/late 境界を個別に設定。 |
| EQAA-01 | 4 coverage / 2 fragment から開始。色・深度が異なる fragment で 1 sample だけ更新し、更新前後の FMASK、color fragment、depth、resolve を採取。 | slot の割当・再利用、metadata 更新単位を確定。画面だけで FMASK の物理ビット配置を決めない。 |

実機採取の共通入力は PS4 Base/Neo の区別、shader の raw ISA、初期 PM4/関連レジスタ、
descriptor と backing 範囲、fixture ID、期待する観測の種類。出力は同一 ID の raw
スナップショットと順序付きイベント。単一ケース一致は他 stage・他 GPU profile の
根拠にしない。これらの未知状態は残る設計入力であり、現在のリポジトリと公開 ISA
だけでは最終値を埋められない。
