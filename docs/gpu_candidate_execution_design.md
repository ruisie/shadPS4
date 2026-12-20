# 残項目の候補実行設計

基準は `31bc9f38`。既存の[実行系詳細](gpu_execution_implementation_details.md)、
[Graphics 詳細](gpu_graphics_implementation_details.md)と
[実機確認項目](gpu_guest_semantics_resolution.md)を土台にする。
ここで定める候補は、未確認の入力を最後まで処理するための明示的な実行モデル。
以下の固定入力に対する結果は候補モデルの期待値で、PS4 での測定値とは区別する。

## 実行入口とデータの隔離

1. 既存の `ExecuteVirtualCompute` / `ExecuteVirtualGraphics` の前に shader、
   bindings、PM4、既存 profile の適用条件を解決する。通常起動は既存ルートを使う。
   検証用 replay runner だけがこの文書の候補 profile を明示指定して同じ実行系を呼ぶ。
2. 選択する profile はジョブの開始時に固定し、shader・layout・GPU pipeline cache の
   key に mode と profile version を含める。CPU と Vulkan は同じ決定済みの値を使う。
   異なる profile を途中で混ぜず、試験ケースは job ごとに初期 snapshot を複製する。
3. 候補の違いが観測できる位置は、命令・stage・PC・論理 wave/primitive・入力・選択値を
   guest buffer と分離した trace に残す。検証 runner の出力は scratch snapshot と trace。
   実ゲーム側の VMEM、GDS、attachment、query へ公開しない。通常ルートは検証済みの形、
   または既存の厳密条件で同値性を示せる形だけを処理する。差が不明なまま選択する
   共通の「許可」フラグは作らない。
4. 解決規則は運用時の名前文字列で切り替えず enum と小さな固定レイアウトの値にする。
   decoder が認識しない opcode、範囲外・非対応 format は PC と原因つきで失敗する。
   同じ候補を適用できる条件だけを広げ、入力が足りないときは架空のレジスタ値を補わない。

| 差し替え点 | 最初に実装する候補 | 比較用の設定 |
| --- | --- | --- |
| DS ordered 生成枠・返り値 | 発行元の連番、更新前の counter、最下位有効 lane の value、old を有効 lane 全体へ返し、done で次 wave | 返り値と選択 lane を個別に比較。release 後の ownership を比較 |
| 競合する返り値付き atomic | 同じ wave 内の lane 昇順、wave 間は生成順 | lane 降順、異なる wave 順 |
| 浮動小数点の境界 | 既存 software 演算、F32 FIXUP の ISA 表、後述の SCALE 拡張 | payload・符号・丸めの切替は演算単位 |
| Texture CD | 固定 upper-left lane の勾配と shader clamp を quad 内で共有 | first-active 勾配、lane ごとの shader clamp |
| Tessellation | 既存 mesh 生成と primitive 順、patch-local FIFO14、境界で flush | reuse 無効、LRU、容量変更、trace 順 |
| Layer / viewport | 元 primitive の provoking corner | corner 0、全 corner が等しい場合だけ |
| Fragment | 2×2 quad、初期 EXEC は covered、WQM で valid quad へ拡張 | helper 有効範囲、centroid priority、sample-rate packing |
| EQAA/FMASK | 既存の frame/compact 形式、空き slot 最小番号、試験用 packed map | 既存 frame の map を入力として保持、anchor 選択を変更 |

## Compute と Wave64

opcode ごとに validation → read-set snapshot → evaluate → preflight write-set → commit。
既存の `WaveState` と `WorkgroupState` を使う。論理 lane `i` の物理配置が
二つの subgroup32 なら `half=i>>5; local=i&31`。READLANE はレーン値を先に収集し、
SGPR を一度だけ更新する。frame/checkpoint は logical lane ID を格納する。
SGPR、VCC、LDS、memory ordering の実装は[実行系詳細](gpu_execution_implementation_details.md)
のとおり。参照モードの lane 63 に `0x11223344` を置き lane 0 から指定すると、
SGPR とそれを参照する後続アドレス算出で同じ値が読める。

**SDWA/DPP と動的 SGPR。** 既存 `RelativeMove`、`DppAlu`、`SdwaAlu` の
operand 列挙をソースで共有する。未接続の operand 形は幅・source lane table・
アクティブ条件・保存マスクを定めてから追加する。参照実装の DPP tail/境界は
bound-control が zero を要求する場合だけ 0、それ以外は宛先保持。元 lane があるのに
VGPR 値が未定義なら状態を失敗として返す。特殊 SGPR や特権/debug 命令は、合法な
通常 VGPR/SGPR に別名をつけない。観測した trap や状態が再現できないものは明示拒否。

### DIV、FP と wave 状態

- **F32/F64 SCALE**。有限非ゼロの src1/src2 と、どちらかに一致する src0 を受け取る。
  既存 evaluator が定義する結果を優先する。それ以外の検証候補では、片方でも指数が
  最小 normal 未満、または `en-ed` が最小 normal 指数未満なら試験用 scale up、
  `en-ed` が最大 normal 指数を超えるなら scale down、残りは unscaled とする。
  `en,ed` は各入力の正規化後の指数。候補定数は F32 で ±32、F64 で ±128。
  scale は `scalbn(src0,shift)` を既存 software で一度丸め、`SDST[lane]=(shift!=0)`。
  overflow する候補や 0/NaN は旧 evaluator が処理できない場合は拒否する。
  FMAS は通常の fused 値に VCC=1 のスケーリングを既存の F32/F64 evaluator の範囲で適用。
  一連のアルゴリズムを検証する fixture はスケーリングの向きが分かる
  `{src0 bits,VDST bits,SDST,VCC,FMAS output}` を保存し、SCALE と FMAS を別々にも比較。
  この SCALE 拡張の値・閾値は設計用候補という扱いで既存通常経路へは接続しない。
- **FIXUP**。F32 拡張候補は [ISA の優先順](gpu_guest_semantics_resolution.md)
  を使用する。NaN を quiet するときは payload と sign を保って quiet bit だけ立てる。
  無効形 0/0 と inf/inf は `0xffc00000`。finite denominator 無例外入力は S0 を返す。
  特殊値の出力符号は ISA 記述の S0/S1 XOR を初期候補、既存の S1/S2 XOR を比較候補。
  F64 の未対応形に同じ順を使用する場合は検証用限定、quiet bit は fraction bit51。
  subnormal は入力 MODE と出力 MODE の適用を分離して trace を取り、uncertain native
  lowering を使わない。
- **Sqrt/Rcp/RSq/TRIG**。既存 software の opcode 別 evaluator と MODE を優先。
  追加の special-case 候補は zero/NaN/∞ を compute 本体前に判定し、SQRT は
  −0 保持、+∞ 保持、負の有限値と −∞ は quiet NaN。有限 SQRT は既存演算、入力/出力
  denorm と丸めを明示。RCP/RSQ の近似テーブル適用は別 switch で分離し、table のない
  入力を native と同じ通常経路で認めない。PACK は既存 `Float32::PackByte` を使用。
- **例外・kill・停止**。SETKILL は `killed = imm & 1`、続行し next PC へ。
  候補の FS export と外部副作用は実行時点の killed を検査し、既に行った store を
  取り消さない。
  `kill 1 → kill 0 → export` で export が残ることが候補の期待値。
  CLREXCP は wave-local sticky exception state の `TRAPSTS.EXCP[8:0]` を 0 にする。
  個別例外源の記録がない間は status を unknown とし、read を拒否する。clear 後は
  known-zero として扱う。TRAPSTS.EXCP_EN[18:12]、EXCP_CYCLE と trap handler は未実装で、対応する register field は拒否する。
  SENDMSGHALT は既存で扱えるメッセージを一度送った後に停止状態へ移る。resume 対応時も
  その PC のメッセージを再送しない。
- **S_MEMTIME**。実機クロック周波数がない virtual 経路は、Workgroup の scheduler slot を
  1 tick とする共有 64-bit カウンターを候補にする。各 slot の開始に全 wave の backing を
  同じ値へ進め、最初の値を 0 とする。sleep 中の slot も進み、budget checkpoint をまたいで
  値を保持する。独立 Wave 実行ではその Wave の各 `Step` を 1 tick とする。これは実時間や
  PS4 cycle との一致を主張せず、未定義入力で shader を停止させないための仮想時計である。

### GDS ordered counter と同期

候補 decode は旧世代向け LLVM 形式の `offset0[7:2]` を counter index、
`offset1[0:4]` を release/done/stage/swap として検査し、それ以外は拒否。
resource の identity は `{guest context, allocation, stage type, counter index}`。
counter は候補では U32、M0 は allocation lookup で既に解決した snapshot と照合し、
未知の wave 順を M0 値から生成しない。generation sequence は guest 入力を列挙した順に
dispatch なら group linear index と group-local wave index、graphics なら stage が
組んだ cohort の順から付ける。候補結果を PS4 の実際の生成順と同一視しない。
現行の Compute scheduler は OFFSET0 の aligned counter word ごとに 64-slot header 内の
cursor を保持する。これにより異なる GDS counter の待ち wave は互いを塞がず、同じ counter
の反復要求は各 wave の `done` ごとに creation-order で一巡する。Graphics replay cohort
間の counter 別 cursor と record を越える backing はまだこの実装範囲に含めない。

| イベント | 候補状態遷移 |
| --- | --- |
| wave 作成 | domain の ordered scope に順序枠を登録し、`next` は未退役の最小 sequence |
| wave が要求 | active の最下位 lane の Value を取得。空 EXEC は戻り値を変更せず要求を生成しない。ソース検査失敗は一括失敗 |
| grant | `sequence==next` かつ owner が空か self の場合のみ。old を保存し add は mod 2^32、swap は Value に置換 |
| release/done | release で owner を空にし、done でその sequence を退役。release のみの場合は同じ sequence の次要求を待つ |
| completion | 同じ old を EXEC の全 lane の dst に書く。PC で照合し一回消費する |
| END | この scope に pending がない wave を退役させる。所有中の wave が END したら protocol failure |
| 進行不能 | grant/runnable がない場合、循環待ちなら失敗。checkpoint と再開上限は既存 scheduler を利用 |

初期値 7 で W0 の add=1、W1 の add=256。W1 が先着しても、W0 終了後に
W0/W1 の old は 7/8、最後は 264。W0 の pending 完了後に次 checkpoint を再開しても
値は再加算しない。既存 `StepGdsAccess` の APPEND/CONSUME と state を混ぜない。
B64/B128 はそれぞれ独立の語の更新述語と old 値形式を保つ。重なる returning atomic
の候補は lane 昇順で scratch に全結果を作る。通常経路で race の結果が観測される
場合は同値条件か実機の順が必要。

GWS は既存 `SynchronizedStageContract` に実験用の明示割当と全参加者を与える。
lease と fence を越える backing は Draw/Dispatch の resource epoch で扱う。
off-chip LDS は patch-slot × stride の checked index。dynamic SRT は guest アドレス
と raw descriptor の有限集合を読み取り可能な snapshot 内で展開。alias は物理 byte または
画像の subresource/sample で追い、変換の逆写像がなければ候補でも書き戻しを許可しない。

## Texture と storage image

`virtual_gcn_compiler.h` の Image flags にある CD、explicit gradient、clamp を
`StepImageLoad` の sampling 分岐まで保存する。CPU/Vulkan は snapshot の
logically identical な texel と sampler を使う。D と CD で座標や dref の register
選択を共用してよいが、LOD の決定単位は分ける。
CD の全 compare/clamp/offset encoding は native explicit-gradient lowering と値が
一致する根拠がないため Virtual Wave を選択する。

1. quad を論理 lane `lane & ~3` でそろえ、入力の raw gradients を PC の read-set
   に保存。固定 lane 0 は quad の最初の論理 lane を選ぶ。first-active は
   `ctz(active & quad_mask)`。fixed source が未定義または valid 外なら
   `UndefinedInput`。座標、array slice、dref、offset と宛先は各 lane の値を使う。
   shader LOD clamp は gradients と同じ固定 lane から読む。cube では既に face-local
   として供給された明示勾配だけを使い、face 空間への再投影はしない。
2. 候補 2D の rho は `max(length(dx*size),length(dy*size))`。
   `rho==0` は negative LOD、その他は `log2(rho)`。
   既存 virtual の入出力精度と sampler の選択を共用し、候補のために CPU/GPU で
   異なる組み込み近似を導入しない。cube の implicit LOD は upper-left lane の face を
   source として四方向を face 空間へ投影し、quad 共通の rho を計算する。source 面の
   別の cube-array element の lane、source 面の背面になる lane、cube 角の未定義方向、
   `rho` 非有限は拒否する。各 lane の texel
   address は元の face と座標で独立に計算する。この source-face 選択は推定候補であり、
   実機比較前の動作として扱う。
3. 候補の順序は raw LOD、shader/sampler bias、shader の LOD clamp、sampler と
   view の range。CD の raw gradient LOD と shader clamp は選択 lane で quad 内共有し、
   compare reference は各 lane の値を使う。
   min/mag は bias と clamp の合成結果から既存の virtual 判定に渡す。
   LZ は mip 0、explicit LOD は TA 推定値を置き換える。fractional mip blend は既存
   filter evaluator。gather は整数 mip を選び、通常 sample の weighted color を合成しない。
4. 候補 gather は base が `floor(uv*size-0.5)`、offset を base に足し、
   結果順は `(x,y+1),(x+1,y+1),(x+1,y),(x,y)`。四 tap に個別の address mode と
   format decode、component select、必要なら compare を適用する。
   custom border は descriptor の format で decode。half-border 未測定形式の候補は
   tap ごとに境界外を border 値とし、color の平均を合成するモードの場合のみ weight を
   保持。integer gather は raw component bits。view は relative mip/slice から backing
   の絶対値に変換し、seam 跨ぎは既存 cube helper で address と trace を決める。
5. `uv=(0.5,0.5)`、2×2 の行順が `{10,20,30,40}` の gather fixture は、
   この候補で `{30,40,20,10}`。4 mip を色 10,20,30,40 にして CD の左上勾配を
   mip 0、次 lane を mip 2、左上 EXEC を無効にする。候補 fixed は他 lane に 10、
   first-active は 30。valid だが helper の左上 lane と、undefined な左上 lane を別 fixture にする。
   左上 lane と他 lane の gradient を異ならせて共有 mip 選択を確認し、同じ quad で
   trailing clamp が lane ごとに LOD を上げることも比較する。
6. storage image は既存 `ImageStore2D`/`ImageAtomic2D` の raw field から
   format と byte interval を選択。dmask の対象外を保持し、atomic の read/modify/
   return を field 一つにつき一回。R32 ADD の fixture は `old=7,value=2 → return=7,
   stored=9`。real workload で使う未対応 typed packing は、フォーマットの
   decode/encode と物理 alias 条件が揃うまで未許可。

## Tessellation、Graphics stage I/O と Geometry

- **Tessellation**。`tessellation_geometry.cpp` の既存 generator を domain と合法
  partition mode ごとに呼び、`PatchMesh` の primitive event 順を最初の候補にする。
  factor decode で原ビットを保ち、clamp と partition を別段にする。
  数値は `tessellation_geometry.cpp` が定めた候補を使用し、2本目の mesh 計算を
  作らない。初期値 `ReplayProfile{reuse=Fifo,capacity=14}`。キーは
  `{draw,subdraw,instance,patch,residency_group,resource_epoch,point_id}`。
  hit で既存出力番号を使い、miss だけ TES を発行。FIFO hit で順番を更新しない。
  境界で cache と wave を flush、partial wave の `valid=exec=(1<<count)-1`、
  64の場合は全 bit。異なる patch の相対 ID は `PrepareTesWave` にそれぞれ渡す。
  capacity 2 で point 列 `0,1,0,2,0` は FIFO hit `0,0,1,0,0`、LRU は
  `0,0,1,0,1`。実機 trace がある場合は mesh の順序、reuse、packing の順に
  referee を差し替え、fragment への接続を変更しない。
- **Geometry**。`ExecuteGeometryStage` の source slot を `ReplayPrimitive::Slot(c)`
  で求めて既存 GS ring を埋める。stream ごとに emit cursor と cut boundary を保持。
  triangle strip は偶数 primitive `[a,b,c]`、奇数は `[b,a,c]`。
  cut はその stream だけ履歴を空にし、cycle をリセットする。copy shader は
  emit record の frozen GS ring を入力に一度だけ起動し、最終の POS/parameter exports
  を map する。strips `A,B,C,D,cut,E,F,G` の候補は `ABC,CBD,EFG`。
  stream-out の候補は各 stream の byte cursor を有限 backing 内で進め、emit 時点の
  値を scratch へ保存する。別 stream と書き込み範囲が重なるときは order model
  で表せる範囲だけ検証実行。公開先を特定できない stream-out は失敗。
- **Layer/viewport、clip、point/line**。`MapOutputs` 相当のレイアウトを VS、
  TES、GS/copy ごとに構築する。候補の mixed index は clip 前の
  `primitive.provoking_slot` を選び、rectangle を二分しても元の index を共有。
  比較候補は corner 0。array layer は前仕様の checked
  `(((layer*height+y)*width+x)*samples+sample)` で sample RAM を指定。
  depth/cb の物理 slice は別々の base_slice に同じ相対 layer を加える。
  clip は homogeneous の既存 plane sequence で intersection と補間基底を更新。
  point は中心に size 幅の半開矩形、line は既存 raster の最終端除外設定を候補の初期値。
  screen rectangle の候補は三点で確認できる軸平行な場合だけ第四点と補間基底を作り、
  projection 前の clip 規則が必要な状態、base の無い edge/GS cut フラグは
  stage 固有の別分岐で処理対象を判定する。cull/kill の検証候補は全 corner 条件、
  edge は元の edge にだけ持たせ、clip が作る edge の扱いを trace に残す。

## Fragment、EQAA、format と反映

1. `RasterizeQuad` で layer/primitive/subprimitive/sample-rate ごとに 2×2 record を
   作る。初期 EXEC は coverage のある lane。WQM 中は、そのうち一つでも active
   の valid quad 全体へ拡張し、明示的 restore で保存 EXEC に戻す。候補初期値では
   helper は VGPR/derivative に参加し、外部 store/atomic と export は
   `EXEC & covered & ~killed` を用いる。quad pair の微分は既存 `FineDerivative`。
   coarse は row0/col0 を使用。centroid は covered の最小 sample id。
   sample-rate は sample ID ごとに wave を組み、別 sample group の helper を流用しない。
2. `Admit` / `Finish` に渡す key は `{layer,pixel,sample,ordinal}`。
   late は FS → export/kill/sample mask → Z/S → color。early 候補は FS 前に Z/S test、
   depth/stencil write は既存 schedule が定める場合だけ early で反映する。
   shader depth/export stencil で同じ順が保証できない形は late の別候補、
   Feedback/side effects を観測する ReZ の形は確定 profile を要求する。
   同じ sample のイベントは元 ordinal 順、同一 wave の複数 lanes を別々に再実行しない。
3. EQAA は pixel ごとの `EqaaFrame` に coverage→color slot と sample→depth anchor
   を分けて保存する。fixture map の bit 順は `bits_per_index=ceil(log2(slots))`、
   sample i の slot を `i*bits_per_index` から格納。slots=2/coverage=4 の
   `[0,1,1,0]` は `0x6`。これは試験 scratch 表現。
   `DecodeEqaaMap`→論理 sample への展開→順序付き merge→`CompactEqaaFrame`。
   候補 compaction は raw 値一致を share、現在の slot が同じ値なら保持、
   新規値は最小空き slot。空きが無ければ失敗し既存値を保持する。
   更新 fixture は color slots [10,20,未使用,未使用] に [0,1,1,0] を与え、
   sample1 だけ 30 にして論理 [10,30,20,10] を得る。旧 slot 1 は 20 のまま、
   sample1 を slot2 に付け替える。depth anchor は独立に、未更新 sample は保持。
   読み書きする物理 FMASK の実形式は既存 `EqaaMapEncoding` と対応が確定した
   タイプだけ。ゲーム側 metadata に fixture 表現を書き込まない。
4. format は `ColorAttachmentLayout` で raw field を選び、有効な blend/logic op/
   mask と整合させる。depth では既存 D16/D32 に加え、D24 UNORM の試験候補を
   round-to-nearest-even `clamp(depth,0,1)*0xffffff` とし、S8 field は独立保持。
   depth 0.5 は `0x800000`。NaN と fast-clear/compressed の非対応状態は拒否する。
   alpha coverage の候補は alpha を sample count の整数に丸め、priority の先頭から
   mask を有効にし、coverage と AND。resolve は covered の順序付き logical sample
   から format 対応の average を行い、color space の encode は最後に一回。
5. feedback の検証候補は同一 draw の primitive ordinal ごとに private image epoch を
   更新。後の primitive はその epoch を読み、同一 primitive 内は開始 snapshot。
   subgroup/lane 単位の interlock が必要な場合は対象外と記録する。shader store と
   attachment への書き込みも scratch 上で trace し、bytes、slice、format/metadata
   を確認してから既存の transaction に渡す。

## 実装単位と受け入れ確認

| 実装単位 | 固定比較と到達条件 |
| --- | --- |
| Wave64/SRT/ISA | lane31/32/63、alias、複数 workgroup、保存再開。GCN 台帳は opcode の encoding/stage/修飾ごとの受理・拒否・未判定を既存の判定表に落とす |
| GDS/atomics | 後続の先着を reorder、フェンス越しの observable 値、重複範囲、全方式で同じ candidate trace |
| Texture | fixed と first-active の差を mip 色で再現、同一致入力で差なし、gather 順と format raw 値 |
| TES/GS/Layer | FIFO/LRU の意図した output slots 差、strip cut、array slice 反映、provoking layer、未対応 draw 全体の rollback |
| Fragment/Frame | helper の値が derivative に入り外部 write は出ない、early/late の順、EQAA sample1 の更新だけ、有効 slice を保った resolve |
| Renderer | CPU/Vulkan が保持する mode/profile/version を比較。candidate → 通常への cache 混入がない、失敗時に backing と dirty state と query が不変 |

CPU 候補を先に固定入力で検査し、同じ入力と profile で直列 Vulkan と cooperative Vulkan
を差分比較する。SPIR-V、フルビルド、実ゲーム、PS4 Base/Pro 測定は別々に記録。
実機から判定できた規則は対応する関数の値だけを置き換え、対象 PS4 profile と実際に照合した
入力範囲を書き込む。対応していない opcode の台帳行、未観測の例外の組合せと形式は、
候補規則を一つ書いたことをもって通常対応には移さない。
