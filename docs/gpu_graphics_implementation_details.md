# 残項目の実装詳細 — Graphics、Fragment、Renderer

基準は `13ee5a3d`。[残項目の一覧](gpu_remaining_implementation_spec.md)の 5〜8 節と
[実行系の詳細](gpu_execution_implementation_details.md)に対応する。既存実装の関数名を
示し、追加するデータと検証順を定める。新しいデータ配置は renderer 内部で使用する。

## 1. Stage output と Layer

### 最終出力スロットの決め方

`vk_pipeline_cache.cpp::MapOutputs` の三つの enable から、MISC→CCDIST0→CCDIST1 の順で
追加するロジックを一つにまとめる。使用側は native `BuildRuntimeInfo` と virtual
`ReadVertexDistances`、`ReadViewportIndex`、`ReadPointSize`、GS copy output。
native の現方式を共通化する前にゲストの実エンコードと照合する。次は **現 native
方式から予想される値**。固定 slot を読む現 virtual と食い違うケースを含む。

| MISC | CCDIST0 | CCDIST1 | MISC target | CCDIST0 target | CCDIST1 target |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 0 | — | 13 | — |
| 0 | 0 | 1 | — | — | 13 |
| 1 | 0 | 1 | 13 | — | 14 |
| 0 | 1 | 1 | — | 13 | 14 |
| 1 | 1 | 1 | 13 | 14 | 15 |

内部型は `PositionExportLayout{misc_target, dist0_target, dist1_target, clip_mask,
cull_mask, misc_enable_mask}`。target は U32 で未定義を `UINT32_MAX`、mask は独立の
U32 にする。POSITION は既存の target 12。MISC の x/y/z/w をそれぞれ point size、
edge/GS cut、layer/kill、viewport として選ぶ。y/z の競合 enable は事前に拒否し、
有効な出力に対する `RawTarget.written` の欠落を undefined とする。

読み取りを VS と TES の GPU/CPU output collector の共通関数に移す。同じ layout を
GS/copy の最終出力でも構築する。GS 入力は shader の ring record mapping で扱い、
上流が書いた raw 値を final layout で再解釈しない。POS0 の値と clip 距離は初期
vertex record から取得し、clip 後の頂点にも元の flat 値を参照させる。

### Layer の内部配置と attachment への反映

1. `VertexOutput` の末尾に `Word layer; bool has_layer;` を追加。最終出力 owner
   のみ read する。VS 直結、TES 直結、GS/copy は `CollectTriangleFragments` まで
   同じ表現。raw MISC.z は U32 として保存。初期実装は全 corner 同値の primitive
   のみ受理し、layer export 無効なら相対 0。有効で未定義、範囲外、corner 混在は拒否。
   `FragmentInputLayout` が FS layer を要求する場合は同じ値を入力に供給するか拒否する。
2. `DrawRasterState` に `layer_count=1` を追加。renderer で各有効 color/depth の
   view の相対 layer count の最小値を render layer count とする。各 plane は
   `{base_slice,slice_count,width,height,format,samples,backing}`。物理 slice は
   `plane.base_slice + relative_layer`。multi-layer 無添付 draw は guest 設定が
   確定するまで layer 0 に制限。MRT 番号は既存 FS export と color plane で選ぶ。
3. `CollectTriangleFragments` 内の sample index を
   `(((layer * height + y) * width + x) * samples + sample_id)` に変更。
   先に checked U64 で算出し、`OrderedSampleEvent.sample` に書く前に U32 と
   framebuffer.size() の両方を検査する。primitive が処理される元の順番と ordinal は
   維持する。Merger ABI は flatten 済み index を使うため、GPU event の形式は維持できる。
   layer をまたぐ FS/GDS/VMEM の効果は既存 batch の順序判定を適用する。
4. `ExecuteVirtualGraphics` で作る各 plane の snapshot を slice-major に配置。
   single-sample は Vulkan copy の slice を一枚ずつ指定。MSAA は既存
   `VirtualAttachmentSamples` に single-layer view と layer 分の slice buffer offset
   を渡し、64-wide kernel の Dispatch 形式を保つ。depth writeback 側にも同じ slice
   を渡す。FMASK は別の backing metadata range で追い、初期 layered path は既存で
   正しさを示せる uncompressed 形式に限定。EQAA を開ける段階では FMASK/fragment の
   slice 対応を確認し、slice ごとに既存 `EqaaFrame` を使う。
5. 全 slice の down/up copy と writeback 資材を反映前に preflight。成功した batch の
   実際の write 範囲のみ、物理 slice に変換して dirty/invalidate する。隣接 slice
   と同一 backing の texture view は exact-coherence の subresource 範囲で判定する。

fixture は width=2,height=3,samples=4 の 2 layer。layer=1,x=1,y=0,s=2 の event は
index 30、layer=0 の同一位置は index 6。color base_slice=3、depth base_slice=7 の
場合はそれぞれ物理 slice 4、8 にだけ書く。MRT1 の有無で layer が変わらない、
2 番目の layer が depth view 外なら draw 全体で何も書かない、と確認する。
viewport、point size、distance の有無は stage 別に組み合わせる。

## 2. Tessellation と Geometry

### Tessellation

1. 既存 LS/HS cohort が出力する patch の raw factors、control point rings、
   relative ID、LDS/off-chip の範囲を `PatchIdentity` に紐付ける。factor export と
   LDS の複数候補は現在の TessFactorStore の契約で選び、未定義値を 0 にしない。
2. factor 準備を `raw → guest profile の clamp/partition → segment plan →
   tessellation_geometry.cpp → PatchMesh` とする。segment plan は各 edge と inner
   の segment 数、座標規則、winding、cull の理由を持つ。domain 点は浮動小数点値を
   raw U32 の三成分で保持。隣接 edge は逆向き trace を両方保存する。
3. `tessellation_replay.h::BuildReplay` は traversal 順の `PrimitiveEvent` を
   入力に、cache/reuse が確定した場合だけ hit を利用する。miss に出力 slot を割当し、
   primitive の ordinal と lane を分ける。reuse の key は少なくとも
   `{PatchIdentity,point_id}`。patch/instance/resource_epoch の境界で別 identity。
   `PrepareTesWave` に物理 CU を渡す代わりに観測可能な patch/residency/RELID だけ渡す。
4. profile への反映は geometry と reuse/packing を独立に行う。capture の各 edge 長、
   精度、境界、traversal trace を既存候補と比較し、一致した項目の evidence を更新。
   未確認の packing を許すのは wave membership と無関係だと判定したパスに限定する。

候補モデル fixture は二 patch に同じ座標を用意し、patch 0 の corner `[0,1,0]` と
patch 1 の `[0,1,0]` を投入する。reuse 有効・容量 2 の候補では各 patch 内で
corner 2 が corner 0 と同じ slot、別 patch は別 slot。reuse 無効なら全て別 slot。
65 miss の単一 cohort では論理 Wave64 の候補は 64＋1。PS4 採取は triangle/quad/isoline
×合法 partition で、1近傍、整数/奇偶境界、clamp、±0/NaN/∞ を raw factors にし、
coordinates、primitive corners、relative ID、wave/lane の順に採取する。同一座標の
invocation を shader 側で別 ID として記録し、reuse と発行順を分離して判定する。

### Geometry

`virtual_graphics_draw.h::ExecuteGeometryStage` の既存 `GeometryStage` と read/write
ring bindings を起点に、入力 primitive の slots を ring vertex 順に変換する。
adjacency は `ReplayPrimitive::Slot` と shader の ABI で指定し、raster-facing 3 corner
だけから再構築しない。emit 毎に `{input_ordinal,stream,emit_ordinal,strip_id,ring_slot}`
を採番し、その瞬間のデータを frozen ring slot に置く。CUT は対象 stream の
strip_id を進める。out limit 超過または必須出力未定義なら draw を私有領域のまま失敗にする。
copy shader が読む ring slot は emit record のもの。copy 後に final layout を読む。

候補 fixture の stream 0 が A,B,C,cut,D,E,F を出す triangle-strip なら ABC と DEF の
二 primitive。途中 cut と空 strip は余計な primitive を作らない。別 stream の cut を
混ぜても stream 0 の strip に影響しない。shader が読む入力 ID、emit 順、実際の
stream-out 書き込みは別々に観測。未確認な stream-out、GS cut flag、edge flag、
混在 layer は各ゲートを維持する。

## 3. Clip、Fragment、sample メモリ

- **Clip と組立**。`fragment_clip_replay.h` は homogeneous plane を列挙し、新しい交点の
  元頂点重みを `A + t*(B-A)` で更新する。距離が相反する有限端点では
  `t = dA/(dA-dB)`。cull の判定は元 primitive 全 corner を使う。clipping 後も
  primitive ordinal、layer、flat source を保持する。screen rectangle は従来の
  非同値ケースを拒否。点と線の coverage は既存 point/line raster と sample positions
  を使い、端規則（last pixel、scissor、幅）を PS4 fixture で選ぶ。
  dA=−1,dB=1 の線は t=1/2、flat は元の provoking corner から変わらない。
- **Quad と WQM**。`RasterizeQuad` → `SelectSampleGroup` → `PackWaves` の単位を維持。
  `QuadRecord` の covered/helpers を `PrepareFragmentState` へ渡し、初期 EXEC、
  valid、export_lanes、side-effect predicate を別々に扱う。同一 quad の全参照値を
  snapshot して derivative を計算する。quad の numeric fixture `[1,3,5,9]` なら
  上段 ddx=2、下段 ddx=4、左列 ddy=4、右列 ddy=6。helper を一つ選び、
  derivative に供給できても coverage と store に加わらない許可形をテストする。
  ゲストが helper 全体を観測する shader は実際の lane/wave profile が得られるまで拒否。
- **補間・sample rate**。coverage は plane sample 座標、通常補間は pixel center、
  centroid は `QuadLane::centroid_sample` と測定済み priority、sample-rate は
  指定 sample 自体で評価する。flat は元 corner、linear は元頂点重み、
  perspective は `sum(weight*v/w)/sum(weight/w)`。重み 1/2,1/2、v=0,8、
  w=1,3 の linear は 4、perspective は 2。PS4 で sample による発行数、
  部分 coverage と centroid priority、sample mask 前後の centroid 選択を判定する。
- **Z/S、kill と順序**。`fragment_merger.h::Admit/Finish` に同じ sample index と元
  ordinal を渡す。late では shader 副作用→mask/kill→Z/S→color。early は既存
  `Schedule` 上の許可条件を満たす場合だけ、Z/S の時点を早める。
  同じ sample に対して前 ordinal の最終更新が次の必要読取りより前になるよう、
  slice 間で checkpoint をまたいでも順を維持。stencil fail/Z fail/pass ごとに
  operation を一回だけ選ぶ。depth less、初期 .5、後続 .25→.75 なら最終 .25、
  late の両 FS 実行と pass が 1 であることを分けて集計。明示 depth/stencil
  export、alpha-to-coverage、ReZ の組合せで順が分からない形は拒否。
- **MSAA/EQAA/FMASK**。coverage sample index と color fragment slot、depth anchor
  を区別する。各 slice の `EqaaFrame` で `DecodeEqaaMap` を使って展開、
  `OrderedSampleEvent` を既存 replay/compact に渡して再圧縮する。
  試験用 map `[0,1,1,0]` で slot color `[10,20]` は展開後 `[10,20,20,10]`。
  1 sample だけを変える test は、残 sample の新 map 経由の値と untouched depth を比較。
  未対応の fast-clear/compression、fragment slot が足りない frame、unknown FMASK
  map は公開前に拒否。PS4 の capture は最終画像に加え raw map、color fragment、
  depth anchor の前後を取り、書かれた集合と resolve 結果を確定する。
- **Format、blend、resolve**。raw attachment に `ColorAttachmentLayout` で component を
  decode し、必要な sRGB 変換と blend を行い、一度丸めて encode、write mask を raw
  component 単位で合成する。logic op は対応する raw-format bit field 上に限定。
  depth は quantize 済みの guest field で compare と write を突き合わせる。
  R32 integer と normalized は別経路にし、unsupported packing は明示拒否。
  R/G が `{0x12,0x34}` の旧値に R のみ `0xab` なら `{0xab,0x34}`。
  resolve は MRT0/1・両範囲・sample count・format を先に検査。
  feedback は同じ物理 backing の sample を読み直す順が証明できる場合だけ受理する。

## 4. Draw/dispatch の反映と再試行

| 順 | 既存の入口 | 移動するデータと失敗時 |
| --- | --- | --- |
| 1 | `Rasterizer::ExecuteVirtualGraphics` / `ExecuteVirtualCompute` | 同一 guest epoch のレジスタ、direct/indirect arguments、index 範囲、stage、shader、attachments を capture。間接 producer の完了後に読む。オーバーフロー、未対応 PM4、query/predication をここで判定。 |
| 2 | `PipelineCache` と stage plan | native と virtual の admission を独立に評価。静的 key は shader hash、stage/output layout、guest profile、host 能力。アドレスと動的 binding は capture へ。Vulkan pipeline 生成に失敗した場合はゲスト副作用前だけ next path。 |
| 3 | `CollectTriangleFragments` / dispatch reference | stage と subdraw 順を保存し、既存 exact-coherence と scratch は transaction 所有。fragment event と sample、write footprint を全 stage 分確保。途中の fault では未確定の scratch を捨てる。 |
| 4 | `CommitTriangleFragments` と renderer writeback | merger は private sample array だけを更新。resource/destination、buffer upload、layout barrier、timeline と copy capacity を全件検査後、buffer/image/FMASK/GDS を記録。alias histories も成功時のみ公開。 |
| 5 | queue と cache | command を submit した後の failure は通常の fallback に戻さない。slot/buffer/view は timeline 完了まで保持。成功後に実 dirty range を記録し後続 draw/dispatch と同期。 |

テストシーケンスは subdraw A が private color/GDS/VMEM を変更し、B が範囲外 layer
または budget overflow になる場合、全 backing checksum、dirty flags、query 値が
開始時と同じことを確認する。A/B が成功した場合、後続 native read と virtual read が
同値。query が product path で保持できない組は事前拒否。書き込み成功後の再試行を
起こしてカウンタを二重更新しない。

## 5. 実装時の完了判定

| 判定単位 | 記録する結果 |
| --- | --- |
| 命令・ABI | 実命令語、変更 PC、期待 SGPR/VGPR、EXEC/VCC、definedness、memory/export、拒否ステータス。ソースの追加と、テスト実行結果を別欄に記録。 |
| Vulkan | 生成 SPIR-V と validator 結果、直列・cooperative CPU 差分、validation error。subgroup 32 を検証し、Wave64 経路も比較する。 |
| PS4 | Base/Neo、機材、使用 register bits、raw trace と入力、競合の許容結果、profile に取り込んだ項目。ゲスト規則の違いが観測された形式は profile 別にする。 |
| 実ゲームと性能 | 同一 scene/PM4、Compute と各 Graphics stage の trace、画面、frame p50/p95、temporary memory。GTX 1660 Ti と Wave64 GPU のドライバ・能力を記録。 |

既存 CPU/Vulkan fixture の差分検査と PS4 の OpenOrbis homebrew を使い分ける。
着手は出力マップと Layer、B128 と shader admission、Texture、現行の reference
との比較を並行に進められる。GS/TES の profile、非均一 CD、ordered count、残る
coverage/FMASK 規則は実機の観測後に対応域を広げる。
