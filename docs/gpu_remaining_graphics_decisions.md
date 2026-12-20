# 通常ゲーム実行で採用する Graphics と Renderer の規則

[残項目実装仕様](gpu_remaining_implementation_spec.md) §5–8 の具体化。最初の通常範囲は [通常ゲーム実行設計](gpu_normal_execution_design.md) を使い、その後に下記の機能を同じ draw path に接続する。PS4 で測定していない選択は実装で使う推定値として固定する。利用可能な raw register やメモリ形式を特定できない場合の診断条件も先に決める。

## 1. Graphics stage の ID、レジスタ、出力

draw record の識別子は `{submit,draw,subdraw,instance}`。patch・primitive・invocation・stream ID を別々に持ち、レーン番号はその identity の代用にしない。stage layout を VS/LS/HS/TES/GS/copy/FS ごとに pipeline key に保存する。layout の構築は `MapOutputs` の MISC→CCDIST0→CCDIST1 の有効 slot 圧縮則を共通化し、各 slot に mask と definedness を持たせる。parameter export は semantic index で接続し、POS の slot と混ぜない。Layer/Viewport/PointSize は最終頂点生成段から読む。copy shader がある場合は copy の出力を採用する。Layer と Viewport の mixed 値は clip 前の provoking corner から採り、layer は使用する各 attachment view の相対 index として検査する。

FS `PackedAncillary` は bits 8..11 に sample ID、bits 16..26 に view-relative Layer を格納する。virtual replay は primitive が選んだ layer と sample-group の先頭 sample を使い、未使用 bit は 0 にする。1 sample は sample ID 0。multisample で sample-group が一意でない pixel-rate draw は `ancillary` を使う shader ごと virtual replay の対象外とする。Layer は 11-bit 範囲、sample ID は 4-bit 範囲で検査し、両方を packed VGPR に一度だけ書く。

`Format32_32_32` coherent image は12-byte texelとして正規化し、`R32G32B32_UINT` を byte-preserving cache view に使う。`UINT`/`SINT` は32-bit raw field、`FLOAT` は binary32 bit pattern のまま replay する。RGB32 view の storage-image capability がない host では native fallback または explicit reject を維持し、4成分に拡張して隣接 texel byte を巻き込まない。

E5B9G9R9 color target は opaque RGB raw transfer で late merger へ通す。CPU/GPU merger の canonical slots は3つの binary32 bit pattern、alpha は 1.0、4つ目の slot は元 packed dword の保存に使う。全 RGB を COPY する時だけ受理し、shared exponent の再 quantize は texel commit 時に一度行う。blend、logic、partial channel write は拒否する。MSAA は image/view の Vulkan compatibility が双方向に成立し、R32_UINT storage view と storage-image capability が揃う場合だけ許可する。変更なしの raw dword はそのまま保存し、clear と sampled-texture decoder は `mantissa * 2^(exponent-24)` の共通規則を使う。

A2B10G10R10 SNORM は four-component packed signed format として raw 10/10/10/2 fields を保ち、CPU/GPU merger の両方で signed decode と bounded re-encode を使う。blend は linear signed-normalized domain で可能。Vulkan 側が attachment format / storage transfer capability を満たさない場合はこの virtual path を拒否する。

RGB565、RGB5551、RGBA5551、RGBA4444 の UNORM は、転送時に各 raw field を正規化値へ展開してから通常の blend equation を適用し、sample の commit 時に各 field を一度だけ quantize する。これらの16-bit形式に対する logic op は従来どおり encoded raw field に直接適用する。RGB565、1:5:5:5、5:5:5:1、4:4:4:4 の UINT/SINT は Vulkan の packed integer attachment がないため、同じ物理16-bit wordを virtual merger が raw integer field として保持する。各field幅で表現できる整数 export のみを受理し、blend は拒否する。

ROP3 の brush 非依存な二入力演算は、UNORM、SNORM、sRGB、整数の固定幅色形式で、blend と同時でない場合に raw encoded component bits へ適用する。sRGB source は logic op の前に sRGB encode し、destination は格納済み符号化値を使う。浮動小数点および shared-exponent/unsigned-float packed formats は対象外とし、同じ ROP3 を native path で表せない場合は virtual merger に送る。

- **予測 topology を使うゲーム内経路。** software TES mesh の列挙順は既存 generator、patch 順は入力 record 順、各 patch の境界で flush、16/32 lane host でも論理64 lane の低位から詰める。初期 EXEC=valid。reuse は patch-local FIFO14 で、同点 hit で時刻を更新しない。LS/HS の patch factor と off-chip LDS に patch identity を使い、異なる patch を同じ scalar context へ混ぜない。`READLANE` 等が値やアドレスを観測する場合も、通常の互換動作ではこのモデルの論理 lane topology を入力にする。共有メモリにアクセスするときは実アドレスの順序・同期を別途検査する。PS4 の topology 証明を要する比較では測定値と区別する。
- **Topology の組立。** index restart を instance ごと・strip/loop ごとに処理し、loop は restart 前に閉じる。adjacency 付き primitive は shader 入力 ring に隣接 corner を保存し、通常 rasterization には中央 primitive の corner だけを渡す。rectangle は axis-aligned の投影後3点から `p3=p1+p2-p0` を採用し、元 primitive の flat/provoking を共有する。clip 後も近平面を跨ぐ 3D rectangle で正しい第四点が guest shader から得られない場合は対象外。point は半開矩形、line は既存 subpixel/terminal 規則を使う。対角線の初期モデルはサンプル中心の diamond に対する有向線分の交差を fixed-point で求め、開始側を含め終端だけ last-pixel bit で選ぶ。補間は clip 前 basis を維持する。
- **Geometry と stream-out。** GS ring は stream 0–3 ごとに分け、`S_SENDMSG` の emit/cut/emitcut が選んだ stream だけの cursor を更新する。`RAST_STREAM` が指定する stream から strip primitive を組み立て、他 stream の実行状態は保持する。Renderer は選択中の stream の `VGT_GS_VERT_ITEMSIZE` と `VGT_GS_OUT_PRIM_TYPE` を使い、one-hot raster mask と stream 0–3 の point/line/triangle output を仮想 replay する。0または複数bitのmaskは複数 stream の primitive order/query attribution が未接続のため拒否する。stream-out write は PM4 の buffer base/size/stride と filled-size state を結んだ byte journal が必要で、現時点では描画 admission で拒否する。stream-out buffer writes、cursor、overflow、filled-size query は未実装のまま fail-closed とする。着手時は各 stream の primitive cursor と cut history を独立にし、strip は偶数 `ABC`、奇数 `CBD`、cut で履歴を消す。stream-out 実装後は `{base,size,stride,cursor,write-mask}` を取得し、emit 時点の値を元 primitive/order→stream→emit の順に commit する。ストライド越え、overflow、同じ byte への異種 resource alias は公開前に診断し、query は既存 query layout が結果を表せる場合だけ受理する。
- **Depth texture compare。** 1D/1D-array/2D/2D-array/3D/cube の深度スナップショットを対象とし、各 nearest/linear tap の比較結果を空間・mip filter より前に生成する。範囲外 tap は sampler border の red component を深度値として同じ比較関数に通す。gather は1D/3Dを拒否し、cube seam は既存の face remap を使う。許可する descriptor format は `Format32` FLOAT/UINT と `Format16` UNORM、identity red selection。これは GCN/host の候補モデルであり PS4 の比較順を実測した結果ではない。
- **確認例。** TES の `0,1,0,2,0` と 65 miss、異なる patch identity の同座標、65頂点目の EXEC、clip を跨ぐ GS strip と再開後 cut、MISC なしの CCDIST、異 layer の二つの attachment、line diamond の境界、stream-out cursor の範囲末端。

## 2. stage 間の同期と feedback

明示の物理割当が取得できない場合にも、初期化と参加順が証明できる draw 内の限定モデルを
[GWS 割当元の追加仕様](gpu_gws_fmask_modifier_design.md#1-graphics-gws-の割当元)で定める。

- **GWS 拡張。** まず単一 stage の [既存設計](gpu_normal_execution_design.md#gws-を使う-graphics)を使う。LS/HS は patch cohort 一覧、FS は raster records と確定 geometric/sample coverage から wave を計画する。FS で early-Z により参加者の生成自体が変わる場合、producer が consumer の GWS で待つ循環を避けるため、全参加 set を先に作れない入力は拒否。early coverage が変化しても同一 invocation の EXEC mask が変わるだけなら記録した membership を保持する。
- **stage 間の GWS。** PM4/実行状態に同じ allocation identifier と lifetime を示すデータがある場合のみ、同じ arena を使う。キーは `{virtual queue/context,allocation,draw interval}`。参加 set は依存する stage を合わせた事前計画、lease は最後の stage まで保持する。既存 scheduler に stage ordinal を足し、producer publication と consumer read の range を fence で結ぶ。先の stage の出力がなければ次段の参加 wave を作れない状態では、両段をまたぐ待機は循環として検出し transaction 不成立。明示 allocation のない shader に、異 stage の M0 が等しいだけで共有させない。現行 PM4 に allocation の供給元がない入力はこの条件で拒否し、単一 stage の通常範囲は受理する。
- **attachment feedback。** 同一 draw の attachment と SRV/VMEM が可逆な同一 physical span の場合、最初の通常モデルは primitive ordinal ごとの image epoch。primitive は開始時点の確定スナップショットを読み、shader 書き込みと late merge を同じ epoch の journal に集めて次 primitive だけに公開する。shader の明示 fence/interlock が同一 primitive 内の可視性を要求する場合、このモデルから外す。Vulkan pipeline barrier と guest effect mask の両方を検査する。2 primitive の producer/consumer、自己依存、alias 別 view、途中 abort を確認する。

## 3. Fragment、カバレッジ、深度と色

- **Quad と補間。** 左上、右上、左下、右下の順。初期 EXEC は covered、WQM は一つでも covered がある valid quad を全て有効化し restore で元の EXEC を取り戻す。helper は微分と VGPR の値を生成し、外部 store/atomic/export には `EXEC & covered & ~killed` を使う。pixel-rate は pixel identity、sample-rate は sample ID ごとに区分する。center は pixel 中心、sample は register の位置、centroid は最小 covered sample ID を採る。flat は元 provoking の値、noperspective は元画面空間 basis、perspective は元 `1/w` basis。clip の作った境界で helper の隣接 quad を合成しない。
- **部分 sample-rate。** `PS_ITER_SAMPLES=0` は pixel-rate。正の値 `k` は `2^k` 回の shader 反復と読み、sample ID を昇順の連続群に分けて各反復の coverage を絞る候補とする。Sample interpolation と point-sprite 座標は各群の先頭 sample を使う。sample coverage input は現在の群に交差した lane coverage を返し、shader sample-mask export は merge 時に実 sample の bit を検査してその sample の depth/stencil・color 更新前に適用する。replay は late merger のみなので mask で early write が残ることはない。mask 幅は exposed sample 数と一致させる。alpha-to-coverage は順序が未確定のため sample-rate と併用せず拒否する。群の割当と代表位置は PS4 未確認。
- **Polygon line と edge flag。** direct VS triangle と非tess GS TriangleStrip 出力に限定し、組み立て後の各頂点 MISC.y の正規 float 0/1 が次頂点へ向かう辺を出す候補とする。culling 無効、front/back 同一 line mode、flat/front-face 入力なし、layer/viewport 選択なし、同期なし。GS strip の flag と辺の対応は未確認として記録する。
- **Vertex kill flag。** direct VS の point、line list/strip、triangle list/strip/fan と非tess GS の point/line-strip/triangle-strip 出力に限定し、MISC.z の正規 float 1 がその頂点を参照する assembled primitive を落とす候補とする。shader 自体と既発生 side effect は実行済みのまま保持する。0/1 以外、TES、未列挙 topology、同じ MISC.z を使う layer 出力、参加 wave 数が変わる同期 draw は拒否する。極性と primitive 単位は未確認。
- **TES isoline と点・線 topology。** domain が Isoline なら出力 topology は Point または Line とし、outer factor 2 個を byte offset 0/4 から読み、inner factor は要求しない。Triangle/Quad domain は Point または Triangle CW/CCW を使い、既存の 4/6 factor 配置を保つ。TES point/line は共通の point/line rasterizer に渡し、GS が続く場合は tess topology の 1/2/3 corner 数を GS ring 入力に渡す。初期因子生成は既存 reference tessellator に従う候補で、factor buffer の PS4 stride と TES/GS の実ゲーム挙動は未確認。
- **スケジュール。** color と Z/S の順序は `{layer,pixel,sample,primitive ordinal}`。early-Z は register 設定が許し、shader が depth/stencil を export せず、discard や alpha-to-coverage で early write の結果が変化しないときのみ採用する。early test-only の場合は比較結果を起動 mask に用い、書き込みは既存 late 判定へ送る。その他は shader→kill/export mask→Z/S→color。ReZ は early test-only と late re-test の両方が register で指定された形に限定し、途中 write を許す形は別の明示 register 状態が必要。作業中の early write は scratch のみ。depth fail/pass、shader depth、sample mask と store の観測を差分で確認する。
- **D16/D24/D32/S8、alpha-to-coverage。** depth format decode と比較前の quantization を共通化し、D24 は `roundEven(clamp(z,0,1)*0xffffff)`、D16/D32 は既存の規則。stencil は独立 field で read/write mask を適用。alpha-to-coverage は現在の native export lowering に合わせ、`floor(clamp(alpha,0,1)*8*N)` の level に pixel-parity offset を加え、EQAA bit hierarchy または low contiguous bits を生成して coverage/export mask と AND する候補とする。alpha NaN は空 mask。signed zero と NaN は format の既存比較関数を通す。PS4 実測で未確認のため候補扱いを維持し、各形式の depth 0.5、stencil write mask、alpha の境界値と offset/round の全組み合わせを確認する。
- **色・logic・blend。** 既存 format-specific read/write を利用し、decode→linear blend 又は raw logic op→write mask→format encode の順。論理演算は guest の raw field、blend は linear の型 domain、dual-source は同じ target の source1 のみ。整数 target で有効 blend を指定した無効な状態は拒否する。非対応 format は raw copy として成功扱いにしない。MSAA resolve は float/UNORM/SNORM/sRGB は linear 域で全有効論理 sample を等重み平均して一回 encode、整数は既存対応の special path、対応範囲外では診断する。

## 4. EQAA の depth・metadata 拡張

raw/clear/virtual のどれが最新かの判定と readback 条件は
[FMASK の追加仕様](gpu_gws_fmask_modifier_design.md#2-fmaskcmask色の所有と圧縮処理)に従う。

color-only の既存通常設計に、depth/stencil anchor map を独立に追加する。depth も staging するが、深度の物理 slice やアドレス計算は color と共有しない。初期モデルは有効 coverage 位置から有効 depth anchor 位置（同じ register の sample 位置列の先頭 A 個）への最小二乗距離、tie は小さい anchor ID。完全 coverage 有効で同一位置なら対応する anchor に一致する。draw 間も register profile と logical identity が同じ間は map を保持する。sample 位置を変える draw は旧・新 map を同時に snapshot して再構成し、単純な modulo や古い index の読み替えを行わない。

1. coverage event を anchor へ写像し、同じ primitive で同じ anchor の Z/S を更新する複数 event は sample ID 昇順で評価する。全 event の各 pass mask を color 側に渡す。depth/stencil 参照は anchor 固有で、color の slot の再割当で変化しない。shader export の頻度は PS iteration register に従い、保存 fragment 数に合わせて起動数を変えない。
2. FMASK の color map、depth anchor の backing、各 color fragment、解決結果を同じ transaction で検査する。sample-owner map は guest に明示 field があるものだけ物理 writeback し、anchor map の推定結果は内部 state に保持する。後続 native が同じ mapping を再現できない attachment は引き続き virtual に送る。明示 metadata のない場合に、想像した bitfield を guest に書かない。
3. fast clear/圧縮は既存の renderer/cache が同じ範囲を可逆に materialize できる場合、その経路を前処理として使用し、更新範囲は既存の metadata invalidation に渡す。不可逆、未 decode、保留中の metadata は [圧縮の入力境界](gpu_fallback_input_design.md#1-圧縮-attachment-を読む必要のない描画を通す) に従う。色の slot 不足では [後続の互換ルール](gpu_remaining_graphics_cases.md#eqaa-で色の数が物理スロット数を超える場合) を適用する。
4. 固定例は coverage 座標 `(-2,0),(0,0),(2,0),(4,0)`、anchor 先頭2個で `[0,1,1,1]`、anchor 片方だけ fail、stencil 増分で順序を検出、同じ color slot で異なる depth anchor、depth 更新後の color-only draw、sample 位置変更、metadata materialize の失敗で全 byte 保持。PS4 の raw 結果との差を map と event 順の双方から特定できるようログに残す。

## 5. Renderer の開始・公開・回帰判定

validate→snapshot→plan→execute→preflight writeback→publish の順。間接引数・index・GPU 生成 descriptor は先行 writer の完了後に取得し、先行書き込みによって変化する record を CPU cache の古い値から計算しない。通常の subgroup mismatch で virtual 選択を行い、各 stage の ABI と capability が共通なら既存 draw chain を使う。独立した resource と topology を証明できる境界だけ native と virtual を混ぜる。ABI version、推定 profile、stage layout を cache key に加える。

- Predication は最初に既存 query の解決結果を参照し false なら shader、color/depth、GDS、stream-out を触らない。pipeline stats と occlusion は実際に採用した guest invocation/sample イベントから集計し transaction に含める。現行の query layout に同じ意味で公開できない種類はその query 付き draw を virtual 受理しない。描画の途中で partial query を出さない。
- `BufferCache`/`TextureCache` には同じ plan から byte と subresource dirty を通知する。GPU 完了以前に公開した range を unmap/readback に使わず、同じ timeline 上で所有を引き渡す。別 queue は semaphore と memory barrier、CPU read は必要 range の completion 待ち。限度超過、shader budget、後段不成立では前段の GDS/VMEM/color/depth/query を公開しない。スライス処理を増やす場合も order と checkpoint が保持できる境界のみ。
- 機能の実装完了は、通常 game entry の route の選択から結果書き戻しまでを通せた時点。ソース、フルビルド、SPIR-V、CPU対 Vulkan 直列／協調、GTX 1660 Ti、Wave64 ホスト、PS4 Base/Neo、タイトル回帰、性能は個別の列に記録する。初回は full build 省略の指定を維持し、検証記録で区別する。

## 残件の実装への割り当て

| 残件表の区分 | 実装単位と完了を判定する入口 |
| --- | --- |
| Wave64・命令・native admission | [実行規則 §1–2](gpu_remaining_execution_decisions.md)を virtual compile→CPU/GLSL→通常 dispatch/draw へつなぐ。ISA 台帳の行ごとの追加分類を別成果物として残す。 |
| LDS/GDS/GWS・atomics・SRT/alias | [実行規則 §3](gpu_remaining_execution_decisions.md)、本書 §2、既存 B128 対応を組み合わせて dispatch/Graphics transaction で判定する。 |
| Texture・storage image | [実行規則 §4](gpu_remaining_execution_decisions.md)の sampler/read/write を通常バインディングに接続し、後続の alias read まで確認する。 |
| Tessellation・Geometry・stage I/O | 本書 §1–2 を stage layout→planner→各 ring→次 stage の順で接続する。 |
| Fragment・EQAA・depth/color | 本書 §3–4 の quad、Z/S、color、FMASK、resolve を同一 draw snapshot/transaction で実行する。 |
| Renderer・反映・失敗時の処理 | 本書 §5 と既存 snapshot、cache、query を通常 entry にまとめ、成功時の後続 read と失敗時の不変を確認する。 |

入手した情報で個別 opcode エンコードの意味、PS4 の特権 GWS 割当、未知 metadata の可逆変換が定義できない場合は、表の該当入力を公開前に診断する。その入力を「通常経路まで実装済み」と集計するには、仕様または採用モデルとその入力の供給元を追加する。
