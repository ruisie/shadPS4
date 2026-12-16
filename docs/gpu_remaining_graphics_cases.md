# Graphics の残ケースの実装設計

基準 `95621078`。通常 draw の [開始・公開順](gpu_draw_dispatch_integration_design.md) と [Graphics の規則](gpu_remaining_graphics_decisions.md) を使用する。本書のモデルを、該当する入力で virtual Graphics が選ばれた場合に通常起動から使う。

## EQAA で色の数が物理スロット数を超える場合

色の物理表現と、シェーダーおよび resolve が参照する論理サンプルを分ける。従来の `EqaaFrame` の map/slot 転送は、表現可能な pixel に保持する。表現不能になった pixel だけ、`EqaaPixel` の内部状態を coverage ID 順の raw color 配列と defined mask に切り替える。深度とステンシルは従来の anchor map のまま維持する。値の近い色への置換は行わない。

1. `ReplayEqaa` は元の map を論理 sample に展開して、既存の merger で一つの primitive の更新を適用する。live sample の raw color を同値クラスに分け、クラス数が枠内なら既存の最小空き slot 割当を使う。枠を超えた場合、全クラスを保持する。初期の storage は sparse pixel index と sample 配列を cache の添付画像キー・世代に結び付け、draw scratch 開始時に必要な領域を予約する。失敗時は元の frame を保持する。
2. 後続の virtual color load、blend、copy、resolve は `coverage_sample` で論理配列にアクセスし、旧 raw map の slot へ巻き戻らない。既存 format と色空間で値を解釈し、resolve は defined で選択された論理 sample を集計する。全 clear や後続 blend でクラス数が枠内に戻った時点で通常 map へ戻し、既知形式の raw metadata を生成する。
3. shader の FMASK image load、raw DMA、CPU map/unmap、native attachment は物理表現の観測として扱う。raw が必要な pixel が物理枠内に戻っていれば、従来の export を使う。枠を超えた状態を読む場合、同じ論理色と raw map を同時に満たす符号化は存在しない。PS4 の退避・再割当または色の喪失ルールが必要。この観測を受ける物理実装の残件とする。renderer の adapter は logical load と raw FMASK の問い合わせを別 op として扱う。
4. 最初の producer が物理表現を保持できなくなるとき、TextureCache 管理下で consumer が virtual resolve/attachment/load に限定されることを確認してから内部状態を公開する。後から物理表現を要求し得る公開 raw 範囲では、書き戻せることを producer 側の publish 条件にする。consumer の変更・画像 alias は世代の同期を要求する。

期待値は 4 coverage/2 slots、開始 map `[0,1,1,0]` と slots `[10,20]` で sample 1 のみ 30 にするケース。論理配列は `[10,30,20,10]`、resolve の線形平均は `17.5`。後続で sample 2 を30にすると二つのクラスに戻り、map `[0,1,1,0]` と slots `[10,30]` を materialize できる。同じテストで depth anchor を共有する二サンプルと、物理 raw read の失敗条件を確認する。

## レガシー圧縮を実際のゲームで回避できる範囲

CPU/GPU による範囲書き込みを `TextureCache` の世代境界とする。エミュレータ自身の clear・draw が産出する allocation では、raw の圧縮メタデータが必要な場合でも、既知の expanded code と展開済み backing を出力できる profile なら、その組を初回から正本とする。host Vulkan ドライバ内部の圧縮は host image の実装詳細なので、guest の CMASK へ転記しない。

1. `FmaskDecompress` の入力解決は `Canonical → KnownClear → RawReadable → Opaque` の順で、各々の有効性を generation で確認する。既知の clear/expanded code と raw 映像の両方が存在する block は code で選んだ方だけを読む。書き出しは [CMASK のアドレスと bit 配置](gpu_fallback_input_design.md#レガシー-cmask-のアドレス計算) を使い、color/FMASK/CMASK の更新を同じ writeback plan に載せる。
2. 第三者が作った圧縮 raw allocation を読み込む場合、`Opaque` source の元 byte を保存する。GPU による任意の raw store、DMA コピー、CPU write で一部が変わった場合、重複する block の `Canonical` を無効化する。コピー元にも正本がある場合は、同じ layout と block 境界を持つ完全な block をコピーする場合だけ logical state を複製できる。部分重なりは copy の byte を保存し、次の参照で必要な state を再 acquire する。
3. 真の `Opaque` source が出力に必要な場合の software decoder は `{guest variant, block class, tiling profile, tile raw payload, CMASK code, clear words}` を入力にし、`{physical colors, per-pixel map, undefined mask}` を返す。decode 済みの全 field があれば既知 expanded へ encode し直せる。元の圧縮 bit pattern をそのまま返す読み出しには raw payload を使用する。少なくとも constant clear・raw expanded・圧縮差分を区別する profile が要る。同梱 Mesa の `ac_descriptors.h` は中間の non-TC 圧縮を proprietary と記し、`CB_FMASK_DECOMPRESS` でハードウェアに処理させる。入力と展開結果の組がない圧縮 block に、固定色や別形式の decoder を割り当てない。

受け入れ例は native/virtual の producer が生成した block を次 draw の blend、shader load、resolve で読むケース、同じ範囲の CPU 書き込み後に古い map が読めないケース、展開済みの輸入 block と本当に圧縮された輸入 block の混在。旧色情報の必要な最後のケースは圧縮 block の復号規則が残る。

## 近平面または user clip plane をまたぐ RectList

`fragment_clip_replay.h::SetupScreenRectangle` を、矩形の決定、平面での切り取り、coverage 生成に分ける。元3頂点の float と ID を保存する。NDC で同じ x・y を別々の頂点と共有する角を A、同じ y の角を B、同じ x の角を C とし、D の位置を `(Bx,Cy)` とする。順序は A-B-D-C。既存の可視・`W=1` の矩形は従来の half-open box をそのまま使う。

1. 元の `W>0` と有限投影を検証する。矩形の coverage 用座標は、viewport 変換後に既存 subpixel rounding を使う。補間用には丸め前の元3頂点と元の `1/W` を持つ。第四点のために `W=1` を置いたり、透視補正の基準を変更したりしない。
2. `z_ndc=z/W`、各 clip/user plane の符号付き値 `d/W`、`1/W` は、元の投影3点を使う画面空間のアフィン式として評価する。D では各式が `f(B)+f(C)-f(A)`。スカラ clip distance は shader の raw export を W で割り、ユーザー平面は元の clip position に行列を適用してから割る。近平面は `z_ndc>=0` または `>=-1`、遠平面は `<=1`。view の x/y 境界と user plane も同じ座標系に正規化する。cull distance は第四点を含む元矩形全体で判断する。
3. 各 half-plane で凸四角形を Sutherland–Hodgman clip する。D で `1/W<=0` なら `1/W=0` も切断面として追加し、サンプルが厳密に `1/W>0` の側にあるときだけ採用する。境界頂点の `t=d0/(d0-d1)` は screen space で求め、境界そのものでは W を再構成しない。四角形の元の外辺は従来の half-open coverage、生成された clip 辺は既存 raster の top-left 規則で扱う。分割が必要な場合に内部対角線を二重 coverage にしない。空 polygon は正常なゼロ coverage、無効な元投影は失敗。fragment の flat は元の provoking corner、linear は元3点への画面 barycentric、perspective はその重み×元 `1/W` を再正規化する。helper の補間分母がゼロの場合は既存の未定義値扱いを使う。新頂点や分割数で shader invocation identity を変更しない。
4. 固定入力は NDC 角 `(0,0),(2,0),(0,2)` を矩形単位で扱い、手前の境界を `x+y>=1` と置く。右上側の第四点 `(2,2)` は残り、切断端は `(1,0),(0,1)`。clip 前の深度や varying を適用した期待値、非一様 W、反転 viewport、片側だけに当たる sample を確認する。実際の NDC frustum と独立に plane clipping を試験し、統合 fixture は clip volume 内にスケールする。元入力が W=0 または背面にあり、finite projected rectangle を一意に復元できない場合の組立は別のゲスト規則が必要。

## 同一プリミティブ内の feedback と排他区間

前プリミティブの color epoch を読む既存方式を通常の非同期 texture read に使用する。同一プリミティブ内で明示的な read-after-write 順がある場合は、shader のアクセス範囲と同期区間を stage lowering で record にする。同期の意味は PS4 opcode/状態で決まるものだけを `ReadLatest` として分類する。unordered の競合は renderer 側で架空の barrier を追加して解決しない。

- `DrawSynchronizedBatch` の checkpoint と既存 texture read trace/write footprint を使う。lock のキーは `{physical image, aspect, mip, layer, texel, sample}`。pixel-rate は該当 sample set、sample-rate は選択 sample。alias view は同じキーへ正規化する。異なる texel への image atomic は別資源として依存を判定する。shader が lock 内で別キーを読むなら preflight で範囲を列挙する。区間内で初めて求まる別キーは動的依存として scheduler に渡し、原子的アクセス以外を暗黙に保護しない。
- 同一キーの順番は `{draw record, primitive ordinal, fragment/sample ordinal, logical wave, lane}`。同一 sample への先行アクセスが区間を終了してから次へ grant する。実行は wave の PC、元 EXEC、待機する lane mask、区間の開始・終了 PC を checkpoint に保持する。grant された lane だけ区間を進める。helper、inactive lane は lock と外部副作用を取得しない。区間中の quad/cross-lane 操作が待機 lane の値に依存する場合は、既存の実行前 snapshot で結果を固定できるときだけ分割できる。固定できない wave は一体の待機として依存グラフに登録する。
- 区間で最後の write を journal に追加後、次 participant の `ReadLatest` へ公開して release。late merger はその sample の順序イベントの末尾に追加する。renderer の guest 向け publish は通常の draw commit 時。循環待ちは途中の結果を publish せず診断する。別キーへ順序を強制したことで起きる循環を避けるため、順序付けは重複するキーだけ。複数キーを一括取得する場合は依存する全先行イベントが退役してから取得し、一部のキーを確保したまま残りを待たない。
- 受け入れ値は初期値7、同一 sample の lane 0 が +2、lane 32 が +4 の順で、読んだ値 `[7,9]`、結果13。異なる sample ならそれぞれ7を読み、共通メモリで競合しない。未計装の opcode/PM4 状態が要求する同期の範囲は、既知の同期モデルに分類できる入力資料が残る。循環・cross-lane 読み・helper 抑止・後段失敗を別 fixture にする。

## ReZ、early 判定と shader 副作用

現在の `ExecuteVirtualGraphics` は LateZ 以外の `DepthShaderControl::z_order` を拒否する。virtual merger へ `hier_result`, `shader_exec`, `final_zs` を別に渡す。既存の `DepthControl` の compare、stencil の front/back、depth bounds、read-only、depth-fail color 指定を最後の `final_zs` で消費する。最初の通常モデルでは early test は scratch を見るだけで更新しない。`depth_before_shader` が明示先行更新を要求する形は以下の early-write 手順を採用する。

| `ZOrder` | スケジューリング |
| --- | --- |
| `LateZ` | Shader→export/kill→最終 Z/S→color。 |
| `EarlyZLateZ` | 入力 depth で保守的な early reject を計算し、reject 以外または `exec_on_hier_fail` の対象を起動。確定した一回の Z/S 更新は late。 |
| `ReZ` | Shader を先に起動し、出力 depth（export がなければ入力 depth）で再判定する。shader の結果で採用 sample を作り一回だけ更新。 |
| `EarlyZReZ` | 入力 depth の保守的な early reject、shader、出力 depth の再判定の順。二回の比較が両方通っても stencil pass を二重に適用しない。 |

early reject を shader の実行マスクに使うのは、conservative export の関係および compare direction から後で合格できないことを証明できる場合。入力と出力の関係が `Any` で depth export がある、compare が `Equal`/`NotEqual`、または stencil export により判定が変化する場合は `undetermined` として shader を実行し late/retest へ進める。`exec_on_hier_fail` は early reject が確定した lane の shader 側副作用を残し、最終描画結果は別に判定。`exec_on_noop` は attachment write がない場合にも covered invocation を起動する。explicit `depth_before_shader` は入力 depth で行う一回の Z/S test と許可された更新を scratch に記録してから FS を実行し、後段で同じ stencil/depth を更新しない。この手順と shader depth/stencil export が同時に要求される形の優先は、PS4 の観測を要する組として扱う。

例は入力 z=.7、既存 z=.5、LESS、shader 出力 z=.3。`EarlyZReZ+Any` の early は未確定、shader→結果 .3。conservative GreaterThanZ の場合は .7 以上しか出せないので reject、`exec_on_hier_fail` が有効なら buffer store だけを残す。early-write の記録で、kill 後にも scratch 側の先行 Z/S 更新が残るケースと late の場合に残らないケースを別 fixture にする。override bits、hierarchical pass の実機 granularity、矛盾する export/early-write の PS4 優先規則は未確定。
