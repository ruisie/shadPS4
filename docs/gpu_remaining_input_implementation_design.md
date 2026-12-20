# 通常ゲーム実行の残入力を処理する実装仕様

外部圧縮、未同定命令、明示割当のない queue 間共有では、[推定を使う通常実行の仕様](gpu_inferred_game_execution_design.md) の復元候補と採用条件を追加で適用する。

基準 `89fdde7a`。[残項目一覧](gpu_remaining_design_inventory.md) の全6区分について、既存仕様で動作を選べなかった入力の処理順、データの供給元、公開条件を指定する。本書の決定は通常の PM4 入口で使う。既存仕様が扱う入力の計算方法は従来どおりとし、境界条件が重複する部分は本書を優先する。互換モデルの結果と PS4 実測値は個別に記録する。

## 1. 命令、修飾子、例外と debug

1. `frontend/decode.cpp` に bounded decoder の結果を追加する。結果は `{PC, raw words, length, family, opcode, extension, disposition}`。disposition は Known、Reserved、UnknownEncoding、Truncated。既知命令の修飾子と例外状態は `{variant, family, opcode, extension}` の表から受理条件を選ぶ。表は読み出す register/bit、lane mask、副宛先、メモリ効果、executor の種類を持ち、同じキーは一意。既知の plain 形式に未対応 SDWA/DPP が付いた場合は同じ演算器に selector 前処理・dest merge を追加できる形だけ受理する。
2. `CompileVirtualProgram` は長さを確定できた未対応命令を `UnsupportedGuestInstruction` として元 PC に残す。直接 branch は命令境界を検査する。計算 branch は有効な PC 表と照合し、境界不明の領域へ入るときに失敗する。長さ不明の領域は禁止区間として保持し、次の命令位置を仮定しない。native は到達し得る unsupported marker を見つけたら virtual へ移す。CPU/通常 GLSL/協調 GLSL は marker を実際に実行した時点で `{stage, PC, raw words, reason}` を返し、その packet の未公開 state を破棄する。predication false の packet と、到達しない marker には副作用がない。
3. Retail 初期状態は `STATUS.TRAP_EN/PRIV/TTRACE_EN=0`、`COND_DBG_SYS/USER=0`、実行中の `IN_BARRIER/HALT/TRAP=0`、`MODE.DEBUG=0`、privileged register backing なし。`STATUS.IN_TG` は論理 workgroup invocation 数が64を超える場合だけ1、`WAVE_PRIO` は現 wave の `S_SETPRIO` 値。公開 ISA でこれらを読む分岐や `S_GETREG_B32` は通常の scalar 条件評価に載せる。trap handler がない通常 profile では `S_TRAP` は NOP、thread trace が無効な通常 profile では `S_TTRACEDATA` も NOP とし、S_TRAP の ID 0 と予約上位 bits は拒否する。debug backing の読み書き、trap handler への遷移、REGRD/FED は、対象 register と遷移先が定義された profile が供給されるときだけ実行する。未供給でその命令を実行した場合は `UnsupportedGuestState`。既知 FP 例外は既存 FP 候補実装で結果と例外フラグを同じ instruction commit に含め、読み取り可能な例外 bit を構成できない入力は同じ状態エラーを返す。
4. format と結果の分かった追加エンコードは既存の lowering に接続し、互換行の追加時に命令長、入力、mask、副宛先、例外・メモリ効果を監査 CSV と照合する。未知 opcode の新しい動作は opcode 番号や周辺の命令だけから選ばない。受け入れ例は「分岐で回避した未知命令」「同じブロックへ計算分岐して停止」「reserved と truncated の区別」「後続 PC を誤って復号しない」の4件。

## 2. GWS の物理割当、GDS と可視性

通常の優先順は明示割当、PM4 の一意な signal/wait による共有、queue-local とする。[Graphics 同期の実装仕様](gpu_graphics_sync_implementation_design.md) の queue generation と lease を共通に使う。

- 物理 profile の入力は `{context_epoch, vmid, queue_mapping_generation, allocation_id, begin_sequence, end_sequence, gds_base_bytes, gds_size_bytes, gws_base, gws_count, optional_initial_entries}`。Linux GFX7 の register fields を既存の [GFX7 仕様](gpu_remaining_execution_cases.md#公開-gfx7-資料から復元できる割当) で読む。割当元は同じ VMID と対応づけられた特権 PM4/capture のみ。register 部分更新は epoch 内の shadow に蓄え、実行境界で一貫する組を確定する。count=0 は解除、範囲・予約 bit・世代が不正なら旧 assignment を保持してエラー。重複 range は同じ allocation identity が明示される場合に共有する。初期 entry が無ければ Uninitialized。下位 backend は別名キーを registry 内の同一 slot に解決する。
- 情報の無い通常起動では queue-local の ID から開始する。既存の PM4 同期が一意な writer と INIT を示した時点で共有できる。producer の初期化も対応する PM4 同期も観測できない別 queue の待機は、当該 queue で正常進行できる間は継続し、未初期化・全参加者停滞の既存失敗条件で終了する。待機を理由に別 queue の同じ数字の ID へ結合しない。診断には参照 queue、ID、世代、最後の INIT/signal があればその sequence を含める。
- 同じ GDS word に独立 queue が到達した場合は、既存 Vulkan scheduler が実際に確定した packet 提出順に排他し、各 packet 内は前仕様の ordered wave 順とする。guest PM4 fence で順序が定まっているときはその依存を先に解決する。比較用の物理 profile では明示された到達順を入力に使える。queue ID の大小を PS4 の勝者の規則にしない。
- GLC/SLC と CPU visibility は資源を単位に決める。Vulkan backing は既存の buffer/image barrier、別 queue は対応 semaphore と acquire/release、CPU から読める range は `BufferCache`/texture readback と完了待ち。Vulkan が非 coherent な mapped memory は invalidate/flush する。要求 scope に対し同じ byte を指す同期可能な backing を用意できないときは、range と必要 scope を付けて `UnsupportedVisibility`。排他とメモリを一緒に preflight し、待ち中に registry や cache ロックを保持しない。

## 3. Texture と storage image の表現変換

`VirtualStorageImage` と TextureCache が同じ `{physical allocation, mapping generation, byte footprint, aspect, mip, layer, sample layout}` を照合する。書き込みと同時に別フォーマットから読む可能性があるときは raw byte を正本にする。両 view の encode/decode があり、書いた component を byte mask に変換でき、blend/atomic の数値型も満たす形は、旧 byte を一度読み、mask 内だけ書いて各 view を更新する。整数と float の reinterpret は byte の再解釈を行う。値の数値変換を介さない。狭い format への store は書き込み対象以外の byte を保持する。

ソフトウェア codec が欠ける場合は native の raw/typed view が完全な同一 footprint、順序、読み書きを提供できるか確認する。write-only で対象範囲の全 byte を新値から構成できる場合は旧値取得を省略する。いずれも満たせない read/部分書き込みは `UnsupportedImageCodec`、不可逆の重複 view は `UnsupportedImageAlias` とする。失敗した view の一部だけを upload しない。確認値は overlapping mip/layer の部分書き込み、view を切り替えた再読、非重複 layer の不変。

## 4. RectList、edge と GS 出力

`fragment_clip_replay.h::SetupScreenRectangle` は画面空間の角選択、plane clipping、raster setup に分ける。候補は [既存の screen-space 仕様](gpu_remaining_graphics_cases.md#近平面または-user-clip-plane-をまたぐ-rectlist) とし、元の W が正負にまたがる入力も `1/W > 0` の領域を描画する。

1. 3 頂点の `{position, clip_distances, cull_distances}` を float から double へ変換し、`(x,y,z,w)` を全入力共通の最大絶対値で正規化してから NDC を求める。有限かつ非ゼロの W が必要。6 通りの A/B/C（A が共有角、B が同じ y の x 方向、C が同じ x の y 方向）から、非ゼロの二辺が成立し、`abs(By-Ay)+abs(Cx-Ax)` が最小の組を選ぶ。同点は元 index 順。scale が 0 または xy の有効な組を作れなければ empty。軸の一致は float 入力の丸めを許す相対 tolerance で判定する。
2. 第四点 `D=B+C-A` を NDC position、`1/W`、clip/cull distance を `W` で割った値、basis に適用する。順序は A-B-D-C。basis は3元頂点の画面 barycentric 係数。非有限値は `InvalidInput`、元 W=0 は `UnverifiedTopology`。cull は第四点を含む四隅全てが同じ enabled cull plane の外にある場合だけ empty にする。候補 polygon を NDC x/y、near/far、`1/W>=0`、user plane、clip distance で切る。plane 交差は screen space の線形補間で求める。3点未満なら empty とし、`1/W=0` 上の sample は描画から除く。
3. flat は元の provoking vertex、linear は生成点 basis の screen barycentric 補間、perspective はその重みを元の `W` で割って正規化する。z は NDC screen-affine 値を viewport 変換する。clip polygon を fan 分割し、内部辺と生成 clip 辺に top-left coverage を使い、全 fan piece は同じ primitive/subprimitive identity を保つ。各 sample は perspective denominator が正のときだけ残す。同一 sample は同一 primitive の中で最大1イベント。確認入力は片方の角だけ W が負、W=0 で clip される角、近平面を跨ぐ第四角、user plane の切断、全て背面、元の W=1。
4. GS cut は stream ごとに emit/cut の時点で履歴を捨てる。edge flag はその頂点から出る元 primitive の辺に付け、polygon line の coverage に使用する。三角形化の内部辺には edge を立てず、clip により新しくできた外周は表示側に含める。fill の coverage と face/cull は edge flag で変更しない。GS cut と edge が同じ raw bit に割り当てられる入力は register で出力 intent が一意なら片方へ振る。両方有効で bit の意味が区別できない入力は `UnsupportedStageOutput`。実機 packing が外部結果に影響する命令では、通常 replay の primitive/patch/cohort 順を使い、物理順入力があるときは置換できる。

## 5. FMASK、圧縮、fragment 順序

### FMASK の in-place 展開と旧値取得

1. `Rasterizer::FilterDraw` の FmaskDecompress は専用 `TryMaterializeFmask` へ渡す。MRT0 を展開対象にし、MRT1 は depth/sample count が合う場合でも resolve の起動根拠にしない。resolve は既存の Resolve command mode から実行する。base layer と slice count、plane の tiling、pitch、format、coverage/fragment 数、metadata/色の address と mapping generation を確認する。
2. TextureCache の block entry は `{generation, Canonical | KnownClear | RawReadable | Opaque, color_source, fmask_code, cmask_code}`。emulator producer は最初の clear/draw から logical samples と physical slot map を保持し、同じ generation の renderer/copy/resolve が利用する。完全な clear、全 sample の完全上書き、同型 full-block copy は旧 Opaque を置換できる。depth/blend/部分 sample・component の書き込みでまだ使う lane は旧値が必要。旧 generation の復元は同じ世代の完全な色/map snapshot が cache に残る条件で使用できる。draw や dispatch のゲスト副作用を再実行して復元しない。
3. Opaque は guest variant、block class、tiling、CMASK/FMASK/HTILE code、圧縮色 payload、clear words を codec へ渡す。codec 選択は明示の `{variant, tiling, format, coverage, fragments, metadata class}` キー。返り値は `{slot colors, map, defined mask}` または DecodeUnavailable/InvalidBlock。codec が返した slot 数と map を検証し、未定義値を読む consumer は停止する。既存 Vulkan Image を代替にする条件は同世代の全 sample と FMASK 対応を保持している場合に限る。sample 0 の複製や Vulkan resolve で FMASK を推定しない。
4. 展開成功時は in-place の色、FMASK、CMASK と必要な cache state を一つの preflight/writeback plan にする。shader の FMASK read は展開後の生成済み map、resolve は coverage 頻度、raw CPU/DMA read は生成済み raw bytes を参照する。部分 DMA/CPU 更新は対象 block の metadata を無効化する。codec がなく旧値を必要とする block は `NeedsColorMetadataDecode` としてその command の変更を破棄し、元 bytes と cache generation を保持する。確認ケースは空の MRT1 の展開、後続 FMASK read→resolve、旧値不要の全上書き、Opaque が一つ混ざる場合の一括 rollback。

### Fragment feedback、early/retest、query

- 既知の interlock trigger は既存の [同一 primitive 排他設計](gpu_remaining_graphics_cases.md#同一プリミティブ内の-feedback-と排他区間) で `{image subresource, sample, begin PC, end PC}` を組む。明示 fetch で順序指定のない入力は primitive 開始時点の前世代を読む。未同定 trigger は decoder/PM4 state に unsupported marker を置き、その状態を使った実行を `UnsupportedFragmentOrdering` にする。通常 load に架空のロックを追加しない。
- early/retest の4モードは既存表に従う。早期書き込みと shader Z/S export が同時に立つ組の互換モデルは、export ありなら early は保守的な観測だけ、最後の committed Z/S は export 値で一度だけ更新。明示早期書き込みで export が無い場合は early の commit を採用し、後段 kill でも取り消さない。hier fail/noop 時の shader 可否は既存ビットで保持し、色と occlusion には実際に採用された sample を反映する。early と late で stencil op を重複適用しない。
- `vk_rasterizer.cpp` の公開 plan に query event を加える。通常モデルで occlusion は最終採用 sample、pipeline stats は実際の stage invocation/primitive event、stream-out は保存成功数と要求数を分け、timestamp は既存 PM4 timeline の取得値を使う。guest の query 型を既存 layout へ写せるもののみ結果を出す。型は判明していて layout/意味が揃わない場合は、同じ resource 結果を出せる native 経路があればそちらへ委譲し、無ければ `UnsupportedQuery`。ゼロ件を成功値として predicate に使わない。

## 6. 通常入口、公開、受け入れ

`Draw/DrawIndirect/Dispatch*/FilterDraw` の結果は `Executed / Empty / Unsupported / Invalid / ExecutionFailed` と理由を保持する。既存 native と virtual の事前判定を通してから一方を実行する。retry は副作用がまだ private にある時点だけ。range/alias/世代と query destination を検査し、staging を確保してから更新を記録する。guest byte・cache・attachment・query・GWS の更新は同じ成功点で公開する。命令不明、圧縮復号不可、物理割当不在を判別できる記録を提供し、ログに shader/stage/PC または resource/queue 世代を付ける。

残仕様の実装単位は (1) bounded decode と診断、(2) queue/物理 root と可視性、(3) byte view と FMASK materialization、(4) RectList/edge、(5) fragment/query、(6) PM4 通常入口での全経路確認。各単位は本書と既存文書にある再現入力で CPU の結果と通常・協調 Vulkan の結果を比較する。静的チェック、ビルド、SPIR-V 検証、GTX 1660 Ti、PS4、実ゲームは別々に記録する。

この仕様で既知の残入力に対する通常経路の選択は決まる。外部製 Opaque block の実 codec、未同定 opcode、観測情報のない物理共有を PS4 と同様に成功させるには、この仕様の入力口へ対応する codec・命令の意味・割当情報を供給する必要がある。各入力に対する明示的な失敗処理は実装対象であり、その入力でゲームが正常実行できたという完了条件には数えない。
