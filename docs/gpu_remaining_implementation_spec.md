# GPU・シェーダー再設計の残項目実装仕様

基準リビジョンは `8b215fe2015ce89a5a221a042de81828ec93e6e9`。対象は PS4 の
Compute、VS、LS/HS/TES、GS/copy shader、FS と、subgroup 32 の Vulkan ホスト。
[全体設計](gpu_shader_architecture_redesign.md)、
[SSA・実行系](gpu_shader_detailed_design.md)、
[既存の詳細設計](gpu_remaining_detailed_design.md)、
[Graphics Wave64](gpu_graphics_wave64_design.md)、
[Fragment](gpu_virtual_fragment_renderer_design.md)を前提とし、ここでは残項目の
入力・状態・出力・失敗条件と、PS4 で追加観測する項目を定める。

変更箇所、データ配置、処理順、固定入力と期待値は
[命令・Wave64・メモリ・テクスチャ](gpu_execution_implementation_details.md) と
[Graphics・Fragment・Renderer](gpu_graphics_implementation_details.md) に記載する。
公開 ISA で確定した規則、現行コードとの差、PS4 採取が必要な入力は
[ゲスト意味論の確定と残る実機入力](gpu_guest_semantics_resolution.md) に記載する。
未確認の規則を実装と試験に進める際の初期値・差し替え点・隔離方法は
[残項目の候補実行設計](gpu_candidate_execution_design.md) を使用する。
通常の draw/dispatch に採用するモデルと受理条件は、後続の
[残項目の通常ゲーム実行設計](gpu_normal_execution_design.md)で指定する。
実装に渡す最終の選択は [命令・メモリ・画像の規則](gpu_remaining_execution_decisions.md) と
[Graphics と Renderer の規則](gpu_remaining_graphics_decisions.md) に記載する。
両文書で通常の互換経路に採用を明記した入力は、以下の旧検証専用条件に優先する。
通常 draw 内の GWS 共有、FMASK の権威と書き戻し、修飾子の operand/ABI は
[GWS・FMASK・命令修飾子の実装仕様](gpu_gws_fmask_modifier_design.md) を参照する。
直接・間接の PM4 入口、経路の選択と、GWS・添付面・メモリの公開順は
[通常 draw・dispatch への統合設計](gpu_draw_dispatch_integration_design.md) を使用する。
追加ケースは [Graphics の残ケース](gpu_remaining_graphics_cases.md) と
[実行の残ケース](gpu_remaining_execution_cases.md) を使用する。全区分の実装先と
未確定の入力は [設計・実装・検証の対応表](gpu_remaining_design_inventory.md) に記載する。

## 1. 共通の実行と経路選択

- 既存のデコーダから命令とゲスト PC を受け、native の型付き SSA と virtual の命令列で
  同一の入力制約を使う。命令名が同じでも、エンコード・ステージ・修飾・アドレス形式を
  別に判定する。デコード後に欠損した意味を、後段のオペコード名から復元しない。
- 選択順は、ゲストと一致する条件を満たす native、同条件を満たす Vulkan virtual、
  同条件を満たす CPU 実行。CPU 実行も同じ状態と観測条件を要求する。
  どの経路も条件を満たさなければ、最初の不成立理由を命令 PC または draw/dispatch
  とステージに結び付けて報告する。native SPIR-V パイプライン生成失敗時の再選択は
  ゲストへの書き込み前だけ許す。
- ABI は既存の `virtual_wave_gpu_abi.h` に集約する。低・高 dword の順序、予約ビット、
  スライス長、定義済みマスク、終了・停止・待機の区別を CPU、GLSL、直列・cooperative
  の各経路で揃える。バイナリ表現または意味が変わる場合はバージョンを上げる。
- 既存の [GCN 台帳](gpu_gcn_opcode_audit.csv)、
  [IR 台帳](gpu_ir_opcode_audit.csv)、
  [IR 操作一覧](gpu_ir_operation_contracts.csv)を全件の入口にする。各宣言のエンコードを
  「条件付き対応」「既存経路に接続」「ゲスト資料待ち」「予約・対象外」に分類し、
  対応扱いには経路、制約、反例テストを付ける。明示 case 数はこの分類の完了率に使わない。

## 2. Wave64 とシェーダー命令

**論理レーンと同期。** `virtual_wave_executor.h`、`virtual_workgroup_executor.h`、
`virtual_wave_reference.comp` の既存 Wave64 を維持する。valid、EXEC、VCC と
その定義済み状態、FS の coverage/helper/export を別々に保存する。スカラ命令は
ゲスト wave ごとに一回。ベクタ命令は命令固有のマスクで更新し、非書き込み先を保存する。
ballot は両半波を合成する。shuffle、DPP、quad、READLANE は命令実行前の値から集める。
WRITELANE など EXEC 例外は個別に判定する。cooperative の staging と公開の間には
全参加ホスト invocation の一様な workgroup barrier を置く。ホスト subgroup の vote
だけで上位 32 レーンが見えないケースは、既存の共有メモリ経路で処理する。

ゲスト barrier は PC と動的世代を保存し、ステージで定義された生存参加者が同じ世代に
到達した場合にだけ解放する。メモリ公開は LDS/GDS/VMEM の操作別スコープで行う。
workgroup をまたぐ待機は既存 checkpoint と有限 dispatch を使う。未到着、停止、
残予算と進行不能は区別する。段階的に処理してもゲストの参加順が変わるプログラムは
該当する順序条件が確認されるまで受理しない。試験は lane 0/31/32/63、部分波、
空 EXEC、別世代、待機中の終了、異なる workgroup を含める。

| 対象 | 実装仕様 | 判定・試験 |
| --- | --- | --- |
| MOVREL、動的 SGPR、相対 VGPR | 既存 virtual 実装を起点とし、命令ごとの基数・M0 のビット・範囲、scalar/特殊レジスタ境界を検証してから読み書きする。ソースと実効添字は書き込み前に確定する。 | 範囲外の扱いは ISA または PS4 観測で確定したものだけ許可。自己エイリアス、境界、未定義 M0、空 EXEC を含める。 |
| SDWA、DPP、整数の残り | 既存の修飾器を再利用し、許可表をソース選択、符号拡張、宛先の preserve/zero/sign、row/bank mask、境界、EXEC で分ける。算術とレーン取得を別段階にし、carry、比較 VCC、CMPX と複合した場合も元の状態から計算する。 | 未登録の組み合わせを拒否。行またぎ、lane 31/32、無効ソース、宛先エイリアス、VCC 未定義、64-bit ペア境界を比較する。 |
| saveexec と制御 | 更新前 EXEC とソースを確保し、旧値の戻り先、新 EXEC、SCC を命令ごとに確定する。fork/join、halt、vskip、MODE は既存の wave state を使う。 | EXEC/VCC と戻り先の重なり、SCC、空 EXEC、halt 時の PC、checkpoint 再開を比較する。 |
| DIV_SCALE / FMAS / FIXUP | 現行 native の除外を維持。virtual の対応範囲を個別に明示。SCALE のマスクは明示 SDST に書き、FMAS は命令前の VCC、FIXUP は元の分子・分母と候補値を受け取る。 | 正規値だけの証明なしに native を広げない。0、±0、±∞、qNaN/sNaN、非正規、指数境界、VCC 0/1 と未定義の独立ベクトルを取る。入力の引数順・NaN 優先順位・スケーリング閾値は ISA と PS4 で照合する。 |
| FP16/64、packed byte | typed SSA の幅を保ち、MODE の丸め・denorm と修飾の適用順を共有する。FP64 sqrt は `FPSqrt64` の生成 SPIR-V と対象能力を調べ、RCP/RSQ、TRIG_PREOP は既存 virtual の入力範囲を基準にする。packed byte は byte 選択、整数和、変換、加算の丸め位置を分ける。 | sqrt の −∞、−0、非正規、丸め境界、TRIG の区間・符号、packed byte の丸め差を独立参照と比較。同値を示せない native 条件は virtual または拒否へ。 |
| SENDMSGHALT、SETKILL、CLREXCP | メッセージの効果と停止を順に扱う。SETKILL は wave の状態変更点と FS の export/coverage への効果を別に追う。CLREXCP は exception 状態の観測経路と対で分類する。 | 未対応のメッセージを送信済み扱いにしない。discard で置換する場合は後続命令、副作用、状態読出しまで同値を証明。exception を観測できる場合は no-op 禁止。 |
| 特権・デバッグ・プロファイル命令 | 各 opcode を許可レベル、PS4 の実行モード、状態の観測経路で分類する。デバッグ・RFE・FED 等は実行可能な根拠が得られるまで明示拒否。 | 予約エンコード、権限違反、有効なコードからの到達例を区別。プロファイル命令の no-op は観測可能なゲスト効果の有無を個別に判定する。 |

## 3. メモリ、LDS、GDS、GWS

- **B64/B128 条件交換。** B128 は実デコーダ・virtual compiler・CPU・GLSL にコードがある。
  `GdsAccess64` の wide/128/conditional extension と LDS 側の extension を ABI の
  正本とする。実命令語から data0/data1 の VGPR 並び、旧 4 dword、16-byte alignment、
  GDS ownership、全対象レーンの事前検査を照合する。B128 は置換値の bit31 が立つ
  dword を各々選んで一つの操作内で更新し、戻り値は当該レーンの操作直前の 4 dword。
  入力と戻り先の重なりでも書き込み前の値を使う。
  独立アドレス、同一アドレスの lane 31/32、比較不一致、未定義の最終 dword、範囲末端、
  バリア前後とロールバックを双方の Vulkan モードで検査する。同一アドレスの戻り値が
  arbitration 順に依存する場合、厳密経路は順序が確認されるまで拒否する。
- **64-bit とその他 atomic。** 操作幅、アラインメント、scope、更新と戻り値の順、
  overflow、float compare の NaN/denorm、GLC を opcode とメモリ種別ごとに記録する。
  native では対応する Vulkan 単一 atomic か、同値な CAS のみを許可する。virtual で
  分割された語は排他的な一つの操作内で検査・更新・公開する。グループをまたぐ合算は
  同一幅・同一フィールドで戻り値なしの既存 reduction 判定を使う。画像、buffer、LDS、
  GDS をまたいで同じ証明を流用する場合は物理フィールドが一致することを検証する。
- **DS_APPEND/CONSUME。** 既存の GDS wave-counter を維持する。M0.base と offset、
  EXEC と実際の副作用マスク、lane ごとの予約番号、他 wave との順序を別々に照合する。
  途中の値や戻り値が観測される競合を、最終加算値の可換性で受理しない。
- **DS_ORDERED_COUNT。** 既存 `GdsWaveCounter` から分離する。デコーダはゲストの
  raw offset、GDS ビット、アドレス・データ・戻り先と M0 を保つ。実装の独立した状態は
  GDS の一般メモリの snapshot と区別して、確定した ordered-count 名前空間ごとに
  管理する。候補の scheduler は wave identity、pending request、所有者と解放条件、
  旧値を保持する。待機中は PC/レジスタを据え置き、許可された要求だけ一度更新する。
  更新と解放がゲストから同一イベントに見える場合は一緒に公開する。実装時は既存
  checkpoint と GDS/GWS の private backing を再利用し、状態の寿命、所有範囲、
  共有する GDS/GS レジスタの写像が確定した段階で必要な ABI を割り当てる。
  同梱 Mesa の `ds_ordered_count_offsets` と LLVM 側の lock/unlock 例は GFX10+
  または GFX11。ここから PS4 のビット配置や first-active-lane 規則は導けない。
  Sea Islands 資料と PS4 の命令列で、全 offset ビット、M0 と ID の供給元、
  counter 選択・更新値・戻り値、release/done の各組み合わせ、競合、wrap、空 EXEC、
  次 draw/dispatch への残存を確認する。GS レジスタ操作は PS4 での有効性を別に調べる。
  確定までは既存の明示拒否を維持する。
- **GWS / off-chip LDS。** GWS は参加 wave と割当範囲を事前に列挙し、既存 allocator
  の lease を checkpoint から完了まで保持する。PS4 の割当・持続性、同期範囲が不明な
  Graphics GWS は拒否。off-chip LDS は patch/cohort ごとのベース、stride、寿命を
  計算し、オンチップ LDS と別の定義済み状態を持つ。リングの wrap、別 patch、
  barrier 世代、同期なしの同址アクセスを試験する。
- **動的 SRT、アドレス、物理 alias。** `virtual_resource_prologue.h` の descriptor
  capture と既存の exact-coherence を再利用する。動的選択の全候補を bounded な
  snapshot で表せるときだけ admit し、実行中は descriptor とオフセットの組で引く。
  signed/unsigned offset と 64-bit 加算の範囲を検査する。バッファの byte 区間と
  画像の backing・mip・layer・texel・sample で重なりを追う。変換 snapshot へ投影
  できない writable alias は拒否。部分重なり、null と範囲外、別 descriptor の
  同一物理領域、後続 draw/dispatch への書き込み可視性を試験する。

## 4. Texture と storage image

デコーダは opcode と VADDR の順序から操作、座標、array slice、比較値、勾配、
LOD/bias/clamp、packed offset、dmask、型を確定する。既存 `virtual_texture_decode.h`
と `virtual_workgroup_executor.h` の texture view/footprint を使う。CPU・Vulkan の
両方で、sampler と画像 view を照合し、選ばれた mip/slice/tap を記録できるようにする。
shader が見る mip/slice は view 相対。snapshot と alias 照合には backing 絶対座標を
使い、offset・境界処理後に参照した texel だけを記録する。

| 残項目 | 実装仕様 | 受理境界と判定 |
| --- | --- | --- |
| CD と cube 微分 | `D` と `CD` を区別する情報を IR まで保つ。CD は物理 subgroup 無関係にゲスト quad 内で共有する LOD を計算する。座標・比較値は各レーンに残す。cube は face 変換、face 内の勾配、seam を独立処理する。 | quad 内の勾配が一致していても、LOD の計算、clamp 順と丸めまで同値な場合だけ native の明示勾配に下ろす。異なる勾配、helper 不在、face 変化、LOD が mip 境界をまたぐ入力で比較。CD の選択レーンと masked/helper の扱いはゲスト観測で確定。 |
| Gather4 の派生形 | gather を filter 済み sample と分け、選んだ mip の四 texel をゲストの並び順で返す。bias/clamp/LOD の合成、offset の適用点、compare の順を VADDR から SPIR-V まで追跡する。 | native は SPIR-V image operand と対象能力で完全に表せる組み合わせのみ。変換・比較・dmask の意味が一致する場合は virtual tap で実装。異色 2×2、異色 mip、負 offset、compare 境界と不許可 operand を検査。 |
| Sampler と view | fixed/custom/half border、compare、min/max reduction、integer/depth を sampler/format 別に切る。partial view は mip と array layer を独立制限。cube/volume/array の座標次元を区別する。 | 変換・swizzle・比較・interpolation の適用順を format ごとに定める。異色 border、端の両側、view 外 tap、cube seam、min/mag 切替を調べる。未確認の half/cube 組み合わせは拒否。 |
| Storage image | typed store/atomic は dmask、width、packing、戻り値、format reinterpretation を分ける。raw snapshot は同じ bit field を選ぶ binding にのみ公開し、formatted snapshot に必要な decode を明示する。data format 14 の四つの32-bit component view は数値形式0/1の coherent codec を追加済み。対応済み typed codec と raw32 field は任意の非空 dmask を扱い、未選択 field を保持する。 | 未対応形式、alias をまたぐ partial store、R32 以外の atomic、cross-wave atomic は、source component と field の同一性、順序を確認できる範囲まで拒否する。型付き readback と guest byte readback の両方を比較する。 |

## 5. テッセレーション、Geometry、Graphics I/O

- **Tessellation。** 現行の LS/HS → factor capture → mesh generation → TES を維持。
  factor の bit pattern と control point の identity を patch 単位で保存する。
  topology、partition mode、winding、patch constants、relative patch ID を入力にし、
  domain 出力順と primitive 順を別々に生成する。reuse は patch、instance、境界、
  lifetime が明示されたキーで適用する。等しい座標でも reuse の根拠がなければ
  identity を合成しない。PS4 から factor の clamp/precision、NaN/∞、fractional
  even/odd・pow2 の境界、マルチ patch の順と reuse 判定、partial wave、CU residency
  を採取する。観測された membership を要求するシェーダーには profile 一致を要求する。
- **Geometry。** 入力 primitive ID、corner の順、provoking vertex、stream、emit/cut
  を stage record に残す。リングは各 primitive/cohort の base・stride・限度で割当し、
  emit 時点の値をコピーする。cut 後に前 strip と結合しない。copy shader がある場合は
  GSVS ring の値を入力に既存 copy 経路を一回実行して、最終出力を取り出す。
  未確認の stream-out、emit 上限・overflow、GS cut/edge flag、同期条件は個別に拒否。
  複数 stream、途中 cut、空 strip、隣接を含む topology、TES→GS、copy shader の
  並べ替えと上限超過を検査する。
- **出力マップの共通化。** `vk_pipeline_cache.cpp::MapOutputs` と virtual の
  `ReadVertexDistances` / MISC reader を同じ出力レイアウトに従わせる。現行 native は
  有効な MISC、CCDIST0、CCDIST1 を順に詰める一方、virtual は raw target 13/14/15 を
  固定参照する箇所がある。MISC 無効・CCDIST0 のみ、CCDIST1 のみ、全有効などを
  fixture と native の出力およびゲスト資料で照合し、raw slot と意味を切り分ける。
  GS 入力リングと GS/copy 出力はそれぞれの stage mapping を使い、最終段の設定を
  上流 stage へ流用しない。undefined、無効化された出力、値 0 を区別する。
- **Layer、viewport、point size。** native の既存対応は MISC.z →
  `RenderTargetIndex` → SPIR-V `BuiltIn::Layer`。MRT スロットは FS の色出力が
  独立に選ぶ。virtual の出力 record に layer の値と定義有無を加え、最終の VS、
  TES、GS/copy 出力から primitive に伝搬する。初期受理範囲は全 corner で同じ
  定義済み layer と、全使用添付画像で有効な view 相対 index。異なる corner が
  出力する layer/viewport の選択規則、値の有効ビット幅、kill との MISC.z 共有は
  ゲストで確認する。単一 layer・layer 0 から始め、array view は color/depth とも
  base slice を足すアドレス計算、物理 alias、commit、FS の layer 観測まで接続して
  許可する。point size と viewport は既存の範囲を維持し、mixed、missing、負相当、
  上限、不一致の depth slice と複数 MRT を試験する。
  FS `PackedAncillary` は bits 8..11 を sample ID、bits 16..26 を view-relative Layer
  として生成し、primitive layer と sample-group の先頭 sample から埋める。1 sample
  は ID 0。multisample pixel-rate は一意な sample ID を再現できないため拒否し、
  sample-rate は group の first sample を使う。Layer が 11 bit を越す場合も拒否する。
- **96-bit image codec.** sampled image と storage image の `Format32_32_32` は物理 texel を3個の little-endian dword
  として保持する。UINT/SINT は成分値をそのまま格納し、FLOAT は conversion せず
  IEEE-754 binary32 の各 bit を格納する。coherent cache identity は96-bit compatible
  な `R32G32B32_UINT` を代表 view にし、FLOAT/SINT/UINT view 間の alias は同じ12-byte
  texel footprint のときだけ共有する。3成分目以後の alpha は guest selector の規則に
  従う。host の storage-image 96-bit 対応がない場合は既存 capability gate で拒否する。
- **E5B9G9R9 storage image.** `Format5_9_9_9`/FLOAT はゲストの data-format capability が
  image read のみを許す。CPU/Vulkan の snapshot codec は1 texel 1 dwordを保持し、RGBを
  共有指数からbinary32へ展開する。typed `IMAGE_STORE` は全成分を指定しても拒否する。
  readable snapshot は元dwordを4成分目のmetadataに保持し、E5 view自身からの書き戻しは
  RGBがそのdwordのdecode値とbit一致する場合だけ許す。別の書き込み可能な4-byte viewからの
  alias projectionはraw dwordを移送し、E5 RGBをその値から再decodeする。E5 typed storeでの
  新しい指数選択・再packはしない。packed loadと同形式aliasは元dwordを維持し、未対応の
  異形式projectionは拒否する。
- **Format10_10_10_2 storage image.** ゲストの低位から `2/10/10/10` bit を持つ4-byte
  texelは、Vulkan の remapped A2B10G10R10 component order で直接解釈しない。raw R32_UINT
  snapshotを使い、typed load/storeはfield幅・offsetをゲスト順でdecodeし、dmaskで選択された
  fieldだけを保持更新する。UNORM/SNORM/UINT/SINTを許可し、noncanonical SNORMのreadbackや
  値域外integerは拒否する。same-byte alias projectionは元の4-byte wordを維持する。
- **Format11_11_10 storage image.** Guest order is 10/11/11 bits in one dword while the
  compatible Vulkan `B10G11R11` cache view is defined as 11/11/10. Keep the original dword in
  the snapshot and decode/encode with the guest field widths (10, 11, 11); permit only FLOAT,
  the exact remapped host format, and a three-component identity descriptor. Component-mask
  writes preserve untouched fields. Sampling continues through the existing host-channel
  remap; unsupported storage views or format/number combinations reject before replay.
- **A2B10G10R10 integer render target.** UINT/SINT target は raw dword 内の R/G/B/A
  field を 10/10/10/2 bit で保持する。各 export component の範囲を符号付き・符号なし
  とも merger 入力前に検査し、整数 target の blending は拒否する。単一 sample は既存
  packed codec、multisample は R32_UINT view で raw dword を移送する。
- **A2B10G10R10 SNORM render target.** four-channel packed dword の各 signed field を
  10/10/10/2 bit として decode/blend/encode する。最小負値の冗長表現は −1 に decode し、
  新しい −1 は最小負値+1 の canonical 表現を使う。正規化境界への丸めは component ごとに
  行い、multisample は既存 R32_UINT raw transfer を使う。
- **E5B9G9R9 shared-exponent render target.** 物理 texel は little-endian 1 dword、論理 RGB
  は `mantissa[c] * 2^(exponent-24)` で merger の binary32 raw slot に展開する。alpha slot
  は opaque で、読込時の packed dword を保持して未変更 texel の再書込を byte-exact にする。
  単一 sample は RGB 全 channel、ROP COPY、blend/logic 無効の draw を受理する。イベント中の
  部分 channel write、負値、非有限値は拒否する。MSAA は物理 image が compatible な R32_UINT
  storage view と multisample storage usage を満たす場合だけ raw dword transfer で扱う。
  条件を満たさなければ拒否する。書込時は共有 exponent を選び、各
  mantissa を round-to-nearest-even で量子化して再 pack する。clear value も同じ exponent
  規則で展開する。
- **Packed 16-bit attachment blend と integer export.** RGB565/RGB5551/RGBA5551/RGBA4444 の
  UNORM blend は decode → guest blend equation → write mask → per-field quantize の順で CPU/Vulkan
  merger が実行する。logic op は raw field に作用する。RGB565 UINT/SINT、1:5:5:5 UINT/SINT、
  4:4:4:4 UINT/SINT、および RGBA5551 の UINT/SINT は同じ16-bit backing wordを整数fieldとして扱い、各field幅を越すexport、blend、非対応の
  guest number format は draw admission で拒否する。GPU ABI の format ID と version は CPU の
  enum と同時に更新する。
- **Primitive と clip。** 元 primitive/order/flat 値を保持し、clip/cull distance、
  固定 user clip plane、clip 空間から viewport/window/scissor への変換を段階分けする。
  clip による新頂点に interpolation の基底を伝搬し、元の provoking vertex は
  保存する。point/line/rectangle の組立と sample 規則を topology ごとに持つ。
  user clip のある screen rectangle、穴のある distance export、edge/kill/GS-cut の
  効果が不明な状態は拒否。視錐台や user plane を横切る辺、w=0 近傍、cull だけ、
  viewport/window offset と scissor 境界を検査する。

## 6. Fragment、MSAA/EQAA と出力

| 残項目 | 入力から出力への仕様 | PS4 観測・試験 |
| --- | --- | --- |
| Coverage と補間 | `fragment_quad.h` と既存 raster ABI を使い、元 primitive ID、layer、pixel、quad slot、coverage sample、補間基底を保持する。同じ pixel でも layer を分離する。flat は元の provoking、perspective/linear は元の補間式、centroid/sample は選択した座標を使う。 | top-left、point/line の端、MSAA positions、clip によるサブ primitive、centroid の候補選択、異なる layer の重なりを比較。sample 位置・端の規則をゲスト profile 化する。 |
| WQM、helper、sample shading | coverage、helper、初期 EXEC、shader side-effect/export mask を独立させる。helper は勾配に値を供給し、有効出力と副作用の許否は命令別に追う。pixel-rate と sample-rate の起動 identity を保持する。 | quad lane 順、helper 規則、WQM 復帰、kill/discard 後に隣接レーンが参照する値、sample-rate の起動数と配置を観測。guest wave membership を要求する場面で推定の packing を使わない。 |
| Depth/stencil と kill | early/late の適用条件をレジスタから読み、各 pixel・layer・sample に元 primitive 順の依存を持たせる。depth/stencil export、depth fail/pass、sample mask と shader 副作用の実行時点を追う。 | Z/S fail、early kill、late kill、depth export、read-only depth 運用、同 pixel への重なり、ReZ を個別に比較。未確認の組み合わせは既存の拒否範囲から広げない。 |
| MSAA、EQAA、FMASK | coverage sample と保存 fragment の個数・identity を別々に持つ。既存 `fragment_eqaa.h` の写像を使い、coverage を反映した fragment 更新と FMASK 更新を同じ commit に含める。実際に書いた subresource だけ dirty/invalidate する。 | coverage:fragment が 1:1 のケース、複数 sample が共有する fragment、部分更新、fast clear/compression、resolve 前後を raw FMASK と並べて検査。未知の mapping や metadata 状態は拒否。 |
| Color、resolve、feedback | `fragment_merger.h` の順序付き出力を維持し、format ごとの型、sRGB、丸め、blend、logic op、dual-source、write mask を明示する。resolve は元の sample 群と destination layer/format を検査する。同一 backing への読取りがある場合は必要な更新時点を resource epoch に記録する。 | NaN/±0、飽和境界、整数と float の違い、各 blend/logic 順、decode→encode、未 bind、sample resolve、alias feedback を試験。既存 snapshot で再現できない feedback 順は拒否。 |

## 7. Renderer と反映順

1. `vk_rasterizer.cpp` の通常 draw/dispatch 入口で、PM4 のレジスタ、間接引数、index、
   base vertex/instance、shader と attachment range を同じ時点で取得する。
   pipeline key には静的な shader capability・profile・出力 mapping を含める。
   draw ごとの動的 descriptor/状態は snapshot に置く。間接引数の書き込みが終わる
   前に古い CPU 値から組み立てない。
2. 選択した stage chain について実行容量と read/write 範囲を事前計算し、hazard、
   ownership、query、layout/transition、rollback 可否を検査する。native/virtual を
   stage 間で混在させる場合は、ID、exports、wave topology、resource 可視性の一致が
   成立する境界だけ許す。query や predication の結果を変える経路は拒否する。
3. 既存の scratch と journal に実行結果を保持し、全参加 stage/record が完了して
   footprint を照合できた後で、BufferCache/TextureCache に一度反映する。GDS と
   attachment slice も同じ成功条件を使う。一時領域は timeline 完了まで保持する。
   読み戻し、unmap、resolve は該当 mip/layer/sample range に限って同期する。
4. 容量不足、遅い shader、後段の未対応、非法な alias の試験では、先行 subdraw の
   color/depth/VMEM/GDS が部分公開されないことを確認する。再試行経路はゲスト
   shader を二重に実行して副作用を重ねない。成功時は後続 native/virtual の両方で
   書き込みが見えることを比較する。

## 8. 実装の着手順と判定

1. **既存コード同士の照合から着手できる作業。** GCN 台帳のエンコード単位分類、B128
   デコードから CPU/両 Vulkan モードまでの差分、POS export mapping 共通化、Layer 0
   の単一 slice 接続、既存 virtual に対する native admission の監査を並行で進める。
   一つの作業で新しいゲスト不明点が見つかった場合は、その入力ケースの受理だけ止める。
2. **資料とサンプルが要る作業。** 公開 ISA と既存の PS4 shader/PM4 dump から
   DIV/FP/制御・image modifier、GDS/GWS を命令単位で確認する。ダンプには raw
   instruction、関連 register/descriptor、初期と最終の raw word/mask、wave/primitive ID
   を揃える。サンプルから観測できなかった挙動は明示的に未判定とする。
3. **実機が要る作業。** PS4 Base/Neo の microshader を用意し、ordered count と lane
   arbitration、tessellation factor/traversal/reuse、GS stream と layer、CD/cube LOD、
   helper/WQM/sample/EQAA/FMASK の順で切り分ける。各検査は一度に一つの条件を変え、
   数値や順序を guest buffer に保存する。利用できる観測量と対象タイトルでの使用頻度に
   応じて順序を調整する。未測定 profile の値は製品の厳密経路に追加しない。
4. **段階別の合格判定。** ソース実装、全体ビルド、実際に生成した SPIR-V の検証、
   CPU と直列・cooperative Vulkan の差分、PS4 観測、GTX 1660 Ti および Wave64 GPU、
   タイトルの回帰、性能を別々に記録する。差分には final register、mask、export、
   memory、trace、失敗理由を含める。ゲストの許容差は命令・MODE ごとに指定し、
   未定義または競合の結果は資料で許される集合を用いる。CPU/Vulkan の一致のみで
   PS4 の意味を確定しない。ゲーム検証は同一 PM4/場面で Compute と各 Graphics
   ステージの trace、画面、validation error、frame p50/p95 とメモリを保存する。

### 初回レビューで追う既存の分岐

- `vector_alu.cpp` は六つの DIV 形と `V_CLREXCP` を既に `LogMissingOpcode` へ
  送る。native の旧近似を修正する作業は重複させず、呼び出し元が virtual に再選択
  する条件と virtual operand の制約を追う。同ファイルの FP64 sqrt は
  `ir.FPSqrt` に接続済みで、IR 到達後の型、SPIR-V、実行結果を比較する。
- `scalar_flow.cpp` は `S_SETKILL` の全形を native で拒否し、virtual に送る。
  virtual CPU と GLSL は mutable な wave kill bit を保持し、後続命令を止めず、fragment
  export の組み立て時に消費する。`SETKILL 1 → SETKILL 0 → EXP` と
  `SETKILL 1 → buffer store → END` は実行差分でまだ確認していない。
- `virtual_gcn_compiler.h` の CD decoder は既に `coarse_gradients` を区別する。
  そのフラグが CPU と Vulkan で実際の quad 共有に使われるかを追い、native の
  `Grad` との差を記録する。Gather の CL/B/O と比較付き variant も同じ手順で追う。

### 残行数の計画枠

以下は進捗資料のレンジを作業区分へ配分した暫定の計画値。未知の PS4 観測結果が
既存設計を変更する場合は、独立の見積もりに更新する。観測・測定用コードの新規規模と
実機工数はこの表に含めない。

| 実装単位 | 本体 | 回帰テスト |
| --- | ---: | ---: |
| Wave64、命令、native admission | 650–1,450 | 450–900 |
| LDS/GDS/GWS、atomics、SRT/alias | 900–1,800 | 450–950 |
| Texture、storage image | 700–1,400 | 350–700 |
| Tessellation、Geometry、stage I/O | 800–1,600 | 350–750 |
| Fragment、EQAA、depth/color 出力 | 950–1,950 | 450–950 |
| Renderer 選択、反映、失敗時の処理 | 350–750 | 150–350 |
| 合計 | 4,350–8,950 | 2,200–4,600 |

この仕様書の記述は実装計画と判定条件。実装済み範囲の一覧は
[進捗資料](gpu_shader_implementation_status.md)に記録する。
