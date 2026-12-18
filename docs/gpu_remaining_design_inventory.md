# 残項目の設計・実装・検証の対応表

本表の元の基準は `41e96614`。[残項目実装仕様](gpu_remaining_implementation_spec.md) §1–8 に対し、通常経路は [残入力の実装仕様](gpu_remaining_input_implementation_design.md) と [Graphics 同期の実装仕様](gpu_graphics_sync_implementation_design.md) まで含めて使う。設計を実装に渡す条件は、入力の取得元、採用する動作、通常の起動経路、外部から観測する値、失敗時に公開する範囲が決まっていること。下表の最右列は、通常の互換モデルを実装するための依存とは別に、各入力を PS4 と同じ結果で受理するための依存を追跡する。失敗時の処理が決まっただけの入力は、正常実行対応の未完項目として残す。

通常起動では、EQAA の枠不足に決定的な色保持と FMASK 再割当、別キュー間 GWS に一意な同期と初期化元による共有、エミュレータが生成する添付面に展開済み状態の保持、識別できる既知命令に近縁世代と一致する互換行を採用する。これらの実行仕様は、実機データなしで実装へ渡す。PS4 相当の完全な再現を要する場合の観測項目は下記に残す。

| 既存の残件区分 | 実装に渡す仕様 | 受理を妨げている残りの判断または外部入力 |
| --- | --- | --- |
| Wave64、命令、native admission | [命令・メモリ規則](gpu_remaining_execution_decisions.md) と [修飾子 ABI](gpu_gws_fmask_modifier_design.md)。共通 bounded decode、ALU、DIV/FP、特殊波状態、SDWA/DPP を通常 route に接続。 | 到達する未同定 opcode、世代固有 modifier と例外/trap、debug context が要求される命令には対象 PS4 の規則が必要。known opcode の literal case の有無と、実デコーダの受理範囲は別。 |
| LDS、GDS、GWS、atomics、SRT/alias | [実行の残ケース](gpu_remaining_execution_cases.md)。B128 と GDS は論理 lane 順、ordered count は packet/stage/wave の順、GWS は実 allocation snapshot または通常の queue ledger、同期と副作用は既存 journal。 | 同じ物理割当で同期する PS4 の VMID/queue の対応と寿命、複数 queue が並行に到達する ordered GDS の実際の winner、不可逆 alias と system/host visibility の未表現 scope。 |
| Texture、storage image | [Texture 規則](gpu_remaining_execution_decisions.md#4-texturegatherstorage-image)。CD 源と LOD、gather の tap/mip、partial view、border、可逆 raw alias を指定。 | decoder/encoder のない typed formats と、同一 field へ写せない writable alias、同時 format reinterpretation が必要な操作。PS4 とモデルの LOD/compare/half-border 差は検証で評価する。 |
| Tessellation、Geometry、Graphics I/O | [Graphics 規則](gpu_remaining_graphics_decisions.md#1-graphics-stage-の-idレジスタ出力) と [残ケース](gpu_remaining_graphics_cases.md#近平面または-user-clip-plane-をまたぐ-rectlist)。virtual FIFO14、出力スロット、各 stream、可視矩形の clip と補間。 | 透視投影が定義できない元頂点からの矩形生成、未定義な GS-cut/edge の組、外部で観測される実機 wave/patch packing を一致させる場合の PS4 trace。 |
| Fragment、EQAA、depth/color、feedback | [Graphics の残ケース](gpu_remaining_graphics_cases.md)。EQAA overflow の色保持と raw map、展開済み backing、同一プリミティブ内の既知の順序付きアクセス、early/retest と writeback を指定。 | 旧値必須の未知圧縮ブロックの復号、未知の interlock trigger/範囲、depth override と early-write/export の優先。EQAA overflow の互換ルールと PS4 の差は検証で確認する。 |
| Renderer、結果反映、失敗 | [統合設計](gpu_draw_dispatch_integration_design.md)。PM4・direct/indirect、route 選択、preflight、queue timeline での公開。 | 未対応 query の PS4-visible 計数と特殊 metadata 操作、raw 情報を必要とする consumer を既存 route へ転送する可逆性。 |

## 外部入力が必要な範囲と閉じ方

- **画像の物理表現**。対象 GPU variant の CB/DB registers、既知座標の color/FMASK/CMASK または HTILE の raw byte、復号直後のサンプル値を同じ draw の前後で揃える。known clear/expanded と圧縮 block を区別し、複数 tile/slice の address/packing を確かめる。EQAA 物理枠不足では同一 pixel の全 sample の intended color と raw map、retained color を記録し、追い出された値を shader/resolve がどう扱うかを決める。
- **GWS/GDS**。二つの queue について VMID 割当と書き込み時点、対象 register の base/count、生の GWS 命令、queue 間 sync、旧値と最終値を取得する。公開 GFX7 の register ビット配置は [実行の残ケース](gpu_remaining_execution_cases.md#公開-gfx7-資料から復元できる割当) に反映済み。仮想割当で許可した形の CPU/Vulkan 差分と、物理 profile の実機等価性を分けて判定する。
- **未同定の命令・raw 状態**。到達した shader の raw words、PS4 variant、stage、MODE、PC、初期/最終 VGPR・SGPR・EXEC・VCC、メモリ差分を一組にする。予約エンコードと未実装の合法形は、format 表と結果が得られた variant から判別する。PS4 から確認できない debug/trap 形は、許可根拠となる実行 context 自体が残件。
- **Graphics の特殊状態**。W<=0 の RectList、edge/GS cut、LS/HS/FS の実機 wave 配置、原子性・順序の区間、ReZ の override、未対応 query について、PM4 レジスタと最小 shader 出力の組を採取する。finite positive-W で near clip される矩形、既知区間の replay、明示されている shader 副作用は上記仕様で着手できる。

この表の実装に渡せる行は、コードの完成、フルビルド、生成 SPIR-V、CPU/通常・協調 Vulkan 差分、PS4/GTX 1660 Ti/他 GPU、ゲーム動作を個別に記録する。命令台帳の形式チェックは仕様やゲーム挙動の検証に数えない。未分類の raw variants の総数は未確定なので、全入力について残り0という件数は算出できない。
