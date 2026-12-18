# 通常 draw・dispatch への統合設計

基準 `5b662969`。各命令や描画の数値規則は既存の [通常ゲーム実行設計](gpu_normal_execution_design.md) と [代替処理と入力境界](gpu_fallback_input_design.md) を使う。本書は PS4 の PM4 を受け取ってから、ゲームに結果が見えるまでの接続仕様を定める。

GWS と ordered GDS の stage 参加表、checkpoint ABI、公開順は [Graphics 同期の実装仕様](gpu_graphics_sync_implementation_design.md) を参照する。

## 1. PM4 入口と実行経路

`Liverpool::ProcessGraphics` と `ProcessCompute` から Renderer に `{queue_kind, queue_id, context_epoch, packet_sequence, packet_address}` を値で渡す。`ProcessGraphics` 内の dispatch は Graphics queue の ID を持つ。間接 buffer は親の queue・epoch を継承し、実行した packet ごとに sequence を進める。独立 ASC は virtual queue と mapping 世代を持つ。GPU reset と queue 再割当により該当する世代を無効化する。Renderer はグローバルな「最後に処理した queue」から ID を推定しない。

| 入口 | 取得する入力 | 接続先 |
| --- | --- | --- |
| `Draw` | register snapshot、直接 index/count と offset、各 stage の shader と有効な attachment | 既存 `GetGraphicsPipeline` の native 適用判定、または `ExecuteVirtualGraphics` |
| `DrawIndirect` | 上記に加え indirect/count のアドレス・stride・最大件数・SGPR offsets | 先行 writer の完了後に同じ packet の snapshot から draw record を作り、順に作業する |
| `DispatchDirect` / `DispatchIndirect` | 同じ queue 文脈、CS regs、直接または GPU が書いた3 dword の group 寸法、bindings | 対応する既存 HLE/native、または `ExecuteVirtualCompute` |
| `FilterDraw` が扱う color 操作 | operation mode、source/destination view、FMASK/CMASK/色の backing と世代 | clear/decompress/resolve の各 executor。特殊処理を通常の三角形描画として扱わない |

1. predication を先に解決する。false、または確定した件数がゼロならゲスト資源を更新せず完了する。GPU が書いた predicate・indirect args・count は同じ queue の先行 writer と既存 Vulkan 同期を通して読む。count は PM4 の上限を適用してから各 record の byte 範囲を検査する。register は取得時の値を保持し、後段から `liverpool->regs` を読み直して意味を変えない。
   packet 開始時点で count を固定し、先行 record の VMEM 書き込みと後続 record の引数または index が alias する場合は、後続 record の組み立て時に作業用 journal を重ねて読む。alias がない範囲は開始時の snapshot を使う。書き込み範囲が確定せずどちらの値を読むか決められない record は公開前に失敗させる。
2. **virtual 必須**の判定を pipeline の採用前に行う。論理 Wave64 を native lowering で満たせない stage、native で表せない index/restart、仮想 GWS を使う stage、現在の attachment state が native view に変換できない draw が該当する。判定は全 stage の shader metadata と実際の attachments の両方を参照する。互換モデルで使う命令や attachment の種類は既存設計どおりで、タイトル名は判定に含めない。
3. 必須でない処理は現行の native/HLE 選択を保持する。採用前の native pipeline/descriptor 不成立は virtual で再試行可能。`PrepareRenderState` と `BindResources` の内部を、ビューと range の検査と GPU 書き込みを伴う準備に分け、再試行可能な返り値は前者からだけ返す。`TryVirtual*` の bool を扱う箇所は `Completed`・`Declined`・`Failed` を区別する。`Declined` は処理開始前の経路不適合、`Failed` は選択後の意味上の失敗。virtual 必須の `Failed` は native に戻さない。Vulkan 未対応能力で CPU を選ぶ場合は同じ仮想モデル、同じ resource snapshot と失敗条件を使う。

## 2. GWS、シェーダー、attachment の役割分担

通常の互換ルールの版は pipeline/virtual program cache と再現記録に含める。EQAA の slot 割当で色の喪失が生じた draw、PM4 同期から inferred allocation を選んだ packet、近縁世代の互換行を採用した shader は、それぞれ `pixel/sample mask`、`sync event generation`、`raw encoding/PC` を記録する。trace の有無で実行経路や計算結果を変更しない。採用規則は [Graphics](gpu_remaining_graphics_cases.md) と [実行の残ケース](gpu_remaining_execution_cases.md) に従う。

- **GWS**。Renderer が queue ledger の世代と初期値を snapshot に入れ、`SynchronizedStageContract` と Compute の `GwsSnapshot` に渡す。stage またぎは semaphore の mode/counter を引き継ぎ、待機者と barrier の membership は stage 内で閉じる。同一 packet の indirect records は guest 順で実行し、前 record の成功した更新を作業用 ledger に渡す。次 packet が読む ledger は公開後のものだけ。GWS の使用を pipeline cache key の静的情報に入れ、counter 値と queue identity は実行入力にする。
- **シェーダー**。共通 bounded decoder を graphics/compute/fetch/copy の入口から利用する。`{stage,guest pc,raw words}` と長さが確定した命令から CFG を作る。直分岐は target が確定した区間だけを decode。既知の長さで未対応の命令を含む場合は CFG 解析で到達しないと確定したブロックだけ実行対象から外す。到達する命令に必要な modifier lowering が native にないときは virtual 必須にする。CPU と GLSL で同じ decoded operands、MODE、Wave64 マスク、ABI を利用する。
- **FMASK/CMASK**。既存 `ExecuteVirtualGraphics` が添付面ごとに作る snapshot を color slot、FMASK、CMASK の三面に広げる。block ごとに `RawReadable`・`KnownClear`・`Canonical`・`Opaque` と世代を取得する。旧値が不要な全上書きでは coverage を実行結果から検証し、対象 block の全 sample/field が揃った時点で置換を確定する。blend・部分更新・旧値参照は snapshot の map と色を使い、同じ block に対する後続 record に作業中の結果を渡す。書き出しの逆変換、二つの nibble のマージ、slice 間の physical alias は Renderer の writeback preflight に含める。
- **特殊 color 操作**。`FilterDraw` の早期分岐で、FMASK を伴う操作を `Resolve()` 呼び出しと metadata invalidation に分解して即時実行しない。decompress は source 色と論理 map を維持する in-place 操作、resolve は map から別の単一サンプル資源を生成する操作として、どちらも通常の snapshot/writeback を使う。linked shader read や CPU readback は同じ公開済み世代を読む。GPU の native resolve を使えるのは 1:1 の有効 sample map と現在の native view の一致を確認できた場合。

## 3. 反映の順序と失敗時の扱い

最初の実装では PM4 packet を公開単位とする。`ExecuteVirtualGraphics` の `buffer_coherence.PlanWriteback()` と既存 staging を起点に、VMEM、GDS、storage image、色、深度/ステンシル、FMASK/CMASK、query、queue ledger の出力を一つの計画に集める。既存 native queue の先行結果は snapshot 入力に含める。複数の indirect records の後半が失敗した場合は packet 内の未公開結果を破棄する。先行 PM4 packet の公開は取り消さない。

1. **検査**。mapped byte 範囲、subresource layout、同一 backing の可逆性、履歴世代、GWS の quiescence、query の公開先を確認する。同一 byte への書き込みは既存 ordered journal の順で合成し、同じ physical range の個別 upload を重複登録しない。必要な staging と descriptor を全て確保する。
2. **記録**。既存 command buffer に upload と barrier を記録する。plan の CPU 変換と検査を先に完了させ、この時点に入力依存の通常失敗を残さない。GPU device loss は既存のデバイス障害処理へ送る。既に送信した write を別経路で再実行しない。
3. **公開**。BufferCache/TextureCache に byte/subresource 範囲と同じ completion token を登録し、queue ledger の新世代を同じ token に結び付ける。後続 GPU reader には queue barrier、CPU reader には対象範囲の完了待ちを適用する。FMASK bytes の raw 有効範囲の失効・再登録も同じ公開点で行う。事前失敗では cache ownership や ledger version を更新しない。

## 4. 実装を渡す単位と受け入れ条件

| 実装単位 | 完了を確認する通常経路 |
| --- | --- |
| 入口と route の戻り値 | 直接/間接の draw・dispatch で同じ virtual 必須条件。native bind の事前失敗だけが virtual 再試行。false predicate で queue・画像・query に更新なし。 |
| GWS の queue 文脈 | 同一 Graphics queue の `draw INIT 1 → dispatch ACQUIRE → draw SIGNAL` が順に状態を引き継ぐ。ASC と context reset で分離。indirect 後半の失敗で旧 ledger を保持。 |
| FMASK/CMASK の publish | 4:2 で初期色10から sample1 だけ30にすると map は `[0,1,0,0]`。後続 shader の raw map と resolve の色15を確認。block 末尾の失敗で source/destination と metadata 世代を維持。 |
| 共通 decoder と Wave64 | 既知 modifier の CPU/両 Vulkan の結果を比較。未知 PC に届かない直分岐は実行、到達する shader は PC 付きで失敗。上位レーンの値が後段のアドレスに使われるケースを含める。 |

入口と出力計画の型を先に固定すれば、GWS・FMASK・decoder を独立に実装できる。旧圧縮内容が唯一の入力で復号器がない block、物理割当の記録を必要とする GWS、到達する未知 opcode の判定は既存詳細仕様に従う。これらの受理条件を満たさない packet は `Failed` として記録する。
