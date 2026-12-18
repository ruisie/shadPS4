# 実機記録なしで残る3種類の入力を実行する仕様

基準 `2c0eb62f`。[残入力の実装仕様](gpu_remaining_input_implementation_design.md) を拡張する。通常起動で候補を使う条件を、エミュレータ内の状態とゲスト入力だけで判定する。タイトル名、shader hash、特定アドレスを条件にしない。既知の規則と明示割当がある場合はそちらを使う。推定経路を採用した draw/dispatch も通常の資源更新・後続読み出し・ゲーム進行につなぐ。

## 1. 外部 CMASK/FMASK を読む

### 読む値を先に決める

- `TextureCache` は color・CMASK・FMASK を物理 range と generation で関連付ける。解決単位は layout が定める metadata block。入力は `{variant, tile mode, color format, coverage, slots, slice, block x/y, byte ranges, CMASK code, clear words, canonical generation}`。各 plane を color 用、FMASK 用、CMASK nibble 用の既存 tiler で独立に解く。幅・pitch・slice 境界が不正なら失敗する。
- `VirtualFmaskImage`、`TryMaterializeFmask`、resolve、attachment snapshot は同じ resolver を呼ぶ。consumer の要求を `{slot colors, sample→slot, raw map, raw compressed bytes}` の bit set で指定する。blend と depth reject の前に旧値を必要とする範囲を求める。完全上書きが証明できた部位は旧値の要求から除く。raw CPU/DMA read は書き出しが発生するまで元 bytes を返す。shader の FMASK load は論理色と別に、レーンごとの物理 slot ID を要求する。

### 通常ゲームで使う復元候補

実装は block ごとに次の順で候補を作る。各候補はどの値を確定できたかを defined mask で返す。

| 根拠 | 復元 |
| --- | --- |
| 同じ generation の canonical snapshot、同型 full-block copy、または同じバイト範囲を参照する既知 view | 対応する全 sample/slot を再利用する。部分書き込みは書き込み範囲が既知であれば該当する値だけを無効化する。 |
| 公開 GFX6–8 CMASK の zero-map / clear register | sample→slot を全て0にする。clear-register 指定なら同世代の clear words を色 format で解釈し、expanded-color 指定なら pixel の raw slot 0 を detile して読む。FMASK plane の古い bytes は参照しない。 |
| 公開 CMASK の expanded code | CMASK の 2x/4x/8x code と descriptor の組を照合。FMASK plane を detile し、`EqaaMapEncoding` で各 pixel を decode。slot 範囲と undefined code を検証して raw color slot を読む。EQAA 固有 layout は既存 descriptor の組だけ許可する。 |
| proprietary 圧縮だが producer の一部が追える | 同じ世代の書き込み記録、clear、完全に一致する copy 元、互換 view から各 sample の候補 slot と色を絞る。FMASK が不明でも、要求された sample の候補 slot の色が bit 単位で一致するときは、その色を通常の blend/buffer 化/resolve へ渡せる。 |
| 圧縮 payload しかないが対応する codec family が推定できる | 下記の登録済み family 候補をすべて試し、現在と後続に公開する値が候補間で一致する場合だけ使用する。codec の形式を特定できる外部入力が来れば同じ場所に追加できる。 |

### Codec と曖昧な slot の処理

1. Codec のキーは variant、tiling、block 寸法、format、coverage/slots、CMASK class。各 family は解釈可能な control bits、payload byte 数、bit reader の layout、独立した確認条件を持つ。`DecodeBlock` は `{sample_masks, known_slot_colors, used_bits}` を返す。candidate 数は block 当たり最大8。パディングは別範囲として保持する。
2. 初期の解析器は公開 GFX6–8 の zero/expanded と、保存された logical map/colors との整合検査で構成する。近縁の圧縮 family を追加する場合の推定テンプレートは constant map と palette map の2種類。constant は control で指定された packed map 1個を block 全体に適用する。palette は明示の entry count、packed map 配列、pixel 順の selector stream を読む。selector 幅は `ceil(log2(count))`、LSB first、detile 後の row-major。count 1..16、selector<count、map index<slots、payload 消費量と pad の位置を確認する。このテンプレートを proprietary code に割り当てるには、公開側が示す payload/制御配置か、同じ世代で別経路から確定した map の照合が必要。圧縮 bytes を読めた、index が範囲内、再 encode できたという理由だけでは割り当てない。
3. map が完全に定まらなくても、color consumer が読む値だけ一致する block はそのコマンドを実行できる。その観測から raw map を生成しない。継続する書き込みには、全論理 sample の旧色が確定していて既存 EQAA compactor が公開可能な全 map を作るか、全上書きの証明が必要。raw map を要求する shader と実際の in-place decompression は、要求された slot ID と color の両方を確定できた block だけ処理する。
4. 一件でも必要な値が異なる、または全候補が失敗した場合は `NeedsColorMetadataDecode`。block の座標、code、候補が異なった値とマスクを記録する。元データは保持し、途中の block を書き戻さない。次のコマンドは既存の PM4 失敗処理に従う。起動時フラグは不要。例は 4x の raw slot が全て同じ色なら color-only resolve は成功、同じ block の raw FMASK read は候補が異なれば失敗。zero-map clear は両方成功する。

## 2. 未同定命令と修飾子を解釈する

### 実行候補の作り方

1. [bounded decode の仕様](gpu_remaining_input_implementation_design.md#1-命令修飾子例外と-debug) を先に実装する。`GcnDecodeContext` は raw family・opcode・固定長・literal/extension 長を保持する。候補探索は長さが一意の instruction に限る。到達不能な未知 instruction は既存 CFG の証明に従って除外する。
2. ビルド時に現行の opcode/format 表と [公開 LLVM の AMDGPU 定義](https://github.com/llvm/llvm-project/tree/main/llvm/lib/Target/AMDGPU) から、根拠付き候補表を作る。利用順は CIK/GFX7 の正規定義、CIK の alias、CIK を挟む SI/GFX6 と VI/GFX8 で一致する定義。後者は固定 bits、幅、modifier 配置、全 operand の型、副宛先、EXEC/VCC/SCC、MODE/例外、stage、資源効果の一致を必須にする。比較は命令名でなく内部の semantic signature で行う。同じ raw bits を使う既知の別命令・予約 bit と衝突する行を除外する。後世代でのみ定義された命令は既定表に入れない。
3. `{family, opcode, extension, operand predicates, semantic_id, source}` ごとに row を作る。normalizer は src 選択→符号拡張/abs/neg→typed operation→出力 clamp/丸め→dest merge の順で既存 SSA または virtual evaluator に渡す。DPP は source lane と境界判定を先に行い、SDWA の preserve は旧 VDST を読み、carry/比較なら同時に副宛先を更新する。許可を宣言していない selector、mask、output modifier は解釈候補から除く。

### ゲーム実行時の採用

- 候補が1件なら実行する。複数候補でも全候補が同じ正規化 op/operand/副作用なら1件にまとめる。もう一つの許可は純粋 ALU 候補が現在の active lane 入力について一致する場合。CPU/通常・協調 Vulkan で候補を各々 scratch に評価し、出力 bits、defined bits、EXEC/VCC/SCC、例外フラグの一致後に一回だけ更新する。候補数は最大4。元の PC と候補 ID を保持する。memory、branch、trap、scheduler、暗黙副作用が候補に一つでもあればこの動的比較で実行しない。
- 結果が異なる場合も、CFG が相違する宛先の上書きを全経路で証明し、残りの効果は同一であると分かっている ALU ならその同一効果を実行できる。phase、例外、mask、メモリ出力は可観測として扱う。候補集合の効果自体が分からない opcode は上書き証明の対象にしない。判定の cache key は profile revision・raw words・stage と MODE の必要 bits。実行時の値依存判定を次の wave へ流用しない。
- 候補なし、または候補によって可観測な効果が異なる場合は `UnknownEncoding` または `AmbiguousGuestInstruction` として元 PC で停止。命令番号の近さだけで演算を選ばない。新しい資料は重複しない row を追加するだけで通常ゲーム経路に接続できる。確認は既知 alias、signed/unsigned で通常値のみ一致する例、負値で分かれる例、EXEC/例外の差だけが残る例、予約 op と衝突する例。

## 3. PM4 に割当が出ない別 queue の GWS

明示割当と既存の一意な PM4 signal/wait が優先。それ以外に、ゲームが実際に出した shader の GWS 操作を手掛かりに、一意な producer がある場合を通常起動で共有する。共有開始後は [同期実装仕様](gpu_graphics_sync_implementation_design.md) の ledger slot 一つを双方で参照する。

### 推定する条件

1. `Liverpool` が各 queue の head packet を `{context generation, queue mapping generation, packet sequence, possible IDs, possible ops, snapshot status}` として Renderer に渡す。GWS の相対 ID は既存の M0 規則。ID を静的に絞れない場合も、最初の GWS 命令に到達した時点で実効 ID が得られる。推定対象は単一 ID の semaphore。複数 ID の同時 bind や barrier を跨いだ共有は明示割当がある経路へ送る。
2. consumer が INIT の無い ID を実際に ACQUIRE したときだけ推定を開始する。候補 producer は同じ context、別の現行 mapping 世代で、同じ ID に対する唯一の公開済み INIT、または現在 runnable な head packet が checkpoint で実際に提示した INIT/SIGNAL/BULK_SIGNAL。単に同じ ID が shader に含まれる packet は候補にしない。公開済み INIT から現在までに競合 INIT または別 slot への binding がある場合は除外。consumer が既に local INIT した場合は local が優先。異なる context、BAR/RELEASE_ALL 単独、存在しない将来の packet は共有の根拠に使わない。
3. 一意性を判定するため、対象 context の登録済み別 queue の現 head を一巡し、GWS 候補がある head については通常 scheduler の slice で最初の関連操作まで進める。対象は既に提出された head のみ。最大8 queue、各32 slice で打ち切る。無関係な先行コマンドや外部イベントを追い越さない。競合候補、未解決の head、generation 失効があれば bind せず失敗理由を記録する。同じ数字の ID と実際の signal を共有の根拠とするのは本プロジェクトの互換モデル。

### 実行と公開

- producer が quiescent な公開済み ledger なら、両 queue の ID を同じ entry に仮結合する。消費は通常の ACQUIRE FIFO で行い、consumer packet の成功点で counter と binding を公開する。counter=0 なら signal のある提出済み head が進められる間だけ待機する。
- 互いの完了前に token を渡す必要がある場合は queue coroutine が GWS checkpoint で yield する。2 queue の head だけを同一作業状態へ参加させる。shared ledger の private copy、両 packet の checkpoint、GDS/VMEM/attachment write plan を保存し、元 sequence 順の round-robin で進める。片方を止めたまま host lock は保持しない。同じ ID の waiter は既存 FIFO と PC 照合を使う。相手の token 以外に共有メモリ依存がある場合は通常の PM4 可視性と byte/subresource 追跡で順序を証明する。2 packet の書き込みが競合し、既存の追跡で整合する順を作れなければ両方 rollback。
- `DrawSynchronizedBatch::ExecutePrograms` の program-per-group を再利用する。各 head の stage 参加表が揃った時点で `{queue generation, sequence, stage, local group, local wave}` を一意な global wave index に割り当てる。照合前の初回 GWS checkpoint は該当命令の PC で停止させ、head の結合が決まってから初めて waiter を登録する。既に参加している packet が次の stage へ進むときは、その packet 自身の old waiter が空であることを確認し、新しい prefix を末尾に割り当てる。相手の待機 index と FIFO ticket は変えない。両 wave 表の合計が既存 GWS 上限を超える場合は登録前に失敗する。CPU coordinator と両 GLSL の入出力が同じ global index を使う。
- 両 head が終了し waiter が空で、世代/version と全資源の preflight が通ったら、registry binding と両 packet の writeback を同じ commit 点で公開する。前の状態への rollback が必要な間は、CPU read、query、IRQ、PM4 signal を外部に送らない。待機中の片方がそれらの PM4 動作を前提にする組は、通常の PM4 依存モデルで解決可能な場合だけ続行する。一巡して誰も進まない、予算切れ、別の allocation が干渉、未サポートの副作用がある場合は旧 ledger と資源状態を保つ。unmap/reset は仮の binding を破棄する。
- 受け入れ例は Graphics が ID3 を INIT 1、別 ASC が PM4 flag 無しで初回 ACQUIRE して counter 0。ID3 の競合 INIT が2件なら共有無し。producer 側が ACQUIRE で依存する相手の SIGNAL を待つ場合は2 head の private 実行で進む。片方の最後の export が失敗した場合、両方の counter・GDS・画像を旧状態に戻す。同じ queue number を再 map した場合は新しい slot から始める。

## 実装の境界

3経路とも通常起動から使い、採用時は codec/semantic ID または GWS の両 queue と世代を trace に残す。まず CPU 参照、次に通常・協調 Vulkan、最後に Renderer の直接/間接 PM4 で、成功時の後続読み出しと失敗時の状態不変を確認する。実機の記録は導入条件にしない。

圧縮 bytes から色を決める規則が一つも得られない block、効果を特定できない opcode、どの queue が共有相手か区別できない入力は、この設計でも正常実行対象に入らない。未知の入力を黙って成功扱いすると、後で読まれる色・レジスタ・同期状態を破壊するため、対応する根拠が増えた時点で同じ経路へ追加する。
