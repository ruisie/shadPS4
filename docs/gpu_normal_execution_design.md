# 残項目の通常ゲーム実行設計

基準は `89fcf3a4`。この文書の通常経路に関する決定は、[候補実行設計](gpu_candidate_execution_design.md#実行入口とデータの隔離)の検証専用という扱いに優先する。明記した適用範囲では推定したモデルを通常の draw/dispatch から自動選択する。代替モデルの比較は既存 replay で行う。PS4 での測定結果とは区別する。

## 経路選択と失敗時の動作

既存 native が同じ結果を保証できる入力はその経路を保持する。次に既存 virtual、次に下記の通常用モデルを既存 virtual で適用する。CD のように実行時の値で判断する命令は、コンパイル時点で保証できなければ最初から virtual に送る。モデルのバージョンを shader/pipeline cache と再現ログに含め、処理中にモデルを変更しない。選択はタイトル名や環境変数に依存しない。

モデルの適用範囲、必要なレジスタや backing、書き戻し方法を確かめてから、既存 snapshot と transaction を作る。途中失敗時は部分的な GPU メモリ、attachment、GDS、query 更新を公開しない。通常ゲームで再現できるよう draw/dispatch ID、stage、opcode/PC、拒否した条件とモデルを記録する。既存の同等経路が使える場合の再試行は公開前のみ。範囲外の入力を黙って処理成功にしない。

## CD sample

- 初期対象は既存 virtual の明示勾配 sampler が扱える 2D/2D array と、face-local 座標・明示勾配を持つ cube。CD は常に virtual を初期選択とする。cube の face 空間への再投影は行わない。将来 native を受理する場合は texture 寸法・sampler/view、勾配、clamp と quad の対応をコンパイル時に証明する。既存の native `Grad` へ無条件に落とさない。
- 生きている quad ごとに `first = lane & ~3` を選ぶ。source は固定 `first` で、EXEC 外の helper でも valid かつ gradient/clamp が defined なら読む。source が invalid/undefined の場合は `UndefinedInput`。別 lane に差し替えない。結果を使うのは既存の実行マスクに含まれる lane。座標、array slice、dref、offset と宛先は lane ごとに維持する。
- CPU の `ExplicitLodQ8` と GLSL の同等処理で source の raw LOD を一度だけ求める。実装は同一 quad のローカル配列に `{lod_q8, clamp_raw}` を作り、既存 sampler に配布する。`CL` は D と同じ下限 clamp を採用する。source の clamp を Q8 に変換し、`0 <= clamp <= sampler_max` を確認する。`lower=max(sampler_min,shader_min)`、`biased=clamp(raw_lod+sampler_bias,lower,sampler_max)`。`biased` で min/mag を選んでから view の最終 mip を上限にする。すべての tap を組み立ててから trace と宛先を公開する。cube は各 lane の face-local 座標を維持し、選択 lane の face-local 勾配を全 quad lane で共有する。
- CPU/GLSL で既存の全 valid・全同値の CD 結果は維持。mip 色 `{10,20,30,40}` で lane 0 が mip 0、lane 1 が mip 2 なら全実行 lane が mip 0 を使う。lane 0 が defined helper でも同じ結果、未定義なら書き込みなし。異なる clamp、lane ごとの異なる UV、lane 32 からの quad、異なる cube face を別々に確認する。固定 lane と clamp 共有は PS4 未測定の採用値。

## B128 条件交換と ordered count

- B128 の更新述語、operand、16-byte alignment、旧 4 dword と extension の定義は[既存の実装仕様](gpu_remaining_implementation_spec.md#3-メモリldsgdsgws)を使う。実行する全 lane のアドレス・入力・旧メモリの定義済み状態・所有範囲を事前に検査し、置換入力を宛先 VGPR に触る前に保存する。CPU、通常 GLSL、協調 GLSL で同じ 4 dword を一操作として扱う。
- 同一 wave の同址競合は通常の virtual 経路で論理 lane 昇順を採用する。lane 31 と 32 の場合、32 が読む旧値には 31 の更新が含まれる。wave をまたぐ競合は既存順序付き scheduler が参加 wave と backing を管理できる形に限定し、既存 scheduler が実行を許可した順に公開する。参加者・依存関係が判明しない形は共通の順序を仮定しない。異常な最終 lane を含む場合、全 lane のメモリと旧値 VGPR を維持する。
- `DS_ORDERED_COUNT` は既存の dispatch-serialized creation-order を通常 Compute の初期モデルとして維持する。同一 allocation の要求にだけ順序を付け、`APPEND/CONSUME` の状態と共有しない。[候補実行設計の状態遷移表](gpu_candidate_execution_design.md#gds-ordered-counter-と同期)を使う拡張は、group linear index → group 内 wave index の順で列挙する。release のみでは次 wave に進めず、done で進める。空 EXEC の要求は作らない。graphics ordered count と dispatch 間で存続する counter は、順序の入力・所有根拠が得られるまで範囲外。

## GWS を使う Graphics

初期モデルは **単一 draw record 内の単一 stage で自己完結する GWS**。PS4 の VMID・特権 partition が PM4 から復元できるという前提を置かない。通常の Renderer で以下の条件に合えば soft allocation を作り既存 `SynchronizedStageContract` に渡す。

1. shader decode は Compute と同じ GWS offset/function の制約を適用する。graphics の stage 許可と interpolation の許可を別の条件にする。まず連続した他 stage と sema をやり取りしない VS、TES、GS を対象とする。LS/HS・FS については、因子、early/deferred admission や export のため参加 wave が途中まで確定しない形を拒否する。最初の実装の対象は VS/TES/GS とし、LS/HS・FS は参加集合の供給が済んでから別に受理する。
2. stage planner が出した workgroup/cohort を参加表にする。`wave_lanes[i]` は `WorkgroupState::InvocationCount()`、つまりグループ内全 wave の valid lane 数の合計。EXEC が空の wave も stage 入力の参加表には残す。全グループの `Waves().size()` が同じであることと `GwsMaxGroups` / `GwsMaxWaves` を開始前に確認し、retire/arrival は既存 `DrawSynchronizedBatch` のメンバーシップで処理する。
3. ID を決める operand が実行前に一定だと証明できる shader に限定する。現行の `relative=(M0[21:16]+offset0)&63` と一致させ、予め得た ID 集合で lifetime を検査する。初期モデルでは stage 私有の `{base=0,count=64}` を使い、物理レンジの共有を仮定しない。各リソースについて最初の使用は既存 scheduler が区別できる `INIT` を支配関係と単一の初期化 wave で証明する。barrier だけのリソースは全参加 wave が同一世代に同じ barrier PC へ到達することを証明できる場合、初期化不要。動的 M0 と分岐・反復でこれらの条件が決まらない形は範囲外。
4. stage 開始時に lease と ledger を作り、checkpoint で同じ backing を保持する。GDS snapshot と `MemoryFence` は既存の実メモリ依存分析から渡す。GWS の完了だけを VMEM/image の visibility の根拠にしない。完了時は quiescent を検査して GDS と stage 出力を draw transaction に渡し、GWS 私有状態を破棄する。次の draw/instance が前回の sema を読む形は対象外。同条件でも stage をまたぐ読み書きには別の割当設計が要る。
5. 2 wave の信号／待機を待機側先着でも完了させ、checkpoint を複数回またいでも token を二重消費しない。続く draw に token が残らないこと、未初期化 acquire・不完全な参加集合・未証明の VMEM fence・進行不能で transaction を公開しないことを確認する。

## EQAA/FMASK の通常 draw と resolve

初期受理範囲は 4 coverage/2 fragment と 8 coverage/4 fragment、既存の可逆な color 形式、depth/stencil/CMASK/DCC/fast clear 無効、既知の FMASK tile layout を持つ color-only draw。実際に FMASK を読む shader と、後続の対応 resolve からも更新結果を参照できるところまでを一単位とする。ホスト Vulkan attachment の sample ID はゲストの physical slot と同一視しない。

1. `ExecuteVirtualGraphics` の attachment 事前検査で、color と FMASK の slice・pitch・アドレス範囲を同じ register snapshot から求める。`FmaskFormat::EntryBits` と `EqaaMapEncoding` を使う。読み出し format のみから書き戻しを許可せず、`VirtualFmaskImage::Describe` 相当の tile/pitch を color register の backing と突き合わせる。`FmaskSizeBytes()` と各 slice 範囲を検査し、既知の可逆タイル変換で import/export できるものに限る。undefined code は実形式で明示できる場合だけ認識し、それ以外の範囲外 entry は import を拒否。未初期化マップを identity で補わない。
2. `EqaaFrame` に物理色と per-pixel map を取り込み、logical coverage sample へ展開する。primitive ordinal の順で既存 RGBA merger を適用する。物理 slot が同じでもサンプル別に blend し、色の raw bits を求める。更新のない sample と未使用の物理 slot は保持する。
3. 各 primitive の pixel 更新で、同じ raw bits を必要とする論理 sample をまとめる。枠内なら未更新 sample の元 slot を確保し、同じ raw bits の slot を再利用、残りは最小 sample ID のグループから最小空き slot へ割り当てる。枠を超えたときは [後続の互換ルール](gpu_remaining_graphics_cases.md#eqaa-で色の数が物理スロット数を超える場合) で保持する色と map を決める。`CompactEqaaFrame` の再利用は最終の map と論理色を揃えた後に行う。
4. 変更した pixel の map と色の slot を同じ writeback plan に登録する。FMASK entry は元の raw texel に対して変更ビットだけを書き、他 pixel、slice、padding を保持する。CPU 側で両面の更新と範囲を確定し、Renderer の既存 batch で色・FMASK の両面を staging した後に公開する。読み側には更新された slice の cache invalidation を同時に通知する。resolve は更新後の同じ map 経由で論理 sample を取り出し、既存形式の resolve と同じ数値領域で等重み平均する。色空間 encode は最後に一回行う。
5. 4:2 で map `[0,0,0,0]`、slot0 が 10 のとき sample1 だけ 30 にすると `[0,1,0,0]`、slot は `[10,30]`、整数で表せる平均は 15。更新後の shader FMASK read と resolve の両方で比較する。map `[0,1,1,0]`、slots `[10,20]` から sample1 だけ 30 にすると枠を超える。この形は後続の [EQAA の通常互換ルール](gpu_remaining_graphics_cases.md#eqaa-で色の数が物理スロット数を超える場合) へ送り、同じ map を shader と resolve に提供する。

depth/stencil ありの unequal-AA、圧縮と fast clear、slot 数を超える色は後続の拡張仕様を使用する。未知の FMASK tile/entry を旧値の読取りに使うケースは実データの decode を要する。depth anchor の番号を coverage ID から推定して初期範囲に含めない。

## 他の Graphics 残件と依存順

- TES の既存 mesh 生成、patch-local FIFO14、低位 lane から valid/EXEC を埋めるモデルを、再実行や順番の差が公開 VMEM/GDS/atomic に出ない draw の通常 fallback に採用する。LS/HS から TES、GS/copy への ring は既存 stage planner を使う。reuse や wave 内の配置が shader の副作用や公開値に効く draw は、適用する topology を別途決定する。
- mixed Layer/Viewport は clip 前の `primitive.provoking_slot` を採用し、分割した primitive にも元の値を渡す。depth と color の physical slice はそれぞれの base slice に同じ相対 layer を加える。writeback の実 slice を確定できない draw は公開しない。GS stream-out の外部公開と stage を越える feedback は別途、宛先と順序を決める。
- 実装着手は CD と B128 を独立に進める。GWS は stage planner の参加表から一つの契約を組み立てる adapter を先に作る。EQAA は可逆な FMASK writeback と再割当を独立に実装し、同時公開・後続 read・resolve の三つが揃ってから通常経路を開ける。

この文書の初期範囲より後の設計は [命令・メモリ・画像](gpu_remaining_execution_decisions.md) と [Graphics と Renderer](gpu_remaining_graphics_decisions.md) を使用する。両文書は拡張入力の DIV/FP・opcode/修飾子・gather/cube CD・cross-stage alias/feedback・depth 付き EQAA について通常ルートの規則と拒否条件を追加する。
