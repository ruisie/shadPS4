# 通常ゲーム実行で採用する命令・メモリ・画像の規則

この設計は [残項目実装仕様](gpu_remaining_implementation_spec.md) §1–4 と [通常ゲーム実行設計](gpu_normal_execution_design.md) を補完する。以下の推定値は初回実装の通常経路に採用する。実機照合で変更するときはモデルのバージョンを上げ、CPU/GLSL、プラン選択、テスト期待値を同じ変更で更新する。

## 1. 全エンコードを処理する入口

判定キーは `{GCN encoding, raw opcode, modifiers, operand classes, stage, MODE}`。台帳の alias は値が一致する場合だけ decoder の canonical entry を共有する。分類は `NativeEquivalent`、`Virtual`、`IllegalEncoding`、`UnsupportedGuestState`。型と副作用の分類には [IR 操作一覧](gpu_ir_operation_contracts.csv) を使い、変換経路・失敗理由には decode 前の PC と raw word を残す。IR の guest 操作が native SPIR-V まで消えなければ Vulkan virtual を試し、さらに Vulkan 能力不足のときだけ同じ入力と ABI で CPU を選ぶ。

- 有効なエンコードと operand 範囲は format/decode 表を使用する。個別 lowering の空欄は予約扱いにしない。既存 ISA の ALU/memory/control/texture の規則に写像できない行は `UnsupportedGuestState` として mnemonic と未表現の状態を出す。`S_RFE`、FED、特権 register への書き込み、ホストに存在しない trap/debug 実行は通常 PS4 ユーザー shader の virtual 実行で受理しない。プロファイル命令は guest が後で読む論理 counter を持つ場合だけモデル化し、観測可能な更新を省略しない。
- 正常終了、halt、待機、trap 要求、入力不正、未対応命令を別の結果で返す。検証は GCN 全行で format の有無・エンコード alias・route 分類のいずれかを照合し、IR 全行で経路と型を照合する。宣言単位の件数と、修飾・入力まで確かめた機能数を別に集計する。

### 明示 case の空欄の扱い

`4687afc9` の GCN 台帳では両方の明示 case が空なのは 165 宣言。VOPC 156 宣言と、下記の9宣言に分かれる。native のみの42宣言は整数 VOPC 37、`S_TRAP`、`S_INCPERFLEVEL`、`S_DECPERFLEVEL`、`S_TTRACEDATA`、`V_CLREXCP`。分類に literal case の有無を使わず、共有 decode も追う。

- VOPC は decode で `{幅, signed/unsigned/float, predicate, signaling, update_exec}` に正規化する。整数32/16 は指定幅に切って比較し、符号付きだけ sign-extend。浮動小数点は `{lt,eq,gt,unordered}` のうち既存 VOPC predicate が選ぶ集合を使い、反転条件には unordered の有無を含める。CMPS は任意 NaN、CMP は sNaN に invalid を記録するモデル。CMPX は同じ判定を EXEC に書き、inactive bits を復活させない。既存 VOPC と VOP3 の明示 mask 宛先の違いを ABI に保存する。F16、F64、signed/unsigned16、F32、signed/unsigned32 の各 group を同じ lowering 入口へ接続する。
- `S_GETREG_REGRD_B32` と `S_MOV_REGRD_B32` は REGRD 実体を供給する debug context がない普通の draw で `UnsupportedGuestState`。`S_RFE_B64`、`S_MOV_FED_B32`、`V_MOV_FED_B32` は trap/debug mode が必要な命令とし、通常ゲーム shader からは拒否する。`S_CBRANCH_CDBGSYS/CDBGUSER/CDBGSYS_OR_USER/CDBGSYS_AND_USER`、`MODE.DEBUG` および STATUS の `PRIV/TRAP_EN/TTRACE_EN/COND_DBG_SYS/COND_DBG_US` は非 debug queue では 0。`WAVE_PRIO` は `S_SETPRIO` が設定した wave priority を読む。`IN_TG` は workgroup invocation 数が64を超える場合だけ1。実行中の `IN_BARRIER/HALT/TRAP` も 0。debug queue では supplied flags がなければ拒否する。Retail profile の `STATUS.TRAP_EN=0` では有効な `S_TRAP` は ISA どおり NOP、trap ID 0 と上位予約 bits は拒否する。`STATUS.TTRACE_EN=0` では `S_TTRACEDATA` を無視する。perf level と trace はゲストに提示される実行 context が管理する場合にのみ記録・更新し、未提供なら unsupported。`V_CLREXCP` は下記の exception backing に接続する。
- `MODE.LOD_CLAMPED` は wave の sticky bit とし、texture sample の有効 LOD が sampler の min/max または画像 mip 数で丸められた時に立てる。shader LOD minimum clamp も同じ状態へ反映する。LOD Q8 の bias 加算は signed overflow を避ける飽和加算とし、sampler clamp 後の結果を変えない。`IMAGE_GET_LOD` の値問い合わせは texel access ではないため立てない。sample 全 lane の評価と trace 準備が成功してから反映する。`S_GETREG` は bit10単独と bit10–11 の範囲を読み、後者では retail `MODE.DEBUG=0` を合わせて返す。bit10だけを指定する `S_SETREG` は 0/1 を書き、0 で clear する。MODE の他の未実装 field と複合 field は引き続き拒否する。
- `S_MEMTIME` は virtual Workgroup の scheduler slot を 1 tick とする 64-bit clock を使う。各 scheduling slot で全 wave の値を一緒に進め、sleep 中も時間を進める。最初の tick は 0、budget checkpoint は per-wave ABI 値を保持する。単独 Wave の参照実行では実行した `Step` ごとに 1 tick 進める。この周波数は PS4 の cycle ではなく実機未照合の fallback profile。
- format 行なしの8宣言のうち `S_GETREG_REGRD_B32` と `S_MOV_REGRD_B32` は上記。`S_SETKILL` は SOPP、`V_CMP_LT_U16` は unsigned16 VOPC、`V_SUBREV_F16` は half reverse subtract、`V_LDEXP_F16` は half significand と signed exponent、legacy `LOG/EXP_F32` は既存 virtual evaluator の規則に写す。追加する decode は alias と raw format が現行 Liverpool の ISA モードで一致する場合だけ。同じ numeric opcode を別 ISA 世代から流用しない。

## 2. Wave64、ALU と浮動小数点

命令前のソース、EXEC/VCC/SCC、valid/definedness、旧宛先から読み、結果を一括公開する。スカラは wave ごとに一回、ベクタは命令固有のマスクを用いる。両半 wave にまたがる read、mask、carry は論理 lane 番号で処理する。命令が VGPR と VCC または EXEC を両方書くときに、先に片側を更新して後半の入力に使わない。

| 項目 | 初回実装の通常規則 | 判定用入力 |
| --- | --- | --- |
| MOVREL、動的 SGPR/VGPR | implicit base と M0 を decode で保存し、加算を拡張幅で実行。SGPR/VGPR の実際の割当上限で検査する。特殊レジスタへの回り込みなし。defined の範囲内だけ読む。非実行 lane と旧宛先を保持する。 | 自己 alias、最終レジスタ、上限+1、未定義 M0、空 EXEC。 |
| DPP | selector を論理 lane の permutation として 64-wide snapshot に適用。row/bank mask 外は宛先保持。範囲外は bound control に従いゼロ源または更新抑止。有効だが EXEC 外の source は既存 FI=0 の結果を維持し、FI=1 は valid/defined の値を読み出すモデルを採用。valid 外は FI で復活させない。VOPC/CMPX は比較マスクを旧 EXEC から作り、最後に VCC/EXEC を更新。 | lane 31/32、partial wave、FI 0/1、row/bank mask、旧値と carry の alias。 |
| SDWA | source の byte/word 抽出→符号拡張→許可された ABS/NEG→型付き ALU→許可された clamp/omod→destination field の PAD/SEXT/PRESERVE。FP16 は half 抽出後に MODE、FP32 は full-dword 入力から始める。32-bit 整数 carry は抽出・拡張後の値で計算し、dmask merge の影響を受けない。既存 decoder が予約とする selector は拒否。 | byte3 の `0x80`、負 carry、half1、FP32 NaN、PRESERVE で旧宛先が未定義。 |
| saveexec／fork／join／MODE | 既存 wave state を正本とし、saveexec の旧 EXEC copy・論理演算・SCC を同時更新。branch stack は wave ごと、先に実行する側は既存 ABI に合わせる。MODE 更新は次の命令から作用し、checkpoint に含める。 | 旧 EXEC と戻り先重複、空パス、ネスト、checkpoint 越しに MODE が変化。 |
| FP16/32/64 と packed byte | soft evaluator の入力 flush→演算→指定丸め→出力 flush を共通化。sqrt は型付き演算で、等価性が確認できる native のみ許可。その他は整数 significand の平方根と余りから一度丸める。`−0` は保存、負有限/`−∞` は canonical qNaN、正の∞はそのまま。NaN 入力は payload と符号を保持して quiet 化。packed byte は既存の MODE 変換と旧 byte merge を適用する。 | −∞、−0、最小 subnormal、丸め境界、`2.5` の round-even/round-up、NaN payload。 |
| RCP／RSQ／TRIG_PREOP | RCP/RSQ は既存 soft evaluator、追加の有限入力は soft divide / soft sqrt を用い、既存の approximation テーブルが正本の範囲は維持する。TRIG_PREOP は既存 π テーブルと exponent index で処理し、表外 index は wrap させない。 | significand 境界、subnormal、`−0`、π テーブルの先頭・末尾。 |
| SENDMSGHALT／SETKILL／CLREXCP | GS emit/cut/done など decode 済みのメッセージを一度記録してから停止。再開 PC はメッセージの次。SETKILL は wave の可変 bit に保存し、現在の EXEC や後続 VMEM を途中で消さない。FS export を組み立てる際の既存 kill/coverage 規則で消費する。CLREXCP は `TRAPSTS.EXCP[8:0]` を消去し、同じ範囲の S_GETREG が backing を読む。例外を起こし得る演算の個別ビットは未追跡なので、その後の read は拒否し、clear 後は既知のゼロとして読める。vector lane がない空 EXEC では lane 起因イベントとして unknown にしない。`TRAPSTS.EXCP_EN[18:12]`、EXCP_CYCLE と trap handler は未実装で、対応する register field は拒否する。 | SENDMSGHALT 再開で emit が一回、SETKILL 1→0 の store/export、clear の前後で status のみ変化。例外演算後の read 拒否と clear 後の read 成功。 |

### DIV の特殊値とスケーリング

三命令とも virtual を選ぶ。ABI の入力は命令に記録した S0/S1/S2、opcode 固有の mask 宛先、実行前 VCC。SCALE の SDST と FMAS が読む VCC は独立。入力 flush 後の raw bit で分類し、F32/F64 の型を維持する。

1. `SCALE` は既存の対応ケースを先に処理する。有限非ゼロの分母/分子で、S0 がそのどちらかと raw bit で一致する場合の拡張は、既存[候補の指数規則](gpu_candidate_execution_design.md#divfp-と-wave-状態)と ±32/±128 を採用する。複数条件が成立した場合は subnormal／低側の判定を先にする。scale 後の値を一度丸め、SDST は shift が非ゼロの lane を立てる。入力が 0/∞/NaN で既存 evaluator が結果を持たない形は、S0 を入力 MODE 適用後に渡し、NaN なら quiet 化して SDST をクリアする。この形の最終値は FIXUP が決める。未定義源や S0 の選択制約違反は拒否する。
2. `FMAS` は S0×S1+S2 の未丸め値を作り、VCC=1 の lane は既存 evaluator と同じ指数補正をしてから一度だけ丸める。VCC が未定義なら宛先を更新しない。SCALE の出力フラグを書いた SGPR pair を自動で読み替えない。
3. `FIXUP` は F32 の [ISA 優先順](gpu_guest_semantics_resolution.md#divide例外と-kill)を使う。F64 も同じ分類順をこのモデルで採用し、quiet bit/payload 幅は F64 のものを使う。NaN の優先は denominator。ただし numerator が sNaN なら numerator が優先。0/0 と ∞/∞ は canonical negative qNaN。分母 0 からの∞と分母∞からの 0 は `sign(S0) XOR sign(S1)`。分子∞は符号付き∞、分子0は符号付き0。後二形の符号は元の分子/分母の XOR。有限の nonzero 同士は S0 の値と符号を使い、S0 が NaN の場合のみ soft division の結果で補正する。出力 MODE と例外 bits を一度適用する。
4. 固定入力は alternate SDST と VCC に逆の mask、`S0=-1,S1=+0,S2=1`、分母/分子の異なる NaN payload、最小 subnormal、指数差の直前/直後、F32/F64 それぞれの VCC=0/1。PS4 との測定差は特殊値表の行で記録できるようにする。

## 3. メモリの順序、所有とアドレス

- LDS/GDS の幅別 load/store/atomic は、論理 lane 順の前に全対象の範囲・alignment・definedness を検証する。複数語 atomic は一つの address-range update。GDS append/consume は既存 counter と lane への予約番号を維持する。GDS 設定のない allocation を renderer 内で作り足さない。
- ordered count は `{queue, allocation, stage, counter-index}` をキーにする。Graphics の shader type bits は既存 LLVM 旧世代 encoding と現在の stage を照合し、VS/GS/PS をそれぞれ replay の cohort 生成順で登録する。同じ scope の参加者を発行時に列挙できる record 内で先に有効化する。次 record へ状態を引き継ぐのは PM4/GDS snapshot が同じ明示 allocation と初期値 backing を示す場合。M0 単独やホストの submit 順で state を再使用しない。
- `S_WAITCNT` は pre-GFX9 の三 threshold field（VM 4 bit、EXP 3 bit、LGKM 4 bit）のみを受理し、reserved bits は拒否する。`0x0f7f` は no-wait で NOP。その他の valid threshold は CPU/virtual の同期実行では即時完了、native では queue 深度 ABI がないため device-memory barrier で全 queue を保守的に drain する。これは guest threshold より強い待ちであり race の順序を変える可能性を持つ。`lgkmcnt(0)` の GDS drain 証明だけは既存 predecessor 分析を使い、VM/EXP threshold を GDS の drain と扱わない。GWS の signal と resource fence は別記録。
- off-chip LDS は `{resource_epoch,patch_slot,byte_stride}` と field offset で位置を決める。patch は LS/HS/TES の同じ invocation identity から引き、ring wrap は register が示す allocation 内で modulo を引く。epoch が違う古い definedness を再使用しない。予約した byte range を越える patch は transaction 前に拒否する。
- dynamic SRT は query 時の 64-bit guest address と raw bytes から descriptor を解決し、型・address span・sampler を照合する。read は今の render/dispatch snapshot の権威ある値、writable descriptor は逆変換可能な場合に限る。alias の判定は byte と image の `{mip,layer,aspect,texel,sample}` の物理位置で行う。複数 view で同じ byte を更新するなら一つの canonical backing に対し既存 ordered journal を使う。不一致サイズや不可逆変換は公開前に失敗させる。
- scope は LDS=group、GDS=明示 allocation の参加 waves、VMEM/image=指定 device/system。cooperative でホスト subgroup を越えるときは workgroup 記憶と一様 barrier。group 間は finite slice＋checkpoint＋必要な Vulkan barrier。未解決の system/host visibility は CPU と GPU の両方から同じメモリを管理できる既存同期点を要求する。GDS wave 31/32、別 queue、fallback rollback、snapshot 更新後の alias read を確認する。

## 4. Texture、gather、storage image

- CD cube は非 cube の固定 source と shared Q8 を拡張する。source の face を raw input から選び、その face の S/T と minor derivative を投影して Q8 を一回求める。tap の座標・face は各 lane 自身から計算し、face を跨ぐ tap は既存 cube seam helper に渡す。異 face quad でも「source face で求めた単一 LOD」を採用する。方向や face が無効なら全 quad の宛先を保持する。異色 face と異色 mip を独立に比較する。implicit cube LOD の候補実装は同じ source-face 方針で四 lane の方向を Q8 へ射影する。quad が異なる cube-array element にまたがる場合、または source 面の背面へ落ちる lane がある場合は quad 全体を拒否する。これは推定規則で、PS4 の選択 face と seam 近傍の導関数は未照合。
- Gather は `[DREF, bias/explicit LOD/gradients, coordinates, clamp, packed offset]` という固定並びを作らず、命令ごとの既存 VADDR prefix decoder を正本にし、dispatch 前の正規化構造体へ展開する。LZ は view mip 0、B は shader/sampler bias を加算、CL は CD と同じ下限、O は選んだ mip の footprint 座標に対する符号拡張済み整数 offset。gather の整数 mip は bias/clamp 適用後に最寄りへ丸め、tie は上。その後 view 範囲へ clamp。各 tap の address mode、format、compare を通して `(x,y+1),(x+1,y+1),(x+1,y),(x,y)` の順で返す。linear sample の混合値は使わない。native は operand と順序が一致する形に限る。それ以外は virtual。
- 2D/array/volume/cube の部分 view は LOD・layer を view 相対で計算し、tap ごとに backing 座標へ一回変換する。fixed/custom border は format decode の後に通常 tap と同じ型、half border は既存 address mode の外側 tap だけ border に置換する推定モデル。compare は tap ごと、通常 filter はその結果を blend。min/max reduction では寄与重みが非ゼロの tap の極値。integer は型を保った point/gather のみ。swizzle は最終の component mapping で一回適用する。
- storage store は dmask が指す field のみ更新し、guest byte へ decode の逆操作で格納。atomic の許可は raw 32/64-bit field が整列し、全 alias が同じ位置・幅を指す場合。R32 から複数成分 format へ広げるときも一つの field に限定する。圧縮、正規化された値への整数 atomic、逆変換できない view は拒否。戻り値が観測される重複は既存 ordered journal の順を使う。
- 受け入れ例は 2×2 `{10,20,30,40}`→`{30,40,20,10}`、別 mip が全て +100 の B/CL、O の負値、dref 同値、cube seam、各 view の最後の mip/slice、R32 atomic `7+2` で old=7/new=9。命令の二つ目の tap/field で失敗させても部分 writeback を公開しない。
