/**
 * lzllm Lightweight Bilingual Switcher (JA / EN)
 * Supports ?lang=en|ja query param and localStorage persistence.
 */
(() => {
  'use strict';

  const STORAGE_KEY = 'lzllm_lang';

  const DICT = {
    ja: {
      page_title: 'lzllm — 無損失圧縮 LLM ランタイム（Bit-Exact BF16）',
      nav_about: '概要',
      nav_install: 'インストール',
      nav_usage: '使い方',
      nav_benchmarks: '性能比較',
      nav_models: '対応モデル',

      hero_h1: 'フルモデルを、1ビットも削らず圧縮・推論。',
      hero_lead: '<strong>lzllm</strong> は BF16 の重みを<strong>無損失のまま圧縮して VRAM に常駐させ、その形式のまま推論する</strong> LLM ランタイムです。',
      hero_cta_install: 'インストールガイド',
      hero_cta_bench: '性能比較を見る',
      hero_meta_err: '精度誤差 <strong>Δ = 0.000000（ビット完全一致）</strong>',
      hero_meta_dec: 'デコード <strong>最大 2.18×（オフロード時 2.65×）</strong>',
      hero_meta_gpu: 'GPU <strong>AMD ROCm &amp; NVIDIA CUDA</strong>',

      tui_tab_braille: 'Braille 折畳',
      tui_tab_glyph: '記号グリフ (·∘•◉✦)',
      tui_tab_inline: 'インライン',
      tui_slider_label: '圧縮率',
      tui_pause: '❚❚ 一時停止',
      tui_play: '▶ 自動再生',
      tui_legend_sm: '<code>sm</code> 符号＋仮数 (8bit そのまま保持)',
      tui_legend_nib: '<code>nib</code> 指数部 (4bit 高密度化)',
      tui_legend_csr: '<code>CSR Escape</code> 外れ値指数 (100% 無欠損保存)',

      about_h2: 'lzllm とは？',
      about_desc: '通常の量子化（INT4 / INT8 など）は重みの情報を間引いてモデルサイズを縮めるため、わずかな精度劣化や外れ値の丸めが発生します。<code>lzllm</code> は BF16 モデルの指数部の偏りだけを利用し、<strong>元の重みとビット単位で完全一致する無損失圧縮</strong>のまま GPU 上で直接推論を行います。',
      about_c1_h3: '量子化なし・劣化ゼロ',
      about_c1_p: '伸長した重みは元の BF16 とビット単位で完全一致。非融合経路では Hugging Face <code>transformers</code> と貪欲デコード出力が1文字も違わず一致します。',
      about_c2_h3: '用途で選べる圧縮形式と balanced 配置',
      about_c2_p: '速度重視の <code>ZN4-RS</code>（約 1.30×、16×256 タイル）と、レーン長圧縮を備えた <code>EH v2</code>（最大 1.47×）を用意。<code>balanced</code> は予算に合わせて MoE エキスパートを層ごとに <code>EH v2</code> 化し、アテンションは高速な <code>ZN4-RS</code> のまま維持します。',
      about_c3_h3: '変換ゼロで即ロード＆デュアル PCIe オフロード',
      about_c3_p: 'ディスク上の safetensors と VRAM 配置が同一のため変換不要。複数 GPU 自動分割に加え、2 枚以上の GPU での dense オフロード時は 2 本の PCIe で並列転送し 1.5〜2.0× 高速化します。',

      why_h3: 'なぜ伸長処理が増えてもトークン出力が速くなるのか？',
      why_p: 'LLM のトークン生成（Decode）は <strong>VRAM 帯域が 100% ボトルネック</strong>で、GPU 演算コアの 90% 以上はデータ待ちで遊んでいます。<code>lzllm</code> はその空きコアの中で軽量な ZN4-RS 伸長を並列実行するため計算律速にならず、VRAM から読み込むバイト数が減った分だけ出力が高速化します。',
      why_base_label: '非圧縮 BF16（16.6 GiB）',
      why_base_ms: '約 35 ms / tok',
      why_base_mem: 'VRAM 読み込み 16.6 GiB（帯域 100% 飽和・ボトルネック）',
      why_base_comp: '演算',
      why_base_note: '← 演算コアの 90% 以上がデータ到着待ち（アイドル）',
      why_lz_label: 'ZN4-RS（14.2 GiB）',
      why_lz_ms: '<strong>約 16 ms / tok（最大 2.18×）</strong>',
      why_lz_mem: '圧縮データ読込（-23% + タイル最適化）',
      why_lz_comp: 'オンザフライ伸長 + 融合 GEMV（空きコアで隠蔽）',
      why_lz_saved: '待ち時間短縮 → 最大 2.18× 高速化',

      install_h2: 'インストール',
      install_desc: 'Linux x86_64 なら 1 行で入ります：<code>bash -c "$(curl -fsSL https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh)"</code>（GPU を判別して ROCm / CUDA のエンジン環境を作り、ビルド済みの Rust 製 <code>lzllm</code> コマンドを入れます）。コマンドは Rust 製の <code>lzllm</code> 1 つで、GPU の処理を行う Python のエンジン（<code>uv</code> で管理）は <code>lzllm</code> が自分で起動します。ソースから入れる場合は <code>uv sync</code> と <code>cargo build</code> を実行します。',
      install_copy: 'コピー',
      install_copied: 'コピー済み ✓',
      install_code_rocm: `<span class="c-dim"># 1. 依存パッケージを導入（初回のみ・AMD ROCm 7.2）</span>
<span class="c-prompt">$</span> uv sync <span class="c-flag">--extra rocm</span>

<span class="c-dim"># 2. Rust 製の lzllm コマンドをビルド</span>
<span class="c-prompt">$</span> cd rust &amp;&amp; cargo build <span class="c-flag">--release</span> &amp;&amp; cd ..

<span class="c-dim"># 3. 合成重みでカーネルのビット一致を確認（モデル不要）し、この PC を計測</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm selftest
<span class="c-prompt">$</span> ./rust/target/release/lzllm tune

<span class="c-dim"># 4. 対話 TUI を起動</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm`,
      install_code_cuda: `<span class="c-dim"># 1. 依存パッケージを導入（Ampere sm_80 以降の NVIDIA GPU が必須）</span>
<span class="c-prompt">$</span> uv sync <span class="c-flag">--extra cuda</span>
<span class="c-dim"># ※ R580 未満のドライバでは pyproject.toml の pytorch-cuda URL を cu126 に変更して uv lock</span>

<span class="c-dim"># 2. Rust 製の lzllm コマンドをビルド</span>
<span class="c-prompt">$</span> cd rust &amp;&amp; cargo build <span class="c-flag">--release</span> &amp;&amp; cd ..

<span class="c-dim"># 3. カーネル検証とこの PC の計測（~/.lzllm/hardware.json に保存）</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm selftest
<span class="c-prompt">$</span> ./rust/target/release/lzllm tune

<span class="c-dim"># 4. 対話 TUI を起動</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm`,
      install_code_rust: `<span class="c-dim"># lzllm はエンジン（Python）を自分で起動する。共有のエンジンを常駐させる場合（gpus / plan が約 0.1 秒）</span>
<span class="c-prompt">$</span> .venv/bin/python -m lzllm.serve &amp;
<span class="c-prompt">$</span> ./rust/target/release/lzllm`,
      install_note: 'データ保存先は <code>$LZLLM_HOME</code>（既定 <code>~/.lzllm</code>）。VRAM 利用上限は既定 85%（<code>LZLLM_GPU_MEM_FRACTION</code> で変更可能、画面出力なしのサーバーでは <code>0.95</code> 程度まで引き上げ可能）。複数 GPU オフロード並列化（<code>LZLLM_OFFLOAD_DUAL=1</code>）および <code>EH v2</code> レーン長圧縮（<code>LZLLM_EH_COMPACT=1</code>）は既定で有効です。',

      usage_h2: '使い方ガイド',
      usage_desc: '<code>lzllm</code> を引数なしで起動すると対話 TUI が開きます。通常の文章はロード中のモデルへ送信され、<code>/</code> で始まる行がコマンド（<code>/help</code>）として実行されます。',
      usage_tui_rust_h3: '起動ロゴ＆ライブ GPU 負荷表示付きインライン TUI',
      usage_tui_rust_p: 'まっさらな画面で始まり、終了するとシェルの画面を元に戻す Rust 製 TUI（下部の数行だけを再描画）。起動時の 3×3 ドットロゴとリアルタイム GPU 使用率／VRAM 表示を搭載し、<code>/export</code>・<code>/rm</code>・<code>/tune</code> まで同じ画面で行えます。',
      usage_tui_exp_h3: '予算圧縮（balanced）・完全復元・安全な削除',
      usage_tui_exp_p: '<code>/compress &lt;src&gt; balanced</code> で、この PC の GPU に載る最も速い組み合わせを自動で選んで無損失圧縮（<code>--budget GiB</code> で指定も可）。<code>/export --check</code> で元 safetensors の SHA-256 一致を検証でき、<code>/rm</code> は復元可能なソースのみ安全に削除します。',
      usage_wf_title: '基本ワークフロー（TUI）',
      usage_wf_keys: 'Tab / →: 補完 · ↑↓: 履歴 · ホイール / PgUp: スクロール · Esc / Ctrl+C: 停止 · Ctrl+D: 終了',
      usage_wf_code: `<span class="c-prompt">&gt;</span> /pull Qwen/Qwen3-8B
  <span class="c-sky">━━━━━━━━━━━━━━━━━━──────────</span>  64%  9.80 GiB / 15.26 GiB  412 MiB/s
<span class="c-prompt">&gt;</span> /estimate Qwen--Qwen3-8B
<span class="c-prompt">&gt;</span> /compress Qwen--Qwen3-8B <span class="c-flag">speed</span>                     <span class="c-dim"># speed (ZN4-RS) | capacity (EH v2) | none</span>
<span class="c-prompt">&gt;</span> /compress Qwen--Qwen3-30B-A3B <span class="c-flag">balanced</span>             <span class="c-dim"># GPU に載るよう MoE 層ごとに EH v2 化</span>
<span class="c-prompt">&gt;</span> /export Qwen--Qwen3-8B-speed <span class="c-flag">--check</span>               <span class="c-dim"># SHA-256 で元チェックポイントとのバイト一致を検証</span>
  <span class="c-ok">✓ identical to the source (sha256 verified)</span>
<span class="c-prompt">&gt;</span> /load Qwen--Qwen3-8B-speed <span class="c-flag">--gpus 1,0 --ctx 8192</span>
  <span class="c-dim">cuda:1   36 layers + embed, head          14.9 / 20.4 GiB</span>
  <span class="c-ok">✓ loaded Qwen--Qwen3-8B-speed (12s)</span>
<span class="c-prompt">&gt;</span> /set template.enable_thinking <span class="c-flag">false</span>
<span class="c-prompt">&gt;</span> 富士山の高さは？
富士山の高さは約3,776メートルです。…
<span class="c-dim">12 prompt tok @ 310 Tok/s · 45 tok @ </span><span class="c-sky">55.1 Tok/s</span>`,
      usage_th_tui: 'TUI コマンド',
      usage_th_desc: '内容',
      usage_tui_4: 'ソース・圧縮済みモデル一覧（方式・圧縮率・ZN4/EH/RAW 数・空き容量）、GPU・利用可能 VRAM、ヘルプを表示',
      usage_tui_1: 'Hugging Face から取得、またはローカルディレクトリを登録（不足トークナイザ補完）',
      usage_tui_2: '各方式のサイズ見積もり（<code>/tune</code> 後はこの PC での速さの順位も）・無損失圧縮（<code>speed</code> / <code>balanced [--budget GiB]</code> / <code>capacity</code> / <code>none</code>）',
      usage_tui_export: '元 safetensors をバイト単位で完全復元（<code>--check</code> で書込なし SHA-256 検証）',
      usage_tui_rm: '圧縮／ソースモデルを削除（消すものを表示して 1 回だけ確認。復元不能なソースは <code>--force</code> なしでは保護）',
      usage_tui_3: '配置計画の確認・指定順での GPU ロード（2 枚以上オフロード時はデュアル PCIe 並列転送）・アンロード',
      usage_tui_5: '<code>temperature</code>・<code>max_tokens</code>・<code>top_p</code>・<code>top_k</code>・<code>system</code>（Rust TUI は <code>seed</code>・<code>template.&lt;var&gt;</code> も対応）の設定、履歴消去、終了',
      usage_th_cli: 'CLI サブコマンド',
      usage_th_use: '用途',
      usage_cli_0: 'TUI 起動（既定）、モデル一覧（エンジン不要で約 10 ms）、GPU・利用可能 VRAM 確認',
      usage_cli_prep: 'モデル取得・ローカル登録・無損失圧縮（<code>speed</code> / <code>balanced [--budget-gb]</code> / <code>capacity</code> / <code>none</code>・<code>--name</code>）',
      usage_cli_export: '元 safetensors のバイト完全再構築・SHA-256 検証、安全なモデル削除',
      usage_cli_gguf: 'llama.cpp の GGUF（llama 系（Mistral を含む）・Qwen2 / Qwen3 / Qwen3-MoE・Gemma 3・Qwen3.5-MoE・Qwen4-MoE・GLM-4-MoE、Q2_K〜Q6_K / Q8_0 / Q5_1 / IQ4_XS / IQ4_NL）を登録し、そのまま実行（無損失圧縮の対象外）',
      usage_cli_1: 'GPU 配置・オフロード見積もり、端末チャットまたは単発プロンプト実行',
      usage_cli_2: 'Prefill / Decode（256 トークン連続）の実測ベンチマーク。<code>--at</code> で文脈のその位置での Decode も',
      usage_cli_api: 'OpenAI 互換の HTTP API（<code>/v1/chat/completions</code>・<code>/v1/completions</code>・<code>/v1/models</code>、ストリーム、<code>logprobs</code>、<code>tools</code>、<code>response_format</code>（JSON スキーマ）、<code>n</code>）。同時リクエストは 1 回の forward でまとめて decode。Ollama 互換の <code>/api/chat</code>・<code>/api/generate</code>・<code>/api/tags</code> にも対応。<code>openai</code> SDK・AnythingLLM・Open WebUI から利用可能',
      usage_cli_4: 'カーネルのビット一致検証（モデル不要）と、この PC の計測（GPU の順番・転送方式・方式の推奨、必要ならカーネル設定）',
      usage_tui_api: 'TUI と一緒に起動した OpenAI / Ollama 互換 API（既定 <code>127.0.0.1:8000</code>、<code>--api-port</code> / <code>--no-api</code>）の URL・<code>/health</code> の到達確認・リクエスト数・最後のエラー',
      usage_tui_tune: 'この PC を測って <code>~/.lzllm/hardware.json</code> に保存（GPU の順番・PCIe の転送方式・<code>/estimate</code> の方式の順位・未測定 GPU のカーネル設定に使用）',
      usage_cli_5: 'Rust フロントエンド用常駐デーモン起動、<code>transformers</code> とのテンプレート一致検証',

      bench_h2: '性能比較（実測値）',
      bench_desc: '<code>lzllm bench</code> による AMD（ROCm 7.2）および NVIDIA（CUDA 13.4）実機での定量比較です。すべて元の BF16 重みとビット単位で無損失一致しています。',
      bench_th_model: 'モデル（条件）',
      bench_th_gpu: 'GPU',
      bench_th_fmt: '方式',
      bench_grp_size: 'モデルサイズ (GiB)',
      bench_grp_tok: 'Decode (Tok/s)',
      bench_th_raw: '非圧縮',
      bench_th_comp: '圧縮後',
      bench_th_ratio: '倍率',
      bench_sec_single: '単一 GPU · 非圧縮 BF16 vs 圧縮 比較',
      bench_sec_more: '追加アーキテクチャ · MoE 実モデル実測値（圧縮実行）',
      bench_sub_off1024: 'ctx 1024 · オフロード',
      bench_sub_off4096: 'ctx 4096 · オフロード',
      bench_sub_tiny: '超小型参考値',
      bench_th_model2: 'モデル',
      bench_sub_q35_bal: 'Ornith-1.5 · 全40層 VRAM · balanced --budget-gb 44.4',
      bench_sub_q35_eh: 'Ornith-1.5 · 全40層 VRAM',
      bench_sub_q35_zn4: 'Ornith-1.5 · 4層オフロード',
      bench_sub_spec: '先読み（n-gram の下書き）',
      bench_sub_spec_note: '生成 384 トークン · 温度 0 · 入力を写さない文章では先読みなしの速度のまま · LZLLM_SPEC=0 で無効',
      bench_th_task: '作業',
      bench_th_spec_off: '先読みなし (Tok/s)',
      bench_th_spec_on: '先読みあり (Tok/s)',
      bench_th_accept: '受理率',
      bench_task_code: 'コードの書き換え',
      bench_task_summary: '引用つき要約',
      bench_task_story: '自由な物語',
      bench_sub_batch: '同時リクエスト（batched decode）',
      bench_sub_batch_note: 'それぞれ 256 トークン · greedy · 先読みなし · 合計 = 全トークン / prefill を含む経過時間 · LZLLM_BATCH=0 で無効',
      bench_th_reqs: 'リクエスト数',
      bench_th_total: '合計 (Tok/s)',
      bench_sub_t3: '長文品質検証（WikiText-2 · 2,048 トークン）',
      bench_sub_t3_note: '既定の融合カーネル実行で GPU 変更差（HF-B）と同水準を確認',
      bench_th_cfg: '実行構成',
      bench_th_kl: 'KL 平均 (nats)',
      bench_th_top1: 'top-1 一致率',
      bench_ppl_hfa: 'HF BF16 基準（R9700）',
      bench_ppl_hfb: 'HF BF16 別GPU参考（RX 7900 XTX）',
      bench_ppl_q35_zn4: '<code>ZN4-RS</code>（2 GPU · オフロード）',
      bench_ppl_q35_eh: '<code>EH v2</code>（2 GPU · 全層 VRAM）',
      bench_pill_218: '2.18× 高速化',
      bench_pill_169: '1.69× 高速化',
      bench_pill_265: '2.65× 高速化',
      bench_rtx_title: 'NVIDIA RTX 3070 (8 GiB) · Qwen3-4B（ctx 1024 · オフロード込み）',
      bench_raw_bf16_166: '非圧縮 BF16（16.6 GiB）',
      bench_rtx_zn4: 'ZN4-RS（5.8 GiB · 6層オフロード）',
      bench_rtx_eh: 'EH v2（5.3 GiB · 3層オフロード）',
      bench_rtx_raw: '非圧縮 BF16（7.5 GiB · 14層オフロード）',
      bench_note: '※ サイズ倍率は表内の実測 VRAM（Embedding 層・KV キャッシュ等を含む総量）に対する比です（重み単体の ZN4-RS 圧縮率は Qwen3-8B で 1.30×）。<code>balanced</code> はルーティングされる MoE エキスパートを層単位でレーン長圧縮版 <code>EH v2</code> へ切り替え、アテンションと <code>lm_head</code> を <code>ZN4-RS</code> に残すことで、Qwen3.5-MoE を全層 VRAM に収め 18.9 Tok/s（<code>EH v2</code> レーン長圧縮では Qwen3-30B-A3B も 38.6 GiB / 1.474× 見込）を実現します。2 枚以上の GPU での dense オフロード時はデュアル PCIe 並列転送（<code>LZLLM_OFFLOAD_DUAL=1</code>）により 1.5〜2.0× 高速化（Qwen2.5-14B・12 層オフロードで 2.7 → 5.4 Tok/s）。非圧縮では R9700 1 枚に収まらない Qwen2.5-14B（ctx 16384）も ZN4-RS では単体稼働し 26.7 Tok/s（2 枚・ctx 8192 で 34.8 Tok/s）。Prefill は伸長後に GEMM を行うため非圧縮比で約 0.6× となり、0.6B 級の極小モデルはカーネル起動コストが支配的になるため非圧縮の方が速くなります。',

      models_h2: '対応モデルと制限事項',
      models_desc: '主要な Dense モデルに加え、Qwen3-MoE / Qwen3.5-MoE（Gated DeltaNet + MoE）/ Qwen4-MoE / Mixtral の MoE モデル（BF16 重み）に対応しています。',
      models_c1_h3: '対応アーキテクチャ（Dense 8系統 + MoE 3系統）',
      models_c1_p: 'Dense モデルと MoE モデル（専門家ホストオフロード・grouped GEMV 対応）をロード・無損失圧縮できます。',
      models_c2_h3: '実モデルの重みで推論・一致検証済み',
      models_c2_p: '実モデルの重みを用いて HF <code>transformers</code> とのビット一致（<code>FUSED_MAX_M=0</code>）・長文 PPL/KL・オフロードを検証済みです。',
      models_c3_h3: '全アーキテクチャ単体テスト &amp; テンプレート一致',
      models_c3_p: '小型モデルによる HF ビット一致テスト（9 構成・計 87 項目：Llama・Qwen3・Granite・SmolLM3・OLMo-2・Qwen3-MoE・Mixtral・Gemma 3）を通過。Rust フロントエンドのテンプレート展開も 17 構成で <code>transformers</code> と完全一致しています。',
      models_c4_h3: '動作要件・現在の制限',
      models_lim_1: '<strong>GPU 要件：</strong>AMD ROCm 7.2（gfx1100 / gfx1201 検証済）、または NVIDIA Ampere（sm_80）以降の BF16 対応 GPU',
      models_lim_2: '<strong>追加アーキテクチャ：</strong>Gemma 3 / OLMo-2 / Granite / SmolLM3 / Muse-Glimmer は融合 ops 未適用のため既存 4 系統より低速（Muse-Glimmer はテキストのみ）。Granite・SmolLM3・Mixtral・Gemma 3 (4B+) は小型モデルでの検証のみ',
      models_lim_3: '<strong>未対応・備考：</strong><code>llama3</code> / <code>yarn</code> / Gemma 3 linear 以外の RoPE スケーリング（dynamic、LongRoPE 等）は未実装。Embedding 層は幅が 256 の倍数なら <code>ZN4-RS</code> で圧縮（それ以外は非圧縮）',
      models_lim_4: '<strong>GGUF（llama.cpp、付属機能）：</strong>本体は BF16 の無損失圧縮で、GGUF は互換のための付属機能（既存の対応を保守し、拡張はしない）。llama 系（Mistral を含む）・Qwen2 / Qwen3 / Qwen3-MoE・Gemma 3・Qwen3.5-MoE・Qwen4-MoE・GLM-4-MoE の Q2_K〜Q8_0 / IQ4_XS / IQ4_NL を <code>lzllm import-gguf</code> で登録し、量子化済みのまま実行（無損失圧縮の対象外）。Llama 3.3 70B Q4_K_M が R9700 + RX 7900 XTX の VRAM に収まり 8.2 Tok/s、Qwen4-35B-A3B Q4_K_M は R9700 で 13.8 Tok/s、GLM-4.5-Air（106B）Q2_K は 2 枚で 16.6 Tok/s',
    },

    en: {
      page_title: 'lzllm — Lossless Compressed LLM Runtime (Bit-Exact BF16)',
      nav_about: 'Overview',
      nav_install: 'Install',
      nav_usage: 'Usage',
      nav_benchmarks: 'Benchmarks',
      nav_models: 'Models',

      hero_h1: 'Compress full models without dropping a single bit.',
      hero_lead: '<strong>lzllm</strong> is an LLM runtime that <strong>losslessly compresses BF16 weights directly in VRAM and runs inference in that compressed format</strong>—with zero quantization loss.',
      hero_cta_install: 'Install Guide',
      hero_cta_bench: 'View Benchmarks',
      hero_meta_err: 'Bit Error <strong>Δ = 0.000000 (Bit-Exact)</strong>',
      hero_meta_dec: 'Decode <strong>up to 2.18× (2.65× w/ offload)</strong>',
      hero_meta_gpu: 'GPUs <strong>AMD ROCm &amp; NVIDIA CUDA</strong>',

      tui_tab_braille: 'Braille Fold',
      tui_tab_glyph: 'Glyph Matrix (·∘•◉✦)',
      tui_tab_inline: 'Inline',
      tui_slider_label: 'Compress',
      tui_pause: '❚❚ Pause',
      tui_play: '▶ Auto Play',
      tui_legend_sm: '<code>sm</code> Sign + Mantissa (8-bit kept untouched)',
      tui_legend_nib: '<code>nib</code> Exponent (4-bit packed)',
      tui_legend_csr: '<code>CSR Escape</code> Outlier exponents (100% preserved)',

      about_h2: 'What is lzllm?',
      about_desc: 'Conventional quantization (INT4 / INT8) shrinks models by discarding precision and clipping outliers. <code>lzllm</code> exploits exponent locality in BF16 weights to achieve <strong>100% bit-exact lossless compression</strong> and runs fused GPU kernels directly on the compressed representation.',
      about_c1_h3: 'Zero Quantization, Zero Degradation',
      about_c1_p: 'Decompressed weights match original BF16 bit-for-bit. On the non-fused path, greedy decode output matches Hugging Face <code>transformers</code> identically.',
      about_c2_h3: 'ZN4-RS, Compact EH v2 & Balanced Policy',
      about_c2_p: 'Choose <code>ZN4-RS</code> for speed (~1.30×, 16×256 tiled) or compact <code>EH v2</code> (up to 1.47× on MoE with compact lane lengths). <code>balanced</code> switches routed MoE experts to <code>EH v2</code> per layer while keeping dense attention &amp; <code>lm_head</code> in fast <code>ZN4-RS</code>.',
      about_c3_h3: 'Zero-Copy Load & Dual-PCIe Offload',
      about_c3_p: 'On-disk safetensors match the exact VRAM layout with zero load-time conversion. Supports multi-GPU pipeline split plus dual-PCIe parallel host offloading on 2+ GPUs (1.5×–2.0× faster offloaded dense decode).',

      why_h3: 'Why is token generation faster even with decompression?',
      why_p: 'LLM token generation (Decode) is <strong>100% memory-bandwidth bound</strong>—over 90% of GPU compute cores sit idle waiting for weights from VRAM. <code>lzllm</code> hides lightweight ZN4-RS bit-decoding inside those idle cores, so compute never bottlenecks while reading fewer bytes from VRAM speeds up token output directly.',
      why_base_label: 'Uncompressed BF16 (16.6 GiB)',
      why_base_ms: '~35 ms / tok',
      why_base_mem: 'VRAM Read 16.6 GiB (100% Bandwidth Bottleneck)',
      why_base_comp: 'Compute',
      why_base_note: '← 90%+ of GPU compute cores sit idle waiting for VRAM',
      why_lz_label: 'ZN4-RS (14.2 GiB)',
      why_lz_ms: '<strong>~16 ms / tok (up to 2.18×)</strong>',
      why_lz_mem: 'Compressed Read (-23% + Tiled Layout)',
      why_lz_comp: 'On-the-fly Decode + Fused GEMV (Hidden in idle cores)',
      why_lz_saved: 'Saved wait time → up to 2.18× faster',

      install_h2: 'Installation',
      install_desc: 'On Linux x86_64, install with one line: <code>bash -c "$(curl -fsSL https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh)"</code> (detects the GPU, sets up the ROCm / CUDA environment, and adds the prebuilt Rust TUI). From source, Python dependencies are managed with <code>uv</code>. Both AMD (ROCm) and NVIDIA (CUDA) are supported, along with a fast Rust CLI and inline TUI frontend.',
      install_copy: 'Copy',
      install_copied: 'Copied ✓',
      install_code_rocm: `<span class="c-dim"># 1. Install dependencies (first time only, AMD ROCm 7.2)</span>
<span class="c-prompt">$</span> uv sync <span class="c-flag">--extra rocm</span>

<span class="c-dim"># 2. Build the Rust lzllm command</span>
<span class="c-prompt">$</span> cd rust &amp;&amp; cargo build <span class="c-flag">--release</span> &amp;&amp; cd ..

<span class="c-dim"># 3. Verify bit-exact kernel correctness on synthetic weights (no model needed), then measure this machine</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm selftest
<span class="c-prompt">$</span> ./rust/target/release/lzllm tune

<span class="c-dim"># 4. Launch interactive TUI</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm`,
      install_code_cuda: `<span class="c-dim"># 1. Install dependencies (NVIDIA Ampere sm_80 or newer required)</span>
<span class="c-prompt">$</span> uv sync <span class="c-flag">--extra cuda</span>
<span class="c-dim"># Note: On drivers older than R580, change pytorch-cuda URL in pyproject.toml to cu126 and run uv lock</span>

<span class="c-dim"># 2. Build the Rust lzllm command</span>
<span class="c-prompt">$</span> cd rust &amp;&amp; cargo build <span class="c-flag">--release</span> &amp;&amp; cd ..

<span class="c-dim"># 3. Verify kernels and measure this machine (saved to ~/.lzllm/hardware.json)</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm selftest
<span class="c-prompt">$</span> ./rust/target/release/lzllm tune

<span class="c-dim"># 4. Launch interactive TUI</span>
<span class="c-prompt">$</span> ./rust/target/release/lzllm`,
      install_code_rust: `<span class="c-dim"># lzllm starts the (Python) engine itself. Optional: keep a shared engine running (~0.1s gpus / plan)</span>
<span class="c-prompt">$</span> .venv/bin/python -m lzllm.serve &amp;
<span class="c-prompt">$</span> ./rust/target/release/lzllm`,
      install_note: 'Models are stored under <code>$LZLLM_HOME</code> (default <code>~/.lzllm</code>). Default VRAM cap is 85% (<code>LZLLM_GPU_MEM_FRACTION</code>, e.g. <code>0.95</code> on headless servers). Dual-PCIe parallel offload (<code>LZLLM_OFFLOAD_DUAL=1</code>) and compact <code>EH v2</code> lane lengths (<code>LZLLM_EH_COMPACT=1</code>) are enabled by default.',

      usage_h2: 'Usage Guide',
      usage_desc: 'Running <code>lzllm</code> with no arguments opens the interactive TUI. Plain text goes to the loaded model; lines starting with <code>/</code> execute commands (<code>/help</code>).',
      usage_tui_rust_h3: 'Inline TUI with Live GPU Stats',
      usage_tui_rust_p: 'The Rust TUI opens on a clean screen, brings the shell\'s screen back on exit, and redraws only the bottom rows. It shows the 3×3 dot startup banner and live per-GPU utilization/VRAM, and runs <code>/export</code>, <code>/rm</code> and <code>/tune</code> in the same screen.',
      usage_tui_exp_h3: 'Budget Compression (balanced), Export & Safe RM',
      usage_tui_exp_p: '<code>/compress &lt;src&gt; balanced</code> picks the fastest mix that fits the GPUs on this machine (or give <code>--budget GiB</code>). <code>/export --check</code> verifies byte-for-byte SHA-256 against source safetensors, and <code>/rm</code> protects non-restorable sources unless <code>--force</code> is given.',
      usage_wf_title: 'Basic Workflow (TUI)',
      usage_wf_keys: 'Tab / →: Complete · ↑↓: History · Wheel / PgUp: Scroll · Esc / Ctrl+C: Stop · Ctrl+D: Quit',
      usage_wf_code: `<span class="c-prompt">&gt;</span> /pull Qwen/Qwen3-8B
  <span class="c-sky">━━━━━━━━━━━━━━━━━━──────────</span>  64%  9.80 GiB / 15.26 GiB  412 MiB/s
<span class="c-prompt">&gt;</span> /estimate Qwen--Qwen3-8B
<span class="c-prompt">&gt;</span> /compress Qwen--Qwen3-8B <span class="c-flag">speed</span>                     <span class="c-dim"># speed (ZN4-RS) | capacity (EH v2) | none</span>
<span class="c-prompt">&gt;</span> /compress Qwen--Qwen3-30B-A3B <span class="c-flag">balanced</span>             <span class="c-dim"># fit the GPUs here (MoE experts -&gt; EH v2 per layer)</span>
<span class="c-prompt">&gt;</span> /export Qwen--Qwen3-8B-speed <span class="c-flag">--check</span>               <span class="c-dim"># Verify byte-for-byte SHA-256 match with source</span>
  <span class="c-ok">✓ identical to the source (sha256 verified)</span>
<span class="c-prompt">&gt;</span> /load Qwen--Qwen3-8B-speed <span class="c-flag">--gpus 1,0 --ctx 8192</span>
  <span class="c-dim">cuda:1   36 layers + embed, head          14.9 / 20.4 GiB</span>
  <span class="c-ok">✓ loaded Qwen--Qwen3-8B-speed (12s)</span>
<span class="c-prompt">&gt;</span> /set template.enable_thinking <span class="c-flag">false</span>
<span class="c-prompt">&gt;</span> How tall is Mount Fuji?
Mount Fuji is approximately 3,776 meters tall...
<span class="c-dim">12 prompt tok @ 310 Tok/s · 45 tok @ </span><span class="c-sky">55.1 Tok/s</span>`,
      usage_th_tui: 'TUI Command',
      usage_th_desc: 'Description',
      usage_tui_4: 'List sources &amp; compressed models (policy, ratio, ZN4/EH/RAW counts, free disk), inspect GPUs, or show help',
      usage_tui_1: 'Download from Hugging Face or register a local directory (fetches missing tokenizer)',
      usage_tui_2: 'Estimate compressed sizes (ranked by predicted speed on this machine after <code>/tune</code>) or compress (<code>speed</code> / <code>balanced [--budget GiB]</code> / <code>capacity</code> / <code>none</code>)',
      usage_tui_export: 'Rebuild source checkpoint byte-for-byte (<code>--check</code> verifies SHA-256 without writing)',
      usage_tui_rm: 'Delete compressed or source models (protects non-restorable sources without <code>--force</code>)',
      usage_tui_3: 'Inspect placement plan, load across GPUs in fill order (automatic dual-PCIe offload on 2+ GPUs), or unload',
      usage_tui_5: 'Configure <code>temperature</code>, <code>max_tokens</code>, <code>top_p</code>, <code>top_k</code>, <code>system</code> (Rust TUI also supports <code>seed</code>, <code>template.&lt;var&gt;</code>); reset/clear/quit',
      usage_th_cli: 'CLI Subcommand',
      usage_th_use: 'Purpose',
      usage_cli_0: 'Launch TUI (default), list models (~10 ms, no engine needed), inspect GPUs &amp; usable VRAM',
      usage_cli_prep: 'Download, register local models, or compress (<code>speed</code> / <code>balanced [--budget-gb]</code> / <code>capacity</code> / <code>none</code>, <code>--name</code>)',
      usage_cli_export: 'Rebuild original safetensors byte-for-byte with SHA-256 check, or safely remove models',
      usage_cli_gguf: 'Register a llama.cpp GGUF file (llama family incl. Mistral, Qwen2 / Qwen3 / Qwen3-MoE, Gemma 3, Qwen3.5-MoE, Qwen4-MoE, GLM-4-MoE; Q2_K–Q6_K / Q8_0 / Q5_1 / IQ4_XS / IQ4_NL) and run it as is (not losslessly compressed)',
      usage_cli_1: 'Inspect GPU/offload placement, or run chat / one-shot prompt',
      usage_cli_2: 'Benchmark prefill &amp; continuous 256-token decode throughput; <code>--at</code> adds decode at those context positions',
      usage_cli_api: 'OpenAI-compatible HTTP API (<code>/v1/chat/completions</code>, <code>/v1/completions</code>, <code>/v1/models</code>, streaming, <code>logprobs</code>, <code>tools</code>, <code>response_format</code> JSON schema, <code>n</code>); concurrent requests decode together in one forward. Ollama-compatible <code>/api/chat</code>, <code>/api/generate</code>, <code>/api/tags</code> too. For the <code>openai</code> SDK, AnythingLLM, Open WebUI and more',
      usage_cli_4: 'Verify bit-exact kernel correctness (no model files needed) and measure this machine (GPU order, offload streaming, policy ranking; kernel configs where needed)',
      usage_tui_api: 'The OpenAI- and Ollama-compatible API started with the TUI (default <code>127.0.0.1:8000</code>, <code>--api-port</code> / <code>--no-api</code>): URL, live <code>/health</code> check, requests, last error',
      usage_tui_tune: 'Measure this machine into <code>~/.lzllm/hardware.json</code> (GPU order, PCIe offload streaming, <code>/estimate</code> policy ranking, kernel configs for unmeasured GPUs)',
      usage_cli_5: 'Run background engine daemon for Rust frontend, or verify <code>transformers</code> template parity',

      bench_h2: 'Benchmarks (Measured)',
      bench_desc: 'Quantitative comparison from <code>lzllm bench</code> on AMD (ROCm 7.2) and NVIDIA (CUDA 13.4) hardware. All compressed runs are bit-exact lossless against original BF16 weights.',
      bench_th_model: 'Model (Config)',
      bench_th_gpu: 'GPU',
      bench_th_fmt: 'Format',
      bench_grp_size: 'Model Size (GiB)',
      bench_grp_tok: 'Decode (Tok/s)',
      bench_th_raw: 'Raw',
      bench_th_comp: 'Compressed',
      bench_th_ratio: 'Ratio',
      bench_sec_single: 'Single-GPU · Uncompressed BF16 vs Compressed',
      bench_sec_more: 'Additional Architectures & MoE Real-Model Runs (Compressed)',
      bench_sub_off1024: 'ctx 1024 · offload',
      bench_sub_off4096: 'ctx 4096 · offload',
      bench_sub_tiny: 'tiny model ref.',
      bench_th_model2: 'Model',
      bench_sub_q35_bal: 'Ornith-1.5 · All 40 layers VRAM · balanced --budget-gb 44.4',
      bench_sub_q35_eh: 'Ornith-1.5 · All 40 layers VRAM',
      bench_sub_q35_zn4: 'Ornith-1.5 · 4 layers offloaded',
      bench_sub_spec: 'Speculative Decoding (n-gram drafts)',
      bench_sub_spec_note: '384 generated tokens · temperature 0 · text that does not copy its input stays at plain speed · LZLLM_SPEC=0 disables',
      bench_th_task: 'Task',
      bench_th_spec_off: 'Plain (Tok/s)',
      bench_th_spec_on: 'Speculative (Tok/s)',
      bench_th_accept: 'Accepted',
      bench_task_code: 'Rewrite code',
      bench_task_summary: 'Summarize with quotes',
      bench_task_story: 'Free story',
      bench_sub_batch: 'Concurrent requests (batched decode)',
      bench_sub_batch_note: '256 tokens each · greedy · no speculative decoding · total = all tokens / wall time incl. prefill · LZLLM_BATCH=0 disables',
      bench_th_reqs: 'Requests',
      bench_th_total: 'Total (Tok/s)',
      bench_sub_t3: 'Long-Context Quality (WikiText-2 · 2,048 Tokens)',
      bench_sub_t3_note: 'Default fused kernels match standard cross-GPU BF16 variance (HF-B)',
      bench_th_cfg: 'Configuration',
      bench_th_kl: 'Mean KL (nats)',
      bench_th_top1: 'Top-1 Match',
      bench_ppl_hfa: 'HF BF16 Baseline (R9700)',
      bench_ppl_hfb: 'HF BF16 Cross-GPU Ref (RX 7900 XTX)',
      bench_ppl_q35_zn4: '<code>ZN4-RS</code> (2 GPUs · offload)',
      bench_ppl_q35_eh: '<code>EH v2</code> (2 GPUs · all VRAM)',
      bench_pill_218: '2.18× Faster',
      bench_pill_169: '1.69× Faster',
      bench_pill_265: '2.65× Faster',
      bench_rtx_title: 'NVIDIA RTX 3070 (8 GiB) · Qwen3-4B (ctx 1024 · w/ Host Offload)',
      bench_raw_bf16_166: 'Uncompressed BF16 (16.6 GiB)',
      bench_rtx_zn4: 'ZN4-RS (5.8 GiB · 6 layers offloaded)',
      bench_rtx_eh: 'EH v2 (5.3 GiB · 3 layers offloaded)',
      bench_rtx_raw: 'Uncompressed BF16 (7.5 GiB · 14 layers offloaded)',
      bench_note: 'Note: Size Ratio is total measured VRAM ratio including embeddings &amp; KV cache (weights-only ZN4-RS ratio is 1.30× on Qwen3-8B). The read-weighted <code>balanced</code> policy switches routed MoE experts per layer to compact <code>EH v2</code> while keeping attention &amp; <code>lm_head</code> in <code>ZN4-RS</code>, fitting all 40 layers of Qwen3.5-MoE in VRAM at 18.9 Tok/s (compact <code>EH v2</code> also shrinks Qwen3-30B-A3B to an estimated 38.6 GiB / 1.474×). For multi-GPU dense offloading, dual-PCIe parallel streaming (<code>LZLLM_OFFLOAD_DUAL=1</code>) speeds up decode by 1.5×–2.0× (Qwen2.5-14B, 12 offloaded layers: 2.7 → 5.4 Tok/s). Qwen2.5-14B (ctx 16384), which overflows one R9700 uncompressed, fits on one GPU with ZN4-RS at 26.7 Tok/s (34.8 Tok/s across 2 GPUs at ctx 8192). Prefill runs decompress-then-GEMM (~0.6× raw), and tiny 0.6B models are launch-overhead bound.',

      models_h2: 'Supported Models & Limitations',
      models_desc: 'Supports major dense models plus MoE architectures including Qwen3-MoE, Qwen3.5-MoE (Gated DeltaNet + MoE), Qwen4-MoE, and Mixtral in BF16 precision.',
      models_c1_h3: 'Supported Architectures (8 Dense + 3 MoE Families)',
      models_c1_p: 'Load and losslessly compress dense and MoE models (with grouped GEMV and pinned host-memory expert offloading).',
      models_c2_h3: 'Real-Weight Hardware-Verified Models',
      models_c2_p: 'Verified on real model checkpoints for bit-exact HF <code>transformers</code> parity (<code>FUSED_MAX_M=0</code>), long-context PPL/KL, and offloading.',
      models_c3_h3: 'Architecture Parity & Rust Template Tests',
      models_c3_p: 'Passed 87 bit-exact HF parity checks across 9 synthetic model architectures (Llama, Qwen3, Granite, SmolLM3, OLMo-2, Qwen3-MoE, Mixtral, Gemma 3). Rust frontend chat templates match <code>transformers</code> across 17 configurations.',
      models_c4_h3: 'Requirements & Current Limits',
      models_lim_1: '<strong>GPU Requirements:</strong> AMD ROCm 7.2 (verified on gfx1100 / gfx1201) or NVIDIA Ampere (sm_80+) with BF16 support',
      models_lim_2: '<strong>Added Architectures:</strong> Gemma 3, OLMo-2, Granite, SmolLM3 and Muse-Glimmer (text only) do not yet use fused RMSNorm/RoPE ops. Granite, SmolLM3, Mixtral, and Gemma 3 (4B+) are verified on synthetic models only so far',
      models_lim_3: '<strong>Not Yet Supported:</strong> RoPE scaling beyond <code>llama3</code>, <code>yarn</code> &amp; Gemma 3 linear (e.g., dynamic, LongRoPE). Embedding layers are compressed with <code>ZN4-RS</code> when their width is a multiple of 256 (otherwise kept uncompressed)',
      models_lim_4: '<strong>GGUF (llama.cpp, auxiliary):</strong> lzllm\'s core is lossless BF16 compression; GGUF is an auxiliary compatibility feature (maintained, not extended). Llama-family (incl. Mistral), Qwen2 / Qwen3 / Qwen3-MoE, Gemma 3, Qwen3.5-MoE, Qwen4-MoE and GLM-4-MoE Q2_K–Q8_0 / IQ4_XS / IQ4_NL files register with <code>lzllm import-gguf</code> and run quantized as is (not losslessly compressed). Llama 3.3 70B Q4_K_M fits in R9700 + RX 7900 XTX VRAM at 8.2 Tok/s; Qwen4-35B-A3B Q4_K_M runs at 13.8 Tok/s on R9700; GLM-4.5-Air (106B) Q2_K at 16.6 Tok/s on both GPUs',
    },
  };

  function getInitialLang() {
    const param = new URLSearchParams(window.location.search).get('lang');
    if (param === 'en' || param === 'ja') return param;
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === 'en' || saved === 'ja') return saved;
    } catch {
      // ignore storage errors
    }
    return 'ja';
  }

  let currentLang = getInitialLang();

  function applyLang(lang) {
    currentLang = lang === 'en' ? 'en' : 'ja';
    const table = DICT[currentLang];
    document.documentElement.lang = currentLang;
    document.title = table.page_title;

    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const key = el.dataset.i18n;
      if (table[key] !== undefined) el.textContent = table[key];
    });

    document.querySelectorAll('[data-i18n-html]').forEach((el) => {
      const key = el.dataset.i18nHtml;
      if (table[key] !== undefined) el.innerHTML = table[key];
    });

    document.querySelectorAll('[data-lang-btn]').forEach((btn) => {
      btn.classList.toggle('is-active', btn.dataset.langBtn === currentLang);
    });

    try {
      localStorage.setItem(STORAGE_KEY, currentLang);
    } catch {
      // ignore
    }

    window.lzllmI18n = {
      lang: currentLang,
      t: (key) => (DICT[currentLang] && DICT[currentLang][key]) || key,
      setLang: applyLang,
    };
    window.dispatchEvent(new CustomEvent('lzllm:langchange', { detail: { lang: currentLang } }));
  }

  window.lzllmI18n = {
    lang: currentLang,
    t: (key) => (DICT[currentLang] && DICT[currentLang][key]) || key,
    setLang: applyLang,
  };

  window.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-lang-btn]').forEach((btn) => {
      btn.addEventListener('click', () => applyLang(btn.dataset.langBtn));
    });
    applyLang(currentLang);
  });
})();
