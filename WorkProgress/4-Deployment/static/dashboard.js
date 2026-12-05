const translations = {
  en: {
    workspace: "WORKSPACE", overview: "Overview", liveConsole: "Live console",
    localOnly: "Local machine only", projectWorkspace: "PROJECT WORKSPACE",
    darkTheme: "☾ Dark theme", lightTheme: "☀ Light theme",
    deploymentStarting: "Starting the chat website. This tab will open when it is ready.",
    deploymentPopupBlocked: "Popup blocked. Use the deployment URL once the chat website is ready.",
    deploymentFailed: "Chat website did not start. Check the console output.",
    trainingStudio: "Training studio", trainingStudioLabel: "TRAINING STUDIO", connectedLocal: "Connected · Local",
    modelLifecycle: "MODEL LIFECYCLE", welcomeTitle: "Train and deploy Small-LLM, one stage at a time.",
    welcomeCopy: "Each stage has its own page, explained settings, live logs, and controls.",
    cpuUsage: "CPU USAGE", hostProcessor: "Host processor", memoryUsage: "MEMORY", gpuUsage: "GPU",
    gpuUnavailable: "NVIDIA GPU telemetry unavailable", activeJob: "ACTIVE JOB", idle: "Idle",
    noWorkflowRunning: "No workflow running", pipeline: "PIPELINE", chooseStage: "Choose a stage",
    stagePageNote: "Open a stage to edit its settings and run it", configureStage: "Configure stage →",
    configVersions: "v1.0 / v1.5 configurations", configurationVersion: "Configuration",
    legacyConfiguration: "v1.0 (legacy)", v15Configuration: "v1.5",
    configurationSource: "Separate files in Configs/",
    discardConfigurationChanges: "Discard unsaved settings and switch configuration?",
    crawlerTitle: "Web crawler", crawlerCopy: "Collect and prepare public-domain text.",
    pretrainingTitle: "GPT pretraining", pretrainingCopy: "Train the base model on the text corpus.",
    pretrainingV15Title: "GPT v1.5 pretraining", pretrainingV15Copy: "Train the separate v1.5 model on the binary dataset.",
    sftTitle: "Supervised fine-tuning", sftCopy: "Teach the model from instruction examples.",
    sftV15Title: "SFT v1.5", sftV15Copy: "Fine-tune a completed v1.5 model.",
    rlhfTitle: "Human feedback (RLHF)", rlhfCopy: "Collect preferences, train a reward model, then run PPO.",
    deploymentTitle: "Deployment", deploymentCopy: "Launch the chat website with a selected model.",
    execution: "EXECUTION", currentRun: "Current run", stop: "Stop",
    inputPlaceholder: "Type a response for the running workflow...", send: "Send",
    inputHint: "Answer prompts such as checkpoint saving, crawler cleanup, or preference labels.",
    runStage: "Run this stage", resumeStage: "Resume latest", confirmResume: "Resume the latest v1.5 checkpoint?",
    stageSettings: "STAGE SETTINGS", customizeStage: "Customize this stage",
    stageSettingsHelp: "These settings apply only to this stage. Changes take effect on the next run.",
    saveChanges: "Save changes", aboutStage: "ABOUT THIS STAGE", stageOutput: "OUTPUT",
    helpfulTip: "HELPFUL TIP", footerLocal: "Small-LLM Training Studio · Runs locally on this machine",
    backToTop: "Back to top ↑", backToOverview: "← Back to overview",
    running: "Running", stopping: "Stopping", completed: "Completed", failed: "Failed", stopped: "Stopped",
    inputSent: "Input sent to workflow.", configSaved: "Stage settings saved.",
    configLoaded: "Stage settings loaded.", runStarted: "Workflow started.", stopRequested: "Stop requested.",
    confirmRun: "Start this workflow?", logWaiting: "Start this stage to stream its output here.",
    logEmpty: "No output was recorded for this run.", configUnavailable: "Could not load stage settings.",
    noGpu: "No NVIDIA GPU found", loading: "Loading…", validationError: "Check the setting values.",
    saveError: "Could not save stage settings.", overviewInfo: "Choose a pipeline stage from the sidebar to see its settings and controls.",
    aboutCrawler: "Collects public-domain text from Wikisource and Project Gutenberg. Staged text can be cleaned and optionally filtered with Gemini after stopping the crawler.",
    crawlerTip: "Gemini filtering needs GEMINI_API_KEY and GEMINI_MODEL in the project .env file. Keep request delays respectful of the source sites.",
    aboutPretraining: "Trains a GPT base model from UTF-8 text files in the configured corpus and saves the first checkpoint.",
    pretrainingTip: "Start with a small epoch count and batch size to estimate memory use before a long run.",
    aboutPretrainingV15: "Trains the independent tied-weight v1.5 model from the binary dataset. It does not update the legacy SFT or deployment models.",
    pretrainingV15Tip: "A new run starts from scratch and will not overwrite checkpoints. Use Resume latest after stopping; updates since the last checkpoint are lost. Keep the dashboard running.",
    aboutSft: "Fine-tunes the pretrained checkpoint using instruction/output examples from the SFT JSONL file.",
    sftTip: "Keep the instruction dataset valid JSONL. The configured base checkpoint must already exist.",
    aboutSftV15: "Fine-tunes a completed v1.5 pretraining checkpoint with separate training and validation datasets.",
    sftV15Tip: "Start only after v1.5 pretraining finishes. Checkpoints are saved once per epoch; stopping loses progress since the last epoch. Resume requires unchanged settings and data.",
    aboutRlhf: "Collects human comparisons, trains a pairwise reward model, and then optimizes the policy with PPO.",
    rlhfTip: "The preference collector pauses for human labels. Use A/B to choose, S to skip, or Q to finish.",
    aboutDeployment: "Starts the project's chat application using the selected checkpoint and generation settings. Stop it here when you want to free the model or port.",
    deploymentTip: "The chat app listens on 127.0.0.1. The dashboard can start it locally; exposing either app publicly requires a separate authenticated, HTTPS deployment.",
    crawler: "Web crawler", pretraining: "GPT pretraining", pretraining_v1_5: "GPT v1.5 pretraining", sft: "Supervised fine-tuning", sft_v1_5: "SFT v1.5",
    rlhf: "Human feedback (RLHF)", rlhf_v1_5: "Human feedback v1.5 (RLHF)", deployment: "Deployment",
    request_delay_seconds: "Delay between requests (seconds)",
    max_chapters_per_work: "Maximum chapters per work",
    max_download_bytes: "Maximum download size (bytes)",
    wikisource_timeout_seconds: "Wikisource request timeout (seconds)",
    wikisource_retries: "Wikisource retry count",
    wikisource_retry_delay_seconds: "Wikisource retry delay (seconds)",
    gutendex_retries: "Gutendex retry count",
    gutendex_download_timeout_seconds: "Book download timeout (seconds)",
    gutendex_download_retry_delay_seconds: "Book download retry delay (seconds)",
    gutendex_api_timeout_seconds: "Gutendex API timeout (seconds)",
    gutendex_api_retry_delay_seconds: "Gutendex API retry delay (seconds)",
    gutendex_random_max_page: "Random Gutendex page ceiling",
    rate_limit_cooldown_seconds: "Rate-limit cooldown (seconds)",
    gutendex_failure_cooldown_seconds: "Gutendex failure cooldown (seconds)",
    data_path: "Training text folder", checkpoint_path: "Base model checkpoint",
    output_path: "Output checkpoint", batch_size: "Batch size", context_length: "Context length (tokens)",
    stride: "Token stride", shuffle: "Shuffle training examples", drop_last: "Drop incomplete batches",
    num_workers: "Data loader worker processes", embedding_dim: "Embedding dimensions",
    num_heads: "Attention heads", num_layers: "Transformer layers", dropout: "Dropout",
    epochs: "Epochs", max_batches: "Maximum batches per epoch", learning_rate: "Learning rate",
    weight_decay: "Weight decay", betas: "AdamW beta values", epsilon: "AdamW epsilon",
    sample_prompt: "Sample generation prompt", sample_max_new_tokens: "Sample length (tokens)",
    sample_temperature: "Sample temperature", sample_top_k: "Sample top-k",
    dataset_path: "Binary dataset folder", latest_checkpoint_path: "Latest training checkpoint", best_checkpoint_path: "Best validation checkpoint",
    completion_checkpoint_path: "Completed pretraining checkpoint", loss_weighting: "SFT loss weighting",
    validation_path: "Validation dataset",
    weight_tying: "Tie embedding and output weights", use_checkpointing: "Gradient checkpointing",
    gradient_accumulation_steps: "Micro-batches per optimizer step", eval_batches: "Validation micro-batches",
    checkpoint_interval_steps: "Checkpoint interval (optimizer steps)", logging_interval_steps: "Log interval (optimizer steps)",
    warmup_steps: "Warmup (optimizer steps)", warmup_ratio: "Warmup fraction", min_lr_ratio: "Minimum learning-rate ratio", seed: "Random seed",
    preference_data_path: "Preference dataset", preference_collection: "Human preference collection",
    source_data_path: "Instruction examples", max_examples: "Maximum comparisons per collection",
    temperature: "Sampling temperature", top_k: "Sampling top-k",
    reward_model: "Reward model", base_checkpoint_path: "Reward model base checkpoint",
    train_backbone: "Fine-tune reward model backbone", ppo: "PPO policy optimization",
    reward_model_path: "Trained reward model", rollouts_per_epoch: "Rollouts per epoch",
    ppo_epochs: "PPO update epochs", max_new_tokens: "Maximum generated tokens",
    kl_coefficient: "KL penalty coefficient", clip_range: "PPO clip range", gamma: "Discount factor",
    gae_lambda: "GAE lambda", value_coefficient: "Value loss coefficient",
    entropy_coefficient: "Entropy coefficient", port: "Chat website port",
    sentence_stop_after: "Stop after this many tokens once a sentence ends",
    repetition_penalty: "Repetition penalty", allow_training_mode: "Enable A/B preference mode",
    "help.request_delay_seconds": "Wait time between crawls; increasing this reduces pressure on source services.",
    "help.max_chapters_per_work": "Upper bound for chapter pages fetched from one Wikisource work.",
    "help.max_download_bytes": "Limits how much plain text is downloaded for a book.",
    "help.wikisource_timeout_seconds": "Maximum time to wait for each Wikisource API response.",
    "help.wikisource_retries": "Number of attempts made for a transient Wikisource failure.",
    "help.wikisource_retry_delay_seconds": "Base wait before retrying a failed Wikisource request.",
    "help.gutendex_retries": "Number of retry attempts for Gutendex and book downloads.",
    "help.gutendex_download_timeout_seconds": "Maximum time to wait while downloading a book.",
    "help.gutendex_download_retry_delay_seconds": "Base wait before retrying a failed book download.",
    "help.gutendex_api_timeout_seconds": "Maximum time to wait for the Gutendex book list.",
    "help.gutendex_api_retry_delay_seconds": "Base wait before retrying a Gutendex API request.",
    "help.gutendex_random_max_page": "Randomly selected Gutendex pages are between page one and this limit.",
    "help.rate_limit_cooldown_seconds": "How long to pause a source after it responds with a rate limit.",
    "help.gutendex_failure_cooldown_seconds": "How long to pause Gutendex after a repeated failure.",
    "help.data_path": "Project-relative folder or text file used by this stage.",
    "help.checkpoint_path": "Project-relative model checkpoint loaded before training or serving.",
    "help.output_path": "Project-relative path where the trained checkpoint is saved.",
    "help.batch_size": "Examples processed in one micro-batch. Larger batches use more memory.",
    "help.context_length": "Maximum token sequence length the model trains on.",
    "help.stride": "Token offset between consecutive pretraining sequences.",
    "help.shuffle": "Randomize example order each epoch.",
    "help.drop_last": "Discard the final incomplete batch instead of training on it.",
    "help.num_workers": "Parallel data-loader workers. Zero keeps data loading in the main process.",
    "help.embedding_dim": "Width of token representations. Must be divisible by the number of attention heads.",
    "help.num_heads": "Number of attention heads in each transformer block.",
    "help.num_layers": "Number of transformer blocks in the GPT model.",
    "help.dropout": "Regularization probability, from zero up to but not including one.",
    "help.epochs": "Number of complete passes through the training dataset.",
    "help.max_batches": "Maximum pretraining batches per epoch.",
    "help.learning_rate": "Optimizer step size. Small changes can significantly affect training.",
    "help.weight_decay": "AdamW regularization strength. Set to zero to disable weight decay.",
    "help.betas": "Comma-separated AdamW beta values, each between zero and one.",
    "help.epsilon": "Numerical stability term used by AdamW.",
    "help.sample_prompt": "Short prompt used to inspect a generated sample after pretraining.",
    "help.sample_max_new_tokens": "Maximum number of tokens in the post-training sample.",
    "help.sample_temperature": "Higher values make sample generation more varied.",
    "help.sample_top_k": "Restrict sample generation to the top-k likely tokens.",
    "help.dataset_path": "Folder containing train.bin, val.bin and meta.json.",
    "help.validation_path": "Held-out SFT JSONL used to select the best checkpoint.",
    "help.latest_checkpoint_path": "Output path for the latest checkpoint; Resume latest loads this file.",
    "help.best_checkpoint_path": "Path for the best validation checkpoint, separate from the latest checkpoint.",
    "help.completion_checkpoint_path": "Completed pretraining checkpoint used to verify an earlier best checkpoint.",
    "help.loss_weighting": "Use examples for equal response-level weight or tokens for token-level weight.",
    "help.weight_tying": "Share the token embedding and output projection weights.",
    "help.use_checkpointing": "Recompute block activations during backward to reduce GPU memory use.",
    "help.gradient_accumulation_steps": "Number of micro-batches per optimizer update; the effective batch is batch size times this value.",
    "help.eval_batches": "Number of validation micro-batches evaluated at each checkpoint.",
    "help.checkpoint_interval_steps": "Save latest and evaluate for best after this many optimizer updates.",
    "help.logging_interval_steps": "Print training progress after this many optimizer updates.",
    "help.warmup_steps": "Optimizer updates used to warm up the learning rate.",
    "help.warmup_ratio": "Fraction of SFT optimizer steps used for linear warmup.",
    "help.min_lr_ratio": "Final cosine-decay learning rate as a fraction of the configured learning rate.",
    "help.seed": "Seed for initialization, sampling and the deterministic data order.",
    "help.preference_data_path": "JSONL file containing human-labeled prompt/chosen/rejected records.",
    "help.source_data_path": "SFT examples used to build prompts for human preference collection.",
    "help.max_examples": "Maximum examples presented for labeling in one collection run.",
    "help.temperature": "Controls randomness when the SFT model generates a comparison answer.",
    "help.top_k": "Restrict generated preference candidates to the top-k likely tokens.",
    "help.base_checkpoint_path": "SFT checkpoint used to initialize the reward model.",
    "help.reward_model_path": "Reward-model checkpoint used to score PPO responses.",
    "help.train_backbone": "Training the reward-model backbone uses substantially more GPU memory.",
    "help.rollouts_per_epoch": "Number of generated responses collected per PPO epoch.",
    "help.ppo_epochs": "Number of optimizer passes over each collected PPO rollout batch.",
    "help.max_new_tokens": "Maximum response length during preference sampling or chat generation.",
    "help.kl_coefficient": "Strength of the PPO penalty for drifting from the reference policy.",
    "help.clip_range": "PPO clipping threshold that limits policy update size.",
    "help.gamma": "Discount factor for future rewards; one keeps the full terminal reward.",
    "help.gae_lambda": "Bias/variance trade-off for generalized advantage estimation.",
    "help.value_coefficient": "Weight of the value-function loss in the PPO objective.",
    "help.entropy_coefficient": "Weight of the entropy term that encourages response diversity.",
    "help.port": "Local port where the model chat website is served.",
    "help.sentence_stop_after": "Set to zero to disable sentence-boundary stopping.",
    "help.repetition_penalty": "v1.5 penalty applied to already generated tokens; 1 disables it.",
    "help.allow_training_mode": "Allow A/B preference collection in the chat app.",
  },
  "zh-TW": {
    workspace: "工作區", overview: "總覽", liveConsole: "即時主控台",
    localOnly: "僅限本機", projectWorkspace: "專案工作區",
    darkTheme: "☾ 深夜主題", lightTheme: "☀ 淺色主題",
    deploymentStarting: "正在啟動聊天網站，準備完成後會自動開啟。",
    deploymentPopupBlocked: "瀏覽器封鎖了新分頁。聊天網站就緒後，請使用部署網址。",
    deploymentFailed: "聊天網站未能啟動，請查看主控台輸出。",
    trainingStudio: "訓練工作室", trainingStudioLabel: "訓練工作室", connectedLocal: "已連線 · 本機",
    modelLifecycle: "模型生命週期", welcomeTitle: "逐階段訓練並部署 Small-LLM。",
    welcomeCopy: "每個階段都有自己的頁面、設定說明、即時日誌與控制項。",
    cpuUsage: "CPU 使用率", hostProcessor: "主機處理器", memoryUsage: "記憶體", gpuUsage: "GPU",
    gpuUnavailable: "NVIDIA GPU 遙測資料無法使用", activeJob: "執行中的工作", idle: "閒置",
    noWorkflowRunning: "目前沒有執行中的工作流程", pipeline: "訓練流程", chooseStage: "選擇訓練階段",
    stagePageNote: "開啟階段頁面以編輯設定並執行", configureStage: "設定階段 →",
    configVersions: "v1.0 / v1.5 設定", configurationVersion: "設定版本",
    legacyConfiguration: "v1.0（舊版）", v15Configuration: "v1.5",
    configurationSource: "使用 Configs/ 中的獨立設定檔",
    discardConfigurationChanges: "放棄尚未儲存的設定並切換版本？",
    crawlerTitle: "網頁爬蟲", crawlerCopy: "收集並整理公有領域文本。",
    pretrainingTitle: "GPT 預訓練", pretrainingCopy: "使用文本語料訓練基礎模型。",
    pretrainingV15Title: "GPT v1.5 預訓練", pretrainingV15Copy: "使用二進位資料集訓練獨立的 v1.5 模型。",
    sftTitle: "監督式微調", sftCopy: "使用指令範例教導模型。",
    sftV15Title: "SFT v1.5", sftV15Copy: "微調已完成預訓練的 v1.5 模型。",
    rlhfTitle: "人類回饋（RLHF）", rlhfCopy: "收集偏好、訓練獎勵模型，再執行 PPO。",
    deploymentTitle: "部署", deploymentCopy: "使用選定模型啟動聊天網站。",
    execution: "執行狀態", currentRun: "目前執行", stop: "停止",
    inputPlaceholder: "輸入工作流程所需的回覆…", send: "送出",
    inputHint: "可在此回答儲存模型、爬蟲清理或偏好標註等提示。",
    runStage: "執行此階段", resumeStage: "繼續最新進度", confirmResume: "要繼續最新的 v1.5 訓練進度嗎？",
    stageSettings: "階段設定", customizeStage: "自訂此階段",
    stageSettingsHelp: "這些設定只套用於目前階段，儲存後會在下次執行時生效。",
    saveChanges: "儲存變更", aboutStage: "階段說明", stageOutput: "輸出",
    helpfulTip: "操作提示", footerLocal: "Small-LLM 訓練工作室 · 僅在此電腦執行",
    backToTop: "回到頂端 ↑", backToOverview: "← 返回總覽",
    running: "執行中", stopping: "正在停止", completed: "已完成", failed: "失敗", stopped: "已停止",
    inputSent: "已將輸入傳送至工作流程。", configSaved: "階段設定已儲存。",
    configLoaded: "階段設定已載入。", runStarted: "工作流程已啟動。", stopRequested: "已要求停止。",
    confirmRun: "要開始此工作流程嗎？", logWaiting: "開始此階段後，執行輸出會即時顯示於此。",
    logEmpty: "此工作尚無已記錄的輸出。", configUnavailable: "無法載入階段設定。",
    noGpu: "找不到 NVIDIA GPU", loading: "載入中…", validationError: "請檢查設定值。",
    saveError: "無法儲存階段設定。", overviewInfo: "從側邊欄選擇階段，即可檢視並調整對應設定。",
    aboutCrawler: "從 Wikisource 與 Project Gutenberg 收集公有領域文本。停止爬蟲後可清理暫存文本，並選擇使用 Gemini 篩選。",
    crawlerTip: "Gemini 篩選需要在專案 .env 設定 GEMINI_API_KEY 和 GEMINI_MODEL。請設定適當的請求間隔。",
    aboutPretraining: "使用語料資料夾中的 UTF-8 文本訓練 GPT 基礎模型，並儲存第一階段檢查點。",
    pretrainingTip: "長時間訓練前，先以較少 Epoch 和較小批次估算所需記憶體。",
    aboutPretrainingV15: "使用二進位資料集訓練獨立的 v1.5 權重綁定模型，不會更新舊版 SFT 或部署模型。",
    pretrainingV15Tip: "新訓練會從頭開始且不覆寫檢查點。停止後請選擇繼續最新進度；上次儲存後的更新會遺失。請保持控制台運行。",
    aboutSft: "使用 SFT JSONL 中的指令與輸出範例，微調預訓練模型。",
    sftTip: "確認指令資料集為有效 JSONL，且設定的基礎檢查點已存在。",
    aboutSftV15: "使用分開的訓練與驗證資料集微調已完成預訓練的 v1.5 模型。",
    sftV15Tip: "僅在 v1.5 預訓練完成後啟動。每個 Epoch 儲存檢查點；停止會遺失上次儲存後的進度。繼續訓練時資料與設定不可變更。",
    aboutRlhf: "收集人工偏好比較、訓練成對獎勵模型，接著使用 PPO 優化策略模型。",
    rlhfTip: "偏好收集會暫停等待人工標註。按 A/B 選擇、S 跳過，或 Q 結束。",
    aboutDeployment: "使用指定檢查點和生成參數啟動聊天應用程式。要釋放模型或連接埠時，請在此停止。",
    deploymentTip: "聊天應用程式僅監聽 127.0.0.1。若要公開存取，需另外設定驗證與 HTTPS。",
    crawler: "網頁爬蟲", pretraining: "GPT 預訓練", pretraining_v1_5: "GPT v1.5 預訓練", sft: "監督式微調", sft_v1_5: "SFT v1.5",
    rlhf: "人類回饋（RLHF）", rlhf_v1_5: "人類回饋 v1.5（RLHF）", deployment: "部署",
    request_delay_seconds: "請求間隔（秒）", max_chapters_per_work: "每部作品最多章節數",
    max_download_bytes: "最大下載大小（位元組）", wikisource_timeout_seconds: "Wikisource 請求逾時（秒）",
    wikisource_retries: "Wikisource 重試次數", wikisource_retry_delay_seconds: "Wikisource 重試間隔（秒）",
    gutendex_retries: "Gutendex 重試次數", gutendex_download_timeout_seconds: "書籍下載逾時（秒）",
    gutendex_download_retry_delay_seconds: "書籍下載重試間隔（秒）", gutendex_api_timeout_seconds: "Gutendex API 逾時（秒）",
    gutendex_api_retry_delay_seconds: "Gutendex API 重試間隔（秒）", gutendex_random_max_page: "Gutendex 隨機頁面上限",
    rate_limit_cooldown_seconds: "速率限制冷卻時間（秒）", gutendex_failure_cooldown_seconds: "Gutendex 失敗冷卻時間（秒）",
    data_path: "訓練文本資料夾", checkpoint_path: "基礎模型檢查點", output_path: "輸出檢查點",
    batch_size: "批次大小", context_length: "上下文長度（Token）", stride: "Token 步幅",
    shuffle: "隨機打亂訓練樣本", drop_last: "捨棄不完整批次", num_workers: "資料載入程序數",
    embedding_dim: "嵌入維度", num_heads: "注意力頭數", num_layers: "Transformer 層數",
    dropout: "Dropout", epochs: "訓練 Epoch 數", max_batches: "每個 Epoch 最大批次數",
    learning_rate: "學習率", weight_decay: "權重衰減", betas: "AdamW Beta 值", epsilon: "AdamW Epsilon",
    sample_prompt: "生成範例提示", sample_max_new_tokens: "範例生成長度（Token）",
    sample_temperature: "範例生成溫度", sample_top_k: "範例 Top-K",
    dataset_path: "二進位資料集資料夾", latest_checkpoint_path: "最新訓練檢查點", best_checkpoint_path: "最佳驗證檢查點",
    completion_checkpoint_path: "已完成預訓練的檢查點", loss_weighting: "SFT 損失加權方式",
    validation_path: "驗證資料集",
    weight_tying: "綁定嵌入與輸出權重", use_checkpointing: "梯度檢查點",
    gradient_accumulation_steps: "每次最佳化更新的微批次數", eval_batches: "驗證微批次數",
    checkpoint_interval_steps: "儲存間隔（最佳化步數）", logging_interval_steps: "日誌間隔（最佳化步數）",
    warmup_steps: "預熱（最佳化步數）", warmup_ratio: "預熱比例", min_lr_ratio: "最低學習率比例", seed: "隨機種子",
    preference_data_path: "偏好資料集", preference_collection: "人工偏好收集",
    source_data_path: "指令範例資料", max_examples: "每次最多比較數", temperature: "取樣溫度", top_k: "取樣 Top-K",
    reward_model: "獎勵模型", base_checkpoint_path: "獎勵模型基礎檢查點",
    train_backbone: "微調獎勵模型 Backbone", ppo: "PPO 策略最佳化",
    reward_model_path: "已訓練獎勵模型", rollouts_per_epoch: "每個 Epoch 的 Rollout 數",
    ppo_epochs: "PPO 更新 Epoch 數", max_new_tokens: "最多生成 Token 數",
    kl_coefficient: "KL 懲罰係數", clip_range: "PPO Clip 範圍", gamma: "折扣因子",
    gae_lambda: "GAE Lambda", value_coefficient: "價值損失係數", entropy_coefficient: "熵係數",
    port: "聊天網站連接埠", sentence_stop_after: "句子結束後檢查的 Token 數",
    repetition_penalty: "重複懲罰", allow_training_mode: "啟用 A/B 偏好比較模式",
    "help.request_delay_seconds": "每次爬取之間的等待時間；增加間隔可降低對來源網站的負載。",
    "help.max_chapters_per_work": "限制每部 Wikisource 作品最多抓取的章節頁數。",
    "help.max_download_bytes": "限制每本純文字書籍的下載量。",
    "help.wikisource_timeout_seconds": "每次 Wikisource API 回應的最長等待時間。",
    "help.wikisource_retries": "每個 Wikisource API 請求的嘗試次數。",
    "help.wikisource_retry_delay_seconds": "Wikisource 請求失敗後重試前的基本等待時間。",
    "help.gutendex_retries": "API 或書籍下載遇到暫時性錯誤時的重試次數。",
    "help.gutendex_download_timeout_seconds": "下載書籍時的最長等待時間。",
    "help.gutendex_download_retry_delay_seconds": "書籍下載失敗後重試前的基本等待時間。",
    "help.gutendex_api_timeout_seconds": "等待 Gutendex 書籍清單回應的最長時間。",
    "help.gutendex_api_retry_delay_seconds": "Gutendex 請求失敗後重試前的基本等待時間。",
    "help.gutendex_random_max_page": "隨機選取的 Gutendex 頁面範圍從第一頁到此上限。",
    "help.rate_limit_cooldown_seconds": "來源網站回報速率限制後，暫停該來源的時間。",
    "help.gutendex_failure_cooldown_seconds": "Gutendex 連續失敗後的暫停時間。",
    "help.data_path": "此階段使用的專案相對資料夾或檔案。",
    "help.checkpoint_path": "訓練或部署前載入的專案相對模型檢查點。",
    "help.output_path": "訓練後儲存模型檢查點的專案相對路徑。",
    "help.batch_size": "每個微批次同時處理的樣本數；批次越大，記憶體用量越高。",
    "help.context_length": "模型訓練時使用的最大 Token 序列長度。",
    "help.stride": "預訓練相鄰序列之間的 Token 位移量。",
    "help.shuffle": "每個 Epoch 隨機打亂樣本順序。",
    "help.drop_last": "捨棄最後不完整的批次，而非使用它進行訓練。",
    "help.num_workers": "資料載入程序數；設為 0 時在主程序中載入資料。",
    "help.embedding_dim": "Token 表徵的寬度，必須可被注意力頭數整除。",
    "help.num_heads": "每個 Transformer 區塊中的注意力頭數。",
    "help.num_layers": "GPT 模型中的 Transformer 區塊數。",
    "help.dropout": "正則化機率，範圍為大於等於 0 且小於 1。",
    "help.epochs": "完整瀏覽訓練資料集的次數。",
    "help.max_batches": "每個預訓練 Epoch 的批次上限。",
    "help.learning_rate": "最佳化器的步長；小幅變化也可能顯著影響訓練。",
    "help.weight_decay": "AdamW 正則化強度；設為 0 可停用權重衰減。",
    "help.betas": "以逗號分隔的 AdamW Beta 值，每個值皆須介於 0 和 1 之間。",
    "help.epsilon": "AdamW 使用的數值穩定項。",
    "help.sample_prompt": "預訓練結束後用來檢視生成結果的短提示。",
    "help.sample_max_new_tokens": "訓練完成後生成範例的最大 Token 數。",
    "help.sample_temperature": "數值越高，範例生成內容越多樣。",
    "help.sample_top_k": "將範例生成限制在機率最高的 k 個 Token。",
    "help.dataset_path": "包含 train.bin、val.bin 與 meta.json 的資料夾。",
    "help.validation_path": "用於選擇最佳檢查點的獨立 SFT JSONL。",
    "help.latest_checkpoint_path": "最新訓練檢查點的輸出路徑；繼續訓練時會載入此檔案。",
    "help.best_checkpoint_path": "最佳驗證檢查點路徑，與最新檢查點分開儲存。",
    "help.completion_checkpoint_path": "用於核對較早最佳檢查點的已完成預訓練檢查點。",
    "help.loss_weighting": "examples 對每個回答等權；tokens 對每個 Token 等權。",
    "help.weight_tying": "共享 Token 嵌入與輸出投影權重。",
    "help.use_checkpointing": "反向傳播時重新計算區塊以減少 GPU 記憶體用量。",
    "help.gradient_accumulation_steps": "每次最佳化更新累積的微批次數；有效批次為批次大小乘以此值。",
    "help.eval_batches": "每次儲存檢查點時評估的驗證微批次數。",
    "help.checkpoint_interval_steps": "每隔指定最佳化步數儲存最新進度並評估最佳檢查點。",
    "help.logging_interval_steps": "每隔指定最佳化步數輸出訓練進度。",
    "help.warmup_steps": "學習率預熱使用的最佳化步數。",
    "help.warmup_ratio": "SFT 最佳化步數中用於線性預熱的比例。",
    "help.min_lr_ratio": "餘弦衰減後最低學習率與設定學習率的比例。",
    "help.seed": "初始化、取樣及確定性資料順序使用的種子。",
    "help.preference_data_path": "包含人工標註 prompt/chosen/rejected 記錄的 JSONL 檔案。",
    "help.source_data_path": "用於建立人工偏好比較提示的 SFT 範例。",
    "help.max_examples": "單次偏好收集最多呈現給標註者的範例數。",
    "help.temperature": "控制 SFT 模型生成比較答案時的隨機程度。",
    "help.top_k": "將偏好候選答案生成限制在機率最高的 k 個 Token。",
    "help.base_checkpoint_path": "用來初始化獎勵模型的 SFT 檢查點。",
    "help.reward_model_path": "PPO 用來評分回應的獎勵模型檢查點。",
    "help.train_backbone": "微調獎勵模型 Backbone 會大幅增加 GPU 記憶體用量。",
    "help.rollouts_per_epoch": "每個 PPO Epoch 收集的生成回應數。",
    "help.ppo_epochs": "對每批 PPO rollout 資料進行的最佳化器更新次數。",
    "help.max_new_tokens": "偏好取樣或聊天生成的最大回應長度。",
    "help.kl_coefficient": "PPO 限制策略偏離參考模型的懲罰強度。",
    "help.clip_range": "限制策略更新幅度的 PPO clipping 閾值。",
    "help.gamma": "未來獎勵的折扣因子；設為 1 會保留完整終端獎勵。",
    "help.gae_lambda": "廣義優勢估計的偏差與變異折衷參數。",
    "help.value_coefficient": "PPO 目標函數中價值函數損失的權重。",
    "help.entropy_coefficient": "鼓勵回應多樣性的熵項權重。",
    "help.port": "模型聊天網站使用的本機連接埠。",
    "help.sentence_stop_after": "設為 0 可停用句子邊界停止功能。",
    "help.repetition_penalty": "v1.5 對已生成 Token 的懲罰；1 表示停用。",
    "help.allow_training_mode": "允許在聊天應用程式中收集 A/B 偏好。",
  },
};

const stages = {
  crawler: {
    title: "crawlerTitle", description: "crawlerCopy", about: "aboutCrawler", tip: "crawlerTip",
    output: "TrainingData/sources/temp_raw_text", number: "00",
  },
  pretraining: {
    title: "pretrainingTitle", description: "pretrainingCopy", about: "aboutPretraining", tip: "pretrainingTip",
    output: "Models/Small LLM v1/1-GPT_Checkpoint.pt", number: "01",
  },
  pretraining_v1_5: {
    title: "pretrainingV15Title", description: "pretrainingV15Copy", about: "aboutPretrainingV15", tip: "pretrainingV15Tip",
    output: "Models/v1_5/256M", number: "1.5",
  },
  sft: {
    title: "sftTitle", description: "sftCopy", about: "aboutSft", tip: "sftTip",
    output: "Models/Small LLM v1/2-SFT_Checkpoint.pt", number: "02",
  },
  sft_v1_5: {
    title: "sftV15Title", description: "sftV15Copy", about: "aboutSftV15", tip: "sftV15Tip",
    output: "Models/v1_5/256M/2-SFT_v1_5_latest.pt", number: "2.5",
  },
  rlhf: {
    title: "rlhfTitle", description: "rlhfCopy", about: "aboutRlhf", tip: "rlhfTip",
    output: "Models/Small LLM v1/3-RLHF_Checkpoint.pt", number: "03",
  },
  rlhf_v1_5: {
    title: "rlhfTitle", description: "rlhfCopy", about: "aboutRlhf", tip: "rlhfTip",
    output: "Models/v1_5/256M/3-RLHF_candidate.pt", number: "3.5",
  },
  deployment: {
    title: "deploymentTitle", description: "deploymentCopy", about: "aboutDeployment", tip: "deploymentTip",
    output: "http://127.0.0.1:5002", number: "04",
  },
};

const groupNames = {
  preference_collection: "preference_collection",
  reward_model: "reward_model",
  ppo: "ppo",
};

let language = localStorage.getItem("small-llm-language") || "en";
let selectedRunId = null;
let logCursor = 0;
let knownActiveRun = null;
let stageConfig = null;
let stageConfigDirty = false;
let pendingDeployment = null;
let theme = localStorage.getItem("small-llm-theme") === "dark" ? "dark" : "light";
const pageStage = document.body.dataset.stage;
const $ = (id) => document.getElementById(id);

function tr(key) {
  return translations[language][key] || translations.en[key] || key;
}

function applyLanguage() {
  document.documentElement.lang = language === "en" ? "en" : "zh-Hant";
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = tr(node.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    node.placeholder = tr(node.dataset.i18nPlaceholder);
  });
  document.querySelectorAll("[data-field-label]").forEach((node) => {
    node.textContent = tr(node.dataset.fieldLabel);
  });
  document.querySelectorAll("[data-field-help]").forEach((node) => {
    const helpKey = `help.${node.dataset.fieldHelp}`;
    node.textContent = translations[language][helpKey]
      || translations.en[helpKey]
      || tr("stageSettingsHelp");
  });
  document.querySelectorAll("[data-group-label]").forEach((node) => {
    node.textContent = tr(node.dataset.groupLabel);
  });
  if ($("languageToggle")) $("languageToggle").textContent = language === "en" ? "繁體中文" : "English";
  applyTheme();
  if ($("terminalTitle")) $("terminalTitle").textContent = language === "en" ? "small-llm — output" : "small-llm — 執行輸出";
  if (pageStage && stages[pageStage]) {
    const info = stages[pageStage];
    document.title = `Small-LLM | ${tr(info.title)}`;
    $("stageEyebrow").textContent = `${tr("pipeline")} / ${tr("stageSettings")} ${info.number}`;
    $("stageTitle").textContent = tr(info.title);
    $("stageDescription").textContent = tr(info.description);
    $("stageInfoTitle").textContent = tr(info.title);
    $("stageInfoText").textContent = tr(info.about);
    $("stageTip").textContent = tr(info.tip);
    let output = info.output;
    if (stageConfig) {
      if (pageStage === "deployment") output = `http://127.0.0.1:${stageConfig.port}`;
      if (pageStage === "pretraining" || pageStage === "pretraining_v1_5") output = stageConfig.checkpoint_path;
      if (pageStage === "sft" || pageStage === "sft_v1_5") output = stageConfig.output_path;
      if (pageStage === "rlhf" || pageStage === "rlhf_v1_5") output = stageConfig.ppo.output_path;
    }
    $("stageOutput").textContent = output;
    if (pageStage === "deployment" && stageConfig) {
      $("stageOutput").href = `http://127.0.0.1:${stageConfig.port}`;
    }
  }
}

function applyTheme() {
  document.documentElement.dataset.theme = theme;
  if ($("themeToggle")) {
    $("themeToggle").textContent = tr(theme === "dark" ? "lightTheme" : "darkTheme");
    $("themeToggle").setAttribute("aria-pressed", String(theme === "dark"));
  }
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: {"Content-Type": "application/json", ...(options.headers || {})},
    ...options,
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

function notify(message) {
  const toast = $("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(notify.timeout);
  notify.timeout = setTimeout(() => toast.classList.remove("show"), 2800);
}

function setMeter(id, value) {
  if ($(id)) $(id).style.width = `${Math.max(0, Math.min(100, Number(value) || 0))}%`;
}

function formatBytes(bytes) {
  return `${(bytes / (1024 ** 3)).toFixed(1)} GB`;
}

function setWorkflowStatus(workflow) {
  const active = workflow.active_run;
  knownActiveRun = active;
  if (pendingDeployment && active && active.id === pendingDeployment.runId && workflow.deployment_url) {
    if (pendingDeployment.tab && !pendingDeployment.tab.closed) {
      pendingDeployment.tab.location.href = workflow.deployment_url;
    }
    pendingDeployment = null;
  }
  if (!$("jobDot")) return;
  if ($("stopButton")) $("stopButton").disabled = !active;
  if ($("runStage")) $("runStage").disabled = Boolean(active);
  if ($("resumeStage")) $("resumeStage").disabled = Boolean(active);
  $("jobDot").classList.toggle("running", Boolean(active));
  if (!active) {
    $("jobState").textContent = tr("idle");
    $("jobDetail").textContent = tr("noWorkflowRunning");
    if ($("terminalLive")) $("terminalLive").textContent = "● LIVE";
    if (selectedRunId === null && $("logOutput")) $("logOutput").textContent = tr("logWaiting");
    return;
  }
  $("jobState").textContent = workflow.stop_requested ? tr("stopping") : tr("running");
  $("jobDetail").textContent = tr(active.stage);
  if ($("terminalLive")) $("terminalLive").textContent = workflow.stop_requested ? `● ${tr("stopping").toUpperCase()}` : "● LIVE";
  if (selectedRunId === null || selectedRunId !== active.id) selectRun(active.id);
}

function setMetrics(metrics) {
  $("cpuValue").textContent = Math.round(metrics.cpu_percent);
  setMeter("cpuMeter", metrics.cpu_percent);
  $("ramValue").textContent = formatBytes(metrics.ram_used_bytes);
  $("ramPercent").textContent = `${Math.round(metrics.ram_percent)}%`;
  $("ramDetail").textContent = `${formatBytes(metrics.ram_total_bytes)} total`;
  setMeter("ramMeter", metrics.ram_percent);
  const gpu = metrics.gpu;
  if (gpu.available && gpu.devices.length) {
    const device = gpu.devices[0];
    $("gpuValue").textContent = `${device.utilization_percent}%`;
    $("gpuTemperature").textContent = device.temperature_c === null ? "—" : `${device.temperature_c}°C`;
    $("gpuDetail").textContent = `${device.name} · ${device.memory_used_mb}/${device.memory_total_mb} MB`;
    setMeter("gpuMeter", device.utilization_percent);
  } else {
    $("gpuValue").textContent = "—";
    $("gpuTemperature").textContent = "—";
    $("gpuDetail").textContent = tr("gpuUnavailable");
    setMeter("gpuMeter", 0);
  }
}

async function refreshStatus() {
  try {
    const result = await api("/api/status");
    setMetrics(result.metrics);
    setWorkflowStatus(result.workflow);
  } catch (error) {
    if ($("jobDetail")) $("jobDetail").textContent = error.message;
  }
}

function selectRun(runId) {
  selectedRunId = Number(runId);
  logCursor = 0;
  if ($("runHistory")) $("runHistory").value = String(runId);
  if ($("logOutput")) $("logOutput").textContent = "";
  refreshLogs();
}

async function refreshLogs() {
  if (selectedRunId === null || !$("logOutput")) return;
  try {
    const result = await api(`/api/runs/${selectedRunId}/logs?after=${logCursor}`);
    for (const entry of result.logs) {
      $("logOutput").textContent += entry.text;
      logCursor = entry.sequence;
    }
    if (result.logs.length) {
      const output = $("logOutput");
      output.scrollTop = output.scrollHeight;
    } else if (logCursor === 0 && !knownActiveRun) {
      $("logOutput").textContent = tr("logEmpty");
    }
  } catch (error) {
    $("logOutput").textContent = error.message;
  }
}

async function refreshRuns() {
  if (!$("runHistory")) return;
  try {
    const result = await api("/api/runs");
    const select = $("runHistory");
    const currentValue = selectedRunId === null ? "" : String(selectedRunId);
    select.replaceChildren();
    const currentOption = document.createElement("option");
    currentOption.value = "";
    currentOption.textContent = tr("currentRun");
    select.append(currentOption);
    for (const run of result.runs) {
      const option = document.createElement("option");
      option.value = run.id;
      option.textContent = `#${run.id} · ${tr(run.stage)} · ${tr(run.status) || run.status}`;
      select.append(option);
    }
    if (pendingDeployment) {
      const run = result.runs.find((item) => item.id === pendingDeployment.runId);
      if (run && run.status !== "running") {
        if (pendingDeployment.tab && !pendingDeployment.tab.closed) pendingDeployment.tab.close();
        pendingDeployment = null;
        notify(tr("deploymentFailed"));
      }
    }
    if (currentValue && [...select.options].some((option) => option.value === currentValue)) {
      select.value = currentValue;
    } else if (currentValue) {
      selectedRunId = null;
    }
  } catch (error) {
    notify(error.message);
  }
}

function setNestedValue(object, path, value) {
  const parts = path.split(".");
  const key = parts.pop();
  const parent = parts.reduce((current, part) => current[part], object);
  parent[key] = value;
}

function inputValue(input, original) {
  if (typeof original === "boolean") return input.checked;
  if (typeof original === "number") return Number(input.value);
  if (Array.isArray(original)) return input.value.split(",").map((value) => Number(value.trim()));
  return input.value;
}

function renderField(key, value, path) {
  const wrapper = document.createElement("div");
  wrapper.className = "config-field";
  const displayKey = pageStage === "pretraining_v1_5" && key === "checkpoint_path" ? "latest_checkpoint_path" : key;
  const label = document.createElement("label");
  label.className = "field-label";
  label.dataset.fieldLabel = displayKey;
  label.htmlFor = `field-${path.replaceAll(".", "-")}`;
  label.textContent = tr(displayKey);
  wrapper.append(label);

  let input;
  if (typeof value === "boolean") {
    const toggle = document.createElement("label");
    toggle.className = "toggle-control";
    input = document.createElement("input");
    input.type = "checkbox";
    input.checked = value;
    input.dataset.configPath = path;
    input.id = label.htmlFor;
    const indicator = document.createElement("span");
    indicator.className = "toggle";
    const valueLabel = document.createElement("span");
    valueLabel.textContent = value ? "On" : "Off";
    valueLabel.dataset.toggleValue = "true";
    toggle.append(input, indicator, valueLabel);
    wrapper.append(toggle);
  } else {
    input = document.createElement("input");
    input.id = label.htmlFor;
    input.className = "field-input";
    input.dataset.configPath = path;
    if (typeof value === "number") {
      input.type = "number";
      input.step = Number.isInteger(value) ? "1" : "any";
      if (["epochs", "batch_size", "context_length", "num_heads", "num_layers", "max_new_tokens", "port"].includes(key)) {
        input.min = key === "port" ? "1" : "1";
      }
      if (key === "dropout") {
        input.min = "0";
        input.max = "0.999999";
      }
      input.value = value;
    } else {
      input.type = "text";
      input.value = Array.isArray(value) ? value.join(", ") : value;
      if (Array.isArray(value)) input.dataset.array = "true";
      if (key.endsWith("_path")) input.classList.add("path-input");
    }
    wrapper.append(input);
  }

  const help = document.createElement("p");
  help.className = "field-help";
  help.dataset.fieldHelp = displayKey;
  help.textContent = translations[language][`help.${displayKey}`]
    || translations.en[`help.${displayKey}`]
    || tr("stageSettingsHelp");
  wrapper.append(help);
  return wrapper;
}

function renderGroup(name) {
  const heading = document.createElement("h3");
  heading.className = "config-group-title";
  heading.dataset.groupLabel = name;
  heading.textContent = tr(name);
  return heading;
}

function appendConfigFields(container, config, prefix = []) {
  for (const [key, value] of Object.entries(config)) {
    const path = [...prefix, key];
    if (value && typeof value === "object" && !Array.isArray(value)) {
      container.append(renderGroup(groupNames[key] || key));
      appendConfigFields(container, value, path);
    } else {
      container.append(renderField(key, value, path.join(".")));
    }
  }
}

function renderStageConfig() {
  if (!stageConfig || !$("configFields")) return;
  const container = $("configFields");
  container.replaceChildren();
  appendConfigFields(container, stageConfig);
  applyLanguageToToggleValues();
  if (pageStage === "deployment") {
    $("stageOutput").textContent = `http://127.0.0.1:${stageConfig.port}`;
    $("stageOutput").href = `http://127.0.0.1:${stageConfig.port}`;
  }
  if (["pretraining", "pretraining_v1_5"].includes(pageStage)) $("stageOutput").textContent = stageConfig.checkpoint_path;
  if (["sft", "sft_v1_5"].includes(pageStage)) $("stageOutput").textContent = stageConfig.output_path;
  if (["rlhf", "rlhf_v1_5"].includes(pageStage)) $("stageOutput").textContent = stageConfig.ppo.output_path;
}

function applyLanguageToToggleValues() {
  document.querySelectorAll("[data-toggle-value]").forEach((node) => {
    const input = node.parentElement.querySelector("input");
    node.textContent = input.checked ? (language === "en" ? "On" : "開啟") : (language === "en" ? "Off" : "關閉");
  });
}

async function loadStageConfig() {
  if (!pageStage) return;
  try {
    const result = await api(`/api/stages/${pageStage}/config`);
    stageConfig = result.config;
    stageConfigDirty = false;
    renderStageConfig();
    $("configMessage").textContent = tr("configLoaded");
    $("configMessage").classList.remove("error");
  } catch (error) {
    $("configMessage").textContent = error.message || tr("configUnavailable");
    $("configMessage").classList.add("error");
  }
}

async function saveStageConfig() {
  const updated = JSON.parse(JSON.stringify(stageConfig));
  document.querySelectorAll("[data-config-path]").forEach((input) => {
    const original = input.dataset.array === "true"
      ? input.value.split(",").map((value) => Number(value.trim()))
      : getOriginalValue(input.dataset.configPath);
    setNestedValue(updated, input.dataset.configPath, inputValue(input, original));
  });
  document.querySelectorAll(".toggle-control input").forEach((input) => {
    setNestedValue(updated, input.dataset.configPath, input.checked);
  });
  try {
    await api(`/api/stages/${pageStage}/config`, {
      method: "PUT",
      body: JSON.stringify(updated),
    });
    stageConfig = updated;
    stageConfigDirty = false;
    applyLanguage();
    $("configMessage").textContent = tr("configSaved");
    $("configMessage").classList.remove("error");
    notify(tr("configSaved"));
  } catch (error) {
    $("configMessage").textContent = error.message || tr("saveError");
    $("configMessage").classList.add("error");
  }
}

function getOriginalValue(path) {
  return path.split(".").reduce((value, part) => value[part], stageConfig);
}

function bindEvents() {
  if ($("stageVersion")) {
    $("stageVersion").addEventListener("change", (event) => {
      if (stageConfigDirty && !window.confirm(tr("discardConfigurationChanges"))) {
        event.target.value = pageStage;
        return;
      }
      window.location.href = `/stage/${event.target.value}`;
    });
  }
  async function startStage(resume = false) {
      if (!window.confirm(tr(resume ? "confirmResume" : "confirmRun"))) return;
      const tab = pageStage === "deployment" ? window.open("", "_blank") : null;
      if (tab) tab.document.body.textContent = tr("deploymentStarting");
      try {
        const result = await api("/api/run", {
          method: "POST",
          body: JSON.stringify({stage: pageStage, resume}),
        });
        if (pageStage === "deployment") pendingDeployment = {runId: result.run_id, tab};
        selectedRunId = result.run_id;
        logCursor = 0;
        $("logOutput").textContent = "";
        await refreshRuns();
        await refreshStatus();
        notify(pageStage === "deployment" && !tab ? tr("deploymentPopupBlocked") : tr("runStarted"));
      } catch (error) {
        if (tab && !tab.closed) tab.close();
        notify(error.message);
      }
  }
  if ($("runStage")) {
    $("runStage").addEventListener("click", () => startStage());
  }
  if ($("resumeStage")) $("resumeStage").addEventListener("click", () => startStage(true));
  if ($("stopButton")) {
    $("stopButton").addEventListener("click", async () => {
      try {
        await api("/api/stop", {method: "POST", body: "{}"});
        notify(tr("stopRequested"));
        refreshStatus();
      } catch (error) {
        notify(error.message);
      }
    });
  }
  if ($("inputForm")) {
    $("inputForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      const input = $("workflowInput");
      if (!input.value.trim()) return;
      try {
        await api("/api/input", {method: "POST", body: JSON.stringify({value: input.value})});
        input.value = "";
        notify(tr("inputSent"));
      } catch (error) {
        notify(error.message);
      }
    });
  }
  if ($("saveStageConfig")) $("saveStageConfig").addEventListener("click", saveStageConfig);
  if ($("stageConfigForm")) {
    $("stageConfigForm").addEventListener("submit", (event) => {
      event.preventDefault();
      saveStageConfig();
    });
  }
  if ($("configFields")) {
    $("configFields").addEventListener("input", () => { stageConfigDirty = true; });
    $("configFields").addEventListener("change", (event) => {
      stageConfigDirty = true;
      if (event.target.matches(".toggle-control input")) applyLanguageToToggleValues();
    });
  }
  if ($("runHistory")) {
    $("runHistory").addEventListener("change", (event) => {
      if (event.target.value) {
        selectRun(event.target.value);
      } else {
        selectedRunId = knownActiveRun ? knownActiveRun.id : null;
        logCursor = 0;
        $("logOutput").textContent = selectedRunId === null ? tr("logWaiting") : "";
        refreshLogs();
      }
    });
  }
  if ($("languageToggle")) {
    $("languageToggle").addEventListener("click", () => {
      language = language === "en" ? "zh-TW" : "en";
      localStorage.setItem("small-llm-language", language);
      applyLanguage();
      applyLanguageToToggleValues();
      refreshRuns();
      refreshStatus();
    });
  }
  if ($("themeToggle")) {
    $("themeToggle").addEventListener("click", () => {
      theme = theme === "dark" ? "light" : "dark";
      localStorage.setItem("small-llm-theme", theme);
      applyTheme();
    });
  }
}

applyLanguage();
bindEvents();
refreshStatus();
if (pageStage) {
  loadStageConfig();
  refreshRuns();
  setInterval(refreshLogs, 700);
  setInterval(refreshRuns, 8000);
}
setInterval(refreshStatus, 1500);
