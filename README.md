# Small-LLM

Small-LLM is an educational project for training a compact GPT-style language model with PyTorch. The workflow is organized into text collection, pretraining, supervised fine-tuning (SFT), reinforcement learning from human feedback (RLHF), and deployment. Tokenization uses `tiktoken`; training uses CUDA when available and otherwise runs on the CPU.

## Project layout

- `WorkProgress/0-Web Crawler/` — Wikisource crawler and its dependencies.
- `WorkProgress/0-DataCleaning/` — corpus cleaning, tokenization and binary dataset utilities.
- `WorkProgress/1-Training/` — GPT architecture and pretraining workflow.
- `WorkProgress/2-SFT/` — supervised fine-tuning workflow.
- `WorkProgress/3-RLHF/` — reward-model and PPO workflows.
- `WorkProgress/4-Deployment/` — bilingual training website, stage pages, model chat app, and dependencies.
- `Models/` — model checkpoints from each training stage.
- `Configs/shared.json` — crawler and deployment settings.
- `Configs/v1.json` and `Configs/v1_5.json` — independent model-version settings.
- `Configs/legacy.Config.json` — local, inactive backup of the configuration before migration.
- `TrainingData/sources/` — raw text, crawler staging, Dolly and shared instructions.
- `TrainingData/prepared/` — cleaned Wikipedia and v1.5 binary pretraining data.
- `TrainingData/sft/v1_5/` — base, balanced, candidate and archived SFT datasets.
- `TrainingData/rlhf/` — preference records; temporary chat preferences are ignored by Git.
- `TrainingData/work/` — data processing state such as the deduplication index.

Model checkpoints use these names:

1. `Models/Small LLM v1/1-GPT_Checkpoint.pt` — pretrained GPT model.
2. `Models/Small LLM v1/2-SFT_Checkpoint.pt` — instruction fine-tuned model.
3. `Models/Small LLM v1/3-RLHF_Checkpoint.pt` — PPO-optimized policy.

The auxiliary reward model is saved as `Models/Small LLM v1/3-RLHF_Reward_Model.pt`.

Change training hyperparameters and default input/output paths in the corresponding file under `Configs/`. Paths are relative to the project root. Command-line arguments override config values where supported.

## Setup

Run commands from the project root. Install the base training dependencies:

```bash
python -m pip install torch tiktoken numpy
```

Install the crawler and web application dependencies:

```bash
python -m pip install -r "WorkProgress/0-Web Crawler/requirements.txt"
python -m pip install -r "WorkProgress/4-Deployment/requirements.txt"
```

On Windows, if you launch with `venv_gpu`, use `.\venv_gpu\Scripts\python.exe -m pip` instead of `python -m pip` for each install command so the dashboard and chat app use the installed packages.

## Start the training website

From the project root, start the Flask website with the Python environment that has the project dependencies installed:

```powershell
.\venv_gpu\Scripts\python.exe "WorkProgress\4-Deployment\dashboard.py"
```

Alternatively, run `START-WebUI.cmd` to use `venv_gpu` and open the dashboard. If you are not using `venv_gpu`, start the dashboard with your chosen Python interpreter after installing all dependencies into that same environment.

Open `http://127.0.0.1:5012`. The sidebar has pages for the crawler, GPT pretraining, SFT, RLHF, and deployment. On the GPT and SFT pages, use the configuration dropdown to select v1.0 or v1.5; the options edit `Configs/v1.json` or `Configs/v1_5.json` and run their matching scripts. Switching with unsaved edits asks for confirmation. Each page has validated settings, live logs and controls. Use the sidebar switches for English or Traditional Chinese and the light or dark theme. The dashboard starts workflows with the same Python interpreter it uses, so install all dependencies in that environment.

To launch only the model chat deployment, run `START-Deployment.cmd`. It uses `venv_gpu` and opens the chat at `http://127.0.0.1:5002` without starting the training dashboard. The deployment health check is available at `/api/health`.

## 1. Collect text (optional)

To enable Gemini filtering, copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `GEMINI_MODEL`. Then run:

```bash
python "WorkProgress/0-Web Crawler/wikisource_crawler.py"
```

The crawler stages downloaded text under `TrainingData/sources/temp_raw_text/`. After stopping the crawler, you can choose to filter staged files; accepted files are saved under `TrainingData/sources/raw_text/`. If filtering is skipped, move the staged files into `TrainingData/sources/raw_text/` before pretraining.
Adjust crawl pacing, retries, and download limits on the crawler page; credentials for optional Gemini filtering remain in `.env`.

### Phase 1: Wikipedia binary dataset (standalone)

`WorkProgress/0-DataCleaning/` keeps runnable scripts at the top level: `clean_raw_text.py` reviews raw files, `prepare_wiki.py` extracts Wikipedia, `tokenize_dataset.py` builds token files, `verify_dataset.py` checks them, and `prepare_sft.py` prepares SFT examples. Shared implementation is in `cleaning_common/`; focused tests are in `tests/`. Existing command-line entry points have not moved.

The v1.5 data pipeline is separate from the existing v1.0 training loop. It does not modify model checkpoints or switch v1.0 pretraining to binary input. With the project environment's NumPy, PyTorch and tiktoken installed, run:

```powershell
.\venv_gpu\Scripts\python.exe "WorkProgress\0-DataCleaning\prepare_wiki.py" --max_mb 2048
.\venv_gpu\Scripts\python.exe "WorkProgress\0-DataCleaning\tokenize_dataset.py"
.\venv_gpu\Scripts\python.exe "WorkProgress\0-DataCleaning\verify_dataset.py"
.\venv_gpu\Scripts\python.exe "WorkProgress\0-DataCleaning\verify_dataset.py" --index-only
```

The extractor streams `TrainingData/sources/temp_raw_text/enwiki-latest-pages-articles.xml.bz2` without unpacking it. `--max_mb` is MiB; the strict cap counts each included title and cleaned body in UTF-8 bytes, not JSONL or index overhead. It stops before an article that would exceed the cap. `TrainingData/prepared/cleaned_wiki/articles.jsonl` preserves document boundaries, titles, page/revision IDs, URLs and cleaned text; its manifest and license notice describe the Wikipedia source. The hash index is `TrainingData/work/dedup.sqlite`. Keep adequate disk space for JSONL, SQLite, binary outputs and temporary files.

The tokenizer combines Wikipedia with existing `raw_text` files, deduplicates normalized text bodies, splits by a deterministic hash of the seed and content, and writes little-endian uint32 tokens and a per-document offset ledger in `TrainingData/prepared/bin_v1_5`. The default validation fraction is 2%; `--seed` and `--val-fraction` are configurable. Exact normalized duplicates are removed, not near-duplicates; Wikipedia titles are omitted from the deduplication hash but included in training text. Raw text retains its own provenance and is not represented as Wikipedia content. EOT is appended to each document; samples may span document boundaries.

Both creation commands refuse to overwrite existing outputs. On failure, `.pending` outputs are retained for inspection; after resolving the error, remove or move only the specific incomplete outputs before retrying. An interruption during final promotion can also leave the final index without the final wiki directory; inspect both before retrying. Verification checks file sizes, unique document hashes, every EOT boundary, one complete-document tokenizer round trip and memmap next-token alignment, and reports peak process RSS. The full scan touches the entire mapping and can have a large working set; `--index-only` measures random indexing in a separate process, including interpreter and PyTorch overhead. Either command can save a new JSON report with `--report PATH`. `MemmapDataset` and `StridedSampler` are available in `WorkProgress/0-DataCleaning/cleaning_common/memmap_dataset.py`; the latter visits each window once in a deterministic constant-memory permutation, rather than a full random shuffle. Small validation splits may require a smaller `--context-length` to verify.

Before pretraining, preview exact duplicates and potentially short texts (including nested `.txt` files):

```powershell
python "WorkProgress\0-DataCleaning\clean_raw_text.py"
```

Duplicates are identified by SHA-256 of the file bytes. Files with fewer than 200 non-whitespace Unicode characters are flagged for manual review; this is only a length heuristic, not a quality judgment. Change the threshold with `--min-characters 500`. To delete extra exact duplicates while keeping the first sorted path, back up your data and run `python "WorkProgress\0-DataCleaning\clean_raw_text.py" --delete-duplicates`. Short files are never deleted just for being short, although duplicate copies of them are removed. The tool skips symbolic-link files, reports decoding or read errors, and does not delete anything if scanning fails.

## 2. Pretrain the GPT model

Add UTF-8 `.txt` files under `TrainingData/sources/raw_text/`, then run:

```bash
python "WorkProgress/1-Training/main.py"
```

The script asks whether to save the model to `Models/Small LLM v1/1-GPT_Checkpoint.pt`, then generates a sample beginning with `One day,`. Default training is substantial and may take a long time, especially on CPU.

### Independent v1.5 pretraining

The independent v1.5 CLI reads `pretraining_v1_5` in `Configs/v1_5.json` and `TrainingData/prepared/bin_v1_5/` without changing the v1.0 workflow. The 254,852,096-parameter configuration has 1024-token context, 1024 dimensions, 16 heads, 12 layers, tied weights, SDPA attention and gradient checkpointing. Formal training requires BF16-capable CUDA; benchmarks also support CPU and float32 fallback. Fused AdamW is used when available. Use the separate v1.5 SFT workflow and select v1.5 for RLHF; legacy v1.0 model checkpoints are incompatible.

On the **GPT pretraining** dashboard page, select **v1.5**, save any changes and choose **Run this stage** to start a new run, or **Resume latest** to continue its latest checkpoint. Keep the dashboard running during training; stopping the workflow loses updates since the last checkpoint. Restart an already-running dashboard after updating its code.

On an RTX 4060 Ti 8 GB, a 100-optimizer-step BF16 benchmark of this configuration measured 5.56 GiB peak reserved GPU memory and about 7,937 tokens/second. Actual available memory and throughput vary with other GPU workloads; a benchmark does not guarantee that a full run will avoid out-of-memory errors.

```powershell
# Benchmark without writing a model checkpoint (800 micro-batches = 100 optimizer steps with accumulation 8).
.\venv_gpu\Scripts\python.exe "WorkProgress\1-Training\train_v1_5.py" --benchmark-micro-batches 800 --report "benchmark.json"
# Start a new v1.5 training run, or resume its existing checkpoint:
.\venv_gpu\Scripts\python.exe "WorkProgress\1-Training\train_v1_5.py"
.\venv_gpu\Scripts\python.exe "WorkProgress\1-Training\train_v1_5.py" --resume "Models\v1_5\256M\1-GPT_v1_5_latest.pt"
```

The current one-epoch budget is 487,696 micro-batches, or 60,962 optimizer steps at batch size 1 and accumulation 8 (499,400,704 tokens). `max_batches` limits **micro-batches per epoch**; the final partial accumulation group uses its actual token count. Learning rate warms up over 1,000 optimizer steps and then decays by cosine to 10% of its initial value. Every 500 optimizer steps and at the epoch boundary, validation runs, `1-GPT_v1_5_latest.pt` is saved, and a temperature 0.8/top-k 40 sample is logged. `1-GPT_v1_5_best.pt` records the best trained validation checkpoint, which may be earlier than the final step. Logs report optimizer steps and actual tokens.

Checkpoints contain model, optimizer and scheduler states, progress, best validation loss and RNG state. Resume requires the same architecture, schedule, relevant training settings and dataset metadata plus binary sizes and modification times; these checks are not a full content hash. Checkpoints are restricted to `Models/v1_5`, legacy checkpoints are rejected, and new runs refuse to overwrite existing checkpoints. Saves use atomic replacement; the best checkpoint is written before the latest. If a save is interrupted, inspect any `.tmp` file before removing it. If only the best checkpoint was written, resume it explicitly; otherwise resume latest and keep best alongside it. Do not change the schedule during resume.

The new checkpoints are stored under `Models/v1_5/256M/`, separate from the previous 77M run's checkpoints and `Models/v1_5/training.log`. The architectures are incompatible; the 256M model starts from scratch. Dashboard logs are stored in its log database. Do not start a second trainer while another trainer is running.

## 3. Run SFT

Edit or extend `TrainingData/sources/SFT-Instructions.jsonl`, then run:

```bash
python "WorkProgress/2-SFT/train_sft.py"
```

By default, this loads `Models/Small LLM v1/1-GPT_Checkpoint.pt` and saves `Models/Small LLM v1/2-SFT_Checkpoint.pt`.

### Independent v1.5 SFT

The separate v1.5 SFT workflow accepts a completed pretraining checkpoint, or an earlier best checkpoint verified against the configured completed checkpoint's architecture, schedule, dataset identity, progress and best loss. These metadata checks do not prove a cryptographic run identity. It does not change the legacy SFT workflow. The deployment app can load v1.5 SFT checkpoints.

Prepare a separate dataset (this refuses to overwrite an existing output):

```powershell
.\venv_gpu\Scripts\python.exe "WorkProgress\0-DataCleaning\prepare_sft.py"
```

It combines local `SFT-Instructions.jsonl`, Dolly (`instruction`, `context`, `response` mapped to `instruction`, `input`, `output`), and a seeded sample of up to 15,000 eligible Wikipedia first paragraphs. It filters short or malformed leads and overly long examples, removes duplicate instruction/input pairs, and creates a deterministic 5% validation split in `TrainingData/sft/v1_5/base/`. Each record retains source metadata; consult `manifest.json` and the Wikipedia license notice before sharing. Dolly is CC BY-SA 3.0 with Databricks and Wikipedia attribution; Wikipedia content has its own attribution/share-alike requirements. The heuristics do not guarantee factual accuracy, clean markup, or a balanced dataset, so review samples before training. The SFT validation split is disjoint by exact prompt/input from SFT training, but it is not isolated from pretraining data or semantically similar prompts.

For the balanced dataset, run `python "WorkProgress/0-DataCleaning/prepare_dialogue_sft.py"` after preparing the original dataset. It creates `TrainingData/sft/v1_5/balanced/train.jsonl`: 66 local examples repeated six times, all 34 persona examples repeated four times, and 3,500 Wikipedia examples. Ten selected articles guarantee representative geography, history, science and technology topics, including China Seas and Python; the remaining 3,490 are seeded random samples from the original training split. The validation set has eight held-out persona prompts, 32 Dolly and 200 Wikipedia examples, disjoint by exact prompt/input and Wikipedia page ID. Its small persona set is not a broad generalization test; validation loss is not comparable to the prior dataset's loss. See `TrainingData/sft/v1_5/balanced/manifest.json` and the original source manifests for counts and attribution. The script refuses to overwrite outputs.

For review, `python "WorkProgress/0-DataCleaning/filter_wiki_sft.py"` creates a separate filtered candidate without altering the dataset used by the existing checkpoint. It rejects Wikipedia responses outside 80–450 characters and obvious lists, disambiguation text, unfinished punctuation and unlikely-English text; other sources are retained. The checks are heuristic and cannot guarantee factual accuracy, language or a complete definition. Review the candidate and its manifest before changing the training configuration; the script never starts training.

After restarting the dashboard, open **Supervised fine-tuning**, select **v1.5**, and choose **Run this stage**, or **Resume latest** after an interruption. The balanced configuration uses two epochs, batch size one, eight accumulation steps, learning rate `2e-5`, linear warmup for 5% of optimizer updates and cosine decay to 10% of that rate. Example-weighted response loss avoids long Wikipedia answers dominating solely because they contain more tokens; the prompt is masked, and truncated responses retain EOT. Validation uses the same example weighting and selects `2-SFT_v1_5_best.pt`; `2-SFT_v1_5_balanced_latest.pt` is used for resume. BF16-capable CUDA is required. Checkpoints are saved at epoch boundaries, so stopping loses progress since the last completed epoch. Resume requires unchanged data, settings and pretraining checkpoints, and both SFT checkpoints, including scheduler state. New runs refuse to overwrite existing checkpoints. If interrupted between writing the first best and latest files, inspect the best file before copying it to the latest path; inspect any `.tmp` file before removing it.

Existing balanced SFT checkpoints can resume after the documented dataset relocation: the old paths are recognized only for these two files, and their content hashes and all other settings must still match. A checkpoint whose configured epochs are already complete cannot be resumed.

For an experimental broader instruction mix, run `python "WorkProgress/0-DataCleaning/prepare_general_sft.py"`; it keeps the balanced data, adds disjoint Dolly instructions and leaves the deployed model and original dataset untouched. It refuses to overwrite an existing candidate. The existing balanced validation set is reused, so its score alone does not establish generalization and comparisons should include held-out tasks and dialogue quality. To train a separate candidate, run:

```powershell
.\venv_gpu\Scripts\python.exe "WorkProgress\2-SFT\train_sft_v1_5.py" --config "Configs\sft_v1_5_general_candidate.json"
```

Candidate checkpoints do not replace the deployed checkpoint. Evaluate their responses before changing `Configs/shared.json`. The model has 254.85M parameters and was pretrained on approximately 499M tokens; additional SFT or preference training cannot guarantee GPT-3-class general capability.

Alternatively:

```powershell
.\venv_gpu\Scripts\python.exe "WorkProgress\2-SFT\train_sft_v1_5.py"
.\venv_gpu\Scripts\python.exe "WorkProgress\2-SFT\train_sft_v1_5.py" --resume
```

## 4. Run RLHF

The RLHF stage page collects preference labels interactively when needed. Since SFT examples only contain the reference answer, a person compares it with a generated response and chooses the preferred answer:

```json
{"prompt":"Explain gravity simply.","chosen":"Gravity is the force that pulls objects toward each other.","rejected":"Gravity is a type of light."}
```

When the preference file is missing, the RLHF page opens an interactive comparison of an SFT answer and a generated answer. Select the better response in the web console to create preference labels. To collect more labels later, run:

```bash
python "WorkProgress/3-RLHF/collect_preferences.py" --append
```

For meaningful alignment, collect a diverse set of human comparisons; the default collection count is only a starting point and can be changed in `Configs/v1.json`.

The RLHF stage also offers a v1.5 configuration in `Configs/v1_5.json`. To prepare a separate v1.5 preference dataset from existing pairs and explicitly selected local chat comparisons, run `python "WorkProgress/3-RLHF/prepare_preferences.py"`. It deduplicates pairs, rejects contradictory labels and splits by prompt; pending comparisons are excluded. The resulting local files may contain private conversations and are ignored by Git. Selecting v1.5 in the dashboard uses the v1.5 model and tokenizer; reward training reports held-out preference accuracy. Its small initial holdout cannot establish general reward quality.

For additional v1.5 comparisons, collect into a separate raw file using `collect_preferences.py --version v1_5 --output "TrainingData/rlhf/v1_5/new_preferences.jsonl"`; add `--append` on subsequent collection runs. Do not append directly to either split. Rebuild a fresh dataset with `prepare_preferences.py --additional "TrainingData/rlhf/v1_5/new_preferences.jsonl" --train NEW_TRAIN --validation NEW_VAL --manifest NEW_MANIFEST`, then point the v1.5 configuration to those files and use new checkpoint paths. Existing datasets and checkpoints are never overwritten.

For an isolated larger reward-model experiment, `prepare_hh_preferences.py` accepts the original `helpful-base/train.jsonl.gz` and `test.jsonl.gz` from [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) at revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`. The files must match the pinned SHA-256 hashes in the script. It retains single-turn pairs within a 128-token prompt and answer budget, excludes exact train/test prompt overlaps, and samples 2,000 training and 300 source-test pairs by default:

```powershell
.\venv_gpu\Scripts\python.exe "WorkProgress\3-RLHF\prepare_hh_preferences.py" --source "TrainingData\rlhf\v1_5\public_hh\source" --output "TrainingData\rlhf\v1_5\public_hh\prepared"
.\venv_gpu\Scripts\python.exe "WorkProgress\3-RLHF\train_reward_model.py" --version v1_5 --data "TrainingData\rlhf\v1_5\public_hh\prepared\train.jsonl" --validation "TrainingData\rlhf\v1_5\public_hh\prepared\test.jsonl" --output "Models\v1_5\256M\3-RLHF_reward_hh_candidate.pt" --epochs 2 --batch-size 4 --learning-rate 0.0001 --freeze-backbone
```

The source is MIT licensed, Copyright (c) 2022 Anthropic; preserve its license and source attribution if redistributing the data. Its authors warn it can contain offensive or unsafe content and **must not be used to supervise a dialogue model**. Filtering and in-domain preference accuracy do not establish content safety, factual quality or real-world alignment; this experimental reward model does not replace the deployed policy. Test on independent local preferences and safety evaluations before any PPO use.

To reduce the risk of optimizing against an unreliable reward model, v1.5 PPO refuses to run unless its reward checkpoint records at least 100 training pairs, 30 held-out pairs and 60% held-out accuracy. These are conservative minimum checks, not a guarantee of safe or useful behavior. For explicitly isolated experiments only, the PPO CLI accepts `--experimental-allow-unvalidated-reward`; the dashboard does not bypass the checks. New v1.5 RLHF outputs use separate candidate paths and do not overwrite existing models.

For reproducible single-turn and history probes, run `python "WorkProgress/4-Deployment/evaluate_chat.py" --checkpoint <checkpoint> --output <new-report.json>`. Review the actual responses for factual accuracy; this small fixed probe is not a GPT-3 benchmark.

Then train the preference reward model and optimize the SFT model with PPO:

```bash
python "WorkProgress/3-RLHF/train_reward_model.py"
python "WorkProgress/3-RLHF/train_ppo.py"
```

The reward model freezes its GPT backbone by default. Pass `--train-backbone` to fine-tune it too, at a substantially higher memory cost. PPO saves its policy to `Models/Small LLM v1/3-RLHF_Checkpoint.pt`.

PPO's `max_new_tokens` must be at most the SFT checkpoint's context length minus two. Keep it considerably smaller (for example 32 or 64 for a 256-token context) so more of each prompt is retained. The dashboard checks this against the checkpoint before collecting preferences or training the reward model; the CLI performs the same check.

The deployment stage page starts the chat app at the configured local port (default `http://127.0.0.1:5002`), using the configured checkpoint and generation settings. It opens a browser tab when the server is ready; if popups are blocked, use the deployment URL on the page. The configured default is `Models/v1_5/256M/2-SFT_v1_5_best.pt`, created at the first completed SFT epoch; starting before it exists reports an error instead of loading a different model. To use a legacy model, change the deployment checkpoint path in the dashboard to its checkpoint. The legacy default RLHF path alone falls back to the legacy SFT checkpoint if unavailable. Restart the chat app to load a newly saved checkpoint.

The default response limit is 256 tokens. For v1.5, repetition penalty 1.2 applies only to tokens generated in the current response. Generation stops early when the end-of-text token is sampled, or at the optional configured sentence boundary; the token limit remains a hard cap. These controls do not guarantee a correct or non-repetitive answer. A/B preference mode is disabled by default; `allow_training_mode` can enable it again. The dashboard runs only one stage at a time; stop training before starting deployment there. Running the two separately can exceed available GPU memory.

The chat page supports English, Traditional Chinese, and a dark theme. Its cache indicator reports whether the input-language translation was reused from the current process's bounded, in-memory cache; it is not a model KV-cache or generated-response cache. Language detection and translation may use external services.

Conversations are stored in the current browser's local storage and survive reloads. **Clear chat** asks for confirmation and removes this browser's chat history, not saved training preferences or the server's translation cache. Ordinary chat sends recent English prompt/response pairs back to the model, retaining only complete recent turns that fit the checkpoint's context window; long conversations are therefore truncated, and small models may not reliably follow context. Training-mode comparisons remain independent and are not included in this context.

Other local applications can call `GET http://127.0.0.1:5002/api/chat?message=Hello` (URL-encode the message) or send `POST /api/chat` with JSON `{"message":"Hello"}`. Responses are JSON, for example `{"response":"Hello!","language":"en","translation_cache_hit":false,"context":{"prompt":"Hello","response":"Hello!"}}`. For conversational POST requests, include an optional `history` array containing up to 20 previous English `context` pairs in chronological order. Requests are stateless: the caller keeps its own history. Empty messages, messages over 4000 characters, and invalid history return HTTP 400. The endpoint does not enable cross-origin browser access or authenticate callers. GET query strings may appear in browser history, proxies, or server logs; use POST for private prompts. Translation may send text to external services. The built-in server binds to localhost; do not expose it publicly without authentication, HTTPS, and appropriate access controls.

Chat training mode is opt-in. Each submitted message is saved to `TrainingData/rlhf/Temp_Preferences.jsonl` before generation, and two answers are presented for comparison. Empty or duplicate responses are retried up to four total generations, using a higher sampling temperature for the final two; this can take longer and does not guarantee better answers. You may write your own better answer instead of choosing A or B; select the model answer it should be compared against. If only one answer is available, you can also write a better answer to compare with it. Corrections are translated to English when necessary. Records marked `selected` contain the English `prompt`, `chosen`, and `rejected` values used by the model, plus the original message and displayed answers. Pending or failed records are not valid training pairs. Review the selected records and manually copy only approved `prompt`/`chosen`/`rejected` JSONL records to `TrainingData/rlhf/RLHF_Preferences.jsonl`; nothing is merged automatically. These files can contain private text; temporary preferences are ignored by Git, but reviewed and training preference files are tracked.

Run history and console output are stored in `WorkProgress/4-Deployment/Logs/dashboard.sqlite3`. On the first start after this change, existing history is copied from the old database if present; the old file is retained as a backup. CPU/RAM telemetry is always available; NVIDIA GPU utilization, memory, and temperature are shown when `nvidia-smi` is available. The website binds to `127.0.0.1`; exposing it beyond localhost requires a separately secured deployment with authentication and HTTPS. It only starts the project's fixed workflow scripts.

Model checkpoints, the preference dataset, and collected text are excluded from Git by `.gitignore`.
