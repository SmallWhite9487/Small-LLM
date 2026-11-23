# Small-LLM

Small-LLM is an educational project for training a compact GPT-style language model with PyTorch. The workflow is organized into text collection, pretraining, supervised fine-tuning (SFT), reinforcement learning from human feedback (RLHF), and deployment. Tokenization uses `tiktoken`; training uses CUDA when available and otherwise runs on the CPU.

## Project layout

- `WorkProgress/0-Web Crawler/` — Wikisource crawler and its dependencies.
- `WorkProgress/1-Training/` — GPT architecture and pretraining workflow.
- `WorkProgress/2-SFT/` — supervised fine-tuning workflow.
- `WorkProgress/3-RLHF/` — reward-model and PPO workflows.
- `WorkProgress/4-Deployment/` — bilingual training website, stage pages, model chat app, and dependencies.
- `Models/` — model checkpoints from each training stage.
- `TrainingData/raw_text/` — text corpus used for pretraining.
- `TrainingData/temp_raw_text/` — crawler staging area.
- `TrainingData/Config.json` — stage-specific settings for the crawler, training, RLHF, and deployment.
- `TrainingData/RLHF_Preferences.jsonl` — reviewed preference pairs used by RLHF.
- `TrainingData/Temp_Preferences.jsonl` — locally collected chat preferences awaiting review.
- `TrainingData/SFT-Instructions.jsonl` — instruction examples used for SFT.

Model checkpoints use these names:

1. `Models/1-GPT_Checkpoint.pt` — pretrained GPT model.
2. `Models/2-SFT_Checkpoint.pt` — instruction fine-tuned model.
3. `Models/3-RLHF_Checkpoint.pt` — PPO-optimized policy.

The auxiliary reward model is saved as `Models/3-RLHF_Reward_Model.pt`.

Change training hyperparameters and default input/output paths in `TrainingData/Config.json`. Command-line arguments override config values where supported.

## Setup

Run commands from the project root. Install the base training dependencies:

```bash
python -m pip install torch tiktoken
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

Open `http://127.0.0.1:5012`. The sidebar has independent pages for the crawler, GPT pretraining, SFT, RLHF, and deployment. Each page has editable, validated settings for that stage, explanations, live process logs, and start/stop controls. Use the sidebar switches for English or Traditional Chinese and the light or dark theme. The dashboard starts workflows with the same Python interpreter it uses, so install all dependencies in that environment.

## 1. Collect text (optional)

To enable Gemini filtering, copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `GEMINI_MODEL`. Then run:

```bash
python "WorkProgress/0-Web Crawler/wikisource_crawler.py"
```

The crawler stages downloaded text under `TrainingData/temp_raw_text/`. After stopping the crawler, you can choose to filter staged files; accepted files are saved under `TrainingData/raw_text/`. If filtering is skipped, move the staged files into `TrainingData/raw_text/` before pretraining.
Adjust crawl pacing, retries, and download limits on the crawler page; credentials for optional Gemini filtering remain in `.env`.

Before pretraining, preview exact duplicates and potentially short texts (including nested `.txt` files):

```powershell
python "TrainingData\clean_raw_text.py"
```

Duplicates are identified by SHA-256 of the file bytes. Files with fewer than 200 non-whitespace Unicode characters are flagged for manual review; this is only a length heuristic, not a quality judgment. Change the threshold with `--min-characters 500`. To delete extra exact duplicates while keeping the first sorted path, back up your data and run `python "TrainingData\clean_raw_text.py" --delete-duplicates`. Short files are never deleted just for being short, although duplicate copies of them are removed. The tool skips symbolic-link files, reports decoding or read errors, and does not delete anything if scanning fails.

## 2. Pretrain the GPT model

Add UTF-8 `.txt` files under `TrainingData/raw_text/`, then run:

```bash
python "WorkProgress/1-Training/main.py"
```

The script asks whether to save the model to `Models/1-GPT_Checkpoint.pt`, then generates a sample beginning with `One day,`. Default training is substantial and may take a long time, especially on CPU.

## 3. Run SFT

Edit or extend `TrainingData/SFT-Instructions.jsonl`, then run:

```bash
python "WorkProgress/2-SFT/train_sft.py"
```

By default, this loads `Models/1-GPT_Checkpoint.pt` and saves `Models/2-SFT_Checkpoint.pt`.

## 4. Run RLHF

The RLHF stage page collects preference labels interactively when needed. Since SFT examples only contain the reference answer, a person compares it with a generated response and chooses the preferred answer:

```json
{"prompt":"Explain gravity simply.","chosen":"Gravity is the force that pulls objects toward each other.","rejected":"Gravity is a type of light."}
```

When the preference file is missing, the RLHF page opens an interactive comparison of an SFT answer and a generated answer. Select the better response in the web console to create preference labels. To collect more labels later, run:

```bash
python "WorkProgress/3-RLHF/collect_preferences.py" --append
```

For meaningful alignment, collect a diverse set of human comparisons; the default collection count is only a starting point and can be changed in `TrainingData/Config.json`.

Then train the preference reward model and optimize the SFT model with PPO:

```bash
python "WorkProgress/3-RLHF/train_reward_model.py"
python "WorkProgress/3-RLHF/train_ppo.py"
```

The reward model freezes its GPT backbone by default. Pass `--train-backbone` to fine-tune it too, at a substantially higher memory cost. PPO saves its policy to `Models/3-RLHF_Checkpoint.pt`.

PPO's `max_new_tokens` must be at most the SFT checkpoint's context length minus two. Keep it considerably smaller (for example 32 or 64 for a 256-token context) so more of each prompt is retained. The dashboard checks this against the checkpoint before collecting preferences or training the reward model; the CLI performs the same check.

The deployment stage page starts the chat app at the configured local port (default `http://127.0.0.1:5002`), using the configured checkpoint and generation settings. It opens a browser tab when the server is ready; if popups are blocked, use the deployment URL on the page. The chat app prefers the RLHF checkpoint and falls back to SFT when the default RLHF checkpoint is unavailable.

The chat page supports English, Traditional Chinese, and a dark theme. Its cache indicator reports whether the input-language translation was reused from the current process's bounded, in-memory cache; it is not a model KV-cache or generated-response cache. Language detection and translation may use external services.

Conversations are stored in the current browser's local storage and survive reloads. **Clear chat** asks for confirmation and removes this browser's chat history, not saved training preferences or the server's translation cache. Ordinary chat sends recent English prompt/response pairs back to the model, retaining only complete recent turns that fit the checkpoint's context window; long conversations are therefore truncated, and small models may not reliably follow context. Training-mode comparisons remain independent and are not included in this context.

Other local applications can call `GET http://127.0.0.1:5002/api/chat?message=Hello` (URL-encode the message) or send `POST /api/chat` with JSON `{"message":"Hello"}`. Responses are JSON, for example `{"response":"Hello!","language":"en","translation_cache_hit":false,"context":{"prompt":"Hello","response":"Hello!"}}`. For conversational POST requests, include an optional `history` array containing up to 20 previous English `context` pairs in chronological order. Requests are stateless: the caller keeps its own history. Empty messages, messages over 4000 characters, and invalid history return HTTP 400. The endpoint does not enable cross-origin browser access or authenticate callers. GET query strings may appear in browser history, proxies, or server logs; use POST for private prompts. Translation may send text to external services. The built-in server binds to localhost; do not expose it publicly without authentication, HTTPS, and appropriate access controls.

Chat training mode is opt-in. Each submitted message is saved to `TrainingData/Temp_Preferences.jsonl` before generation, and two answers are presented for comparison. Empty or duplicate responses are retried up to four total generations, using a higher sampling temperature for the final two; this can take longer and does not guarantee better answers. You may write your own better answer instead of choosing A or B; select the model answer it should be compared against. If only one answer is available, you can also write a better answer to compare with it. Corrections are translated to English when necessary. Records marked `selected` contain the English `prompt`, `chosen`, and `rejected` values used by the model, plus the original message and displayed answers. Pending or failed records are not valid training pairs. Review the selected records and manually copy only approved `prompt`/`chosen`/`rejected` JSONL records to `TrainingData/RLHF_Preferences.jsonl`; nothing is merged automatically. Both files can contain private text and are ignored by Git.

Run history and console output are stored in `WorkProgress/4-Deployment/Logs/dashboard.sqlite3`. On the first start after this change, existing history is copied from the old database if present; the old file is retained as a backup. CPU/RAM telemetry is always available; NVIDIA GPU utilization, memory, and temperature are shown when `nvidia-smi` is available. The website binds to `127.0.0.1`; exposing it beyond localhost requires a separately secured deployment with authentication and HTTPS. It only starts the project's fixed workflow scripts.

Model checkpoints, the preference dataset, and collected text are excluded from Git by `.gitignore`.
