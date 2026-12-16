import argparse
import asyncio
import html
import inspect
import ipaddress
import json
import os
import re
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import torch
from deep_translator import MyMemoryTranslator
from flask import Flask, jsonify, render_template, request
from googletrans import Translator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "1-Training"))
sys.path.insert(0, str(PROJECT_ROOT / "WorkProgress" / "2-SFT"))
sys.path.insert(0, str(PROJECT_ROOT))

from main import GPTModel, Tokenizer
from model_v1_5 import GPTV15
from configuration import load_config
from train_sft import format_prompt


TEMP_PREFERENCES_PATH = PROJECT_ROOT / "TrainingData" / "rlhf" / "Temp_Preferences.jsonl"


class PreferenceStore:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def create(self, message):
        record = {"id": uuid.uuid4().hex, "status": "pending", "message": message}
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a+b") as file:
                file.seek(0, os.SEEK_END)
                if file.tell():
                    file.seek(-1, os.SEEK_END)
                    if file.read(1) != b"\n":
                        file.write(b"\n")
                file.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
        return record["id"]

    def update(self, record_id, update):
        with self.lock:
            records = []
            found = False
            with self.path.open(encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record.get("id") == record_id:
                        update(record)
                        found = True
                    records.append(record)
            if not found:
                raise ValueError("Preference record not found.")
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, delete=False
                ) as file:
                    temporary_path = Path(file.name)
                    for record in records:
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                os.replace(temporary_path, self.path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)


class TranslationCache:
    def __init__(self, limit=128):
        self.entries = OrderedDict()
        self.limit = limit
        self.lock = threading.Lock()

    def translate(self, text, service):
        with self.lock:
            if text in self.entries:
                self.entries.move_to_end(text)
                return (*self.entries[text], True)
        result = service.translate_to_english(text)
        with self.lock:
            self.entries[text] = result
            self.entries.move_to_end(text)
            if len(self.entries) > self.limit:
                self.entries.popitem(last=False)
        return (*result, False)


class TranslationError(RuntimeError):
    pass


class NoDistinctResponsesError(ValueError):
    pass


class CloudflareRealIPMiddleware:
    """Replace the local Cloudflare Tunnel address with its verified client IP header."""

    local_proxy_addresses = {"127.0.0.1", "::1"}

    def __init__(self, app):
        self.app = app

    def __call__(self, environ, start_response):
        if environ.get("REMOTE_ADDR") in self.local_proxy_addresses:
            forwarded_ip = environ.get("HTTP_CF_CONNECTING_IP")
            if not forwarded_ip:
                forwarded_ip = environ.get("HTTP_X_FORWARDED_FOR", "").split(",")[0].strip()
            try:
                environ["REMOTE_ADDR"] = str(ipaddress.ip_address(forwarded_ip))
            except (TypeError, ValueError):
                pass
        return self.app(environ, start_response)


class TranslationService:
    """Detect a user's language and use English as the model's internal language."""

    def __init__(self, translator=None):
        self.translator = translator
        self.memory_languages = MyMemoryTranslator(
            source="english", target="japanese"
        ).get_supported_languages(as_dict=True)

    @staticmethod
    async def _resolve(result):
        if inspect.isawaitable(result):
            return await result
        return result

    def _create_translator(self):
        return self.translator or Translator()

    def _memory_language_name(self, language_code):
        normalized_code = language_code.lower().replace("_", "-")
        for name, code in self.memory_languages.items():
            if code.lower() == normalized_code:
                return name

        base_code = normalized_code.split("-", 1)[0]
        for name, code in self.memory_languages.items():
            if code.lower().split("-", 1)[0] == base_code:
                return name
        raise TranslationError(f"Unsupported translation language: {language_code}")

    def _translate(self, text, source_language, target_language):
        return MyMemoryTranslator(
            source=self._memory_language_name(source_language),
            target=self._memory_language_name(target_language),
        ).translate(text)

    @staticmethod
    def _detect_script_language(text):
        if re.search(r"[\u3040-\u30ff]", text):
            return "ja"
        if re.search(r"[\u4e00-\u9fff]", text):
            return "zh-cn"
        if re.search(r"[\u0400-\u052f]", text):
            return "ru"
        if re.search(r"[\uac00-\ud7af]", text):
            return "ko"
        if re.search(r"[\u0600-\u06ff]", text):
            return "ar"
        if re.search(r"[\u0900-\u097f]", text):
            return "hi"
        if re.search(r"[\u0e00-\u0e7f]", text):
            return "th"
        if re.search(r"[\u0370-\u03ff]", text):
            return "el"
        if re.search(r"[\u0590-\u05ff]", text):
            return "he"
        return None

    def translate_to_english(self, text):
        try:
            return asyncio.run(self._translate_to_english(text))
        except Exception as error:
            raise TranslationError(f"Could not translate the message: {error}") from error

    async def _translate_to_english(self, text):
        translator = self._create_translator()
        source_language = self._detect_script_language(text)
        if source_language is None:
            source_language = (await self._resolve(translator.detect(text))).lang
        if source_language == "en":
            return text, source_language
        return self._translate(text, source_language, "en"), source_language

    def translate_from_english(self, text, target_language):
        if target_language == "en" or not text:
            return text
        try:
            return asyncio.run(self._translate_from_english(text, target_language))
        except Exception as error:
            raise TranslationError(f"Could not translate the response: {error}") from error

    async def _translate_from_english(self, text, target_language):
        return self._translate(text, "en", target_language)


class V15Tokenizer(Tokenizer):
    def encode(self, text):
        return self.enc.encode(text, disallowed_special=())


def load_model(checkpoint_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid model checkpoint: expected a dictionary.")
    version = checkpoint.get("arch_version")
    settings = checkpoint["model_config"]
    weights = checkpoint.pop("model_state_dict")
    checkpoint.pop("optimizer_state_dict", None)
    if version in ("v1.5", "v1.5-sft", "v1.5-rlhf"):
        tokenizer = V15Tokenizer()
        if settings["vocab_size"] != tokenizer.enc.n_vocab:
            raise ValueError("v1.5 checkpoint vocabulary does not match cl100k_base.")
        if version == "v1.5" and (
            checkpoint.get("context_length") != settings["context_length"]
            or checkpoint.get("weight_tying") != settings["weight_tying"]
        ):
            raise ValueError("v1.5 checkpoint architecture metadata is inconsistent.")
        if settings["weight_tying"] and not torch.equal(
            weights["token_embedding.weight"], weights["output_head.weight"]
        ):
            raise ValueError("v1.5 checkpoint has conflicting tied weights.")
        model = GPTV15(**settings)
    elif version is None:
        model = GPTModel(**settings)
        tokenizer = Tokenizer()
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {version!r}")
    model.load_state_dict(weights, strict=True)
    del weights
    model.to(device)
    model.eval()
    return model, tokenizer, device, checkpoint


def resolve_checkpoint(checkpoint_path=None):
    if checkpoint_path is not None:
        return checkpoint_path
    deployment_config = load_config().get("deployment", {})
    configured_checkpoint = deployment_config.get("checkpoint_path")
    default_rlhf_paths = (
        PROJECT_ROOT / "Models" / "Small LLM v1" / "3-RLHF_Checkpoint.pt",
        PROJECT_ROOT / "Models" / "3-RLHF_Checkpoint.pt",
    )
    if configured_checkpoint:
        candidate = Path(configured_checkpoint)
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        if candidate.is_file():
            return candidate
        if candidate not in default_rlhf_paths:
            raise FileNotFoundError(f"Configured chat checkpoint not found: {candidate}")
        fallback_paths = (candidate.with_name("2-SFT_Checkpoint.pt"),)
    else:
        fallback_paths = tuple(path.with_name("2-SFT_Checkpoint.pt") for path in default_rlhf_paths)
    for fallback_checkpoint in fallback_paths:
        if fallback_checkpoint.is_file():
            return fallback_checkpoint
    raise FileNotFoundError(
        "No chat checkpoint found. Train an SFT model or provide --checkpoint."
    )


def format_duration(seconds):
    seconds = round(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes}m {seconds}s" if hours else f"{minutes}m {seconds}s"


def build_model_info(model, checkpoint, checkpoint_path, max_new_tokens, sentence_stop_after):
    metadata = checkpoint.get("training_metadata", {})
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    weight_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    config = checkpoint["model_config"]
    checkpoint_modified_at = datetime.fromtimestamp(
        checkpoint_path.stat().st_mtime
    ).astimezone()
    trained_at = metadata.get(
        "started_at",
        checkpoint_modified_at.isoformat(),
    )
    duration = metadata.get("duration_seconds")
    training_time = (
        format_duration(duration)
        if duration is not None
        else checkpoint_modified_at.strftime("%Y-%m-%d %H:%M:%S %Z (checkpoint modified)")
    )
    rows = [
        ("Author", "SmallWhite"),
        ("Model Name", "Small LLM v1.5" if checkpoint.get("arch_version") in ("v1.5", "v1.5-sft", "v1.5-rlhf") else "Small LLM v1"),
        ("Parameters", f"{total_parameters:,} ({total_parameters / 1_000_000:.2f}M)"),
        ("Weight size", f"{weight_bytes / (1024 ** 2):.2f} MiB"),
        ("Training time", training_time),
        ("Training started", trained_at),
        ("Architecture", f"{config['num_layers']} layers, {config['num_heads']} heads, {config['emb_dim']} dimensions"),
        ("Context length", str(config["context_length"])),
        ("Generation", f"max {max_new_tokens} tokens; sentence stop {sentence_stop_after or 'off'}"),
    ]
    if metadata.get("algorithm"):
        rows.append(("Training method", metadata["algorithm"]))
        if "mean_reward" in metadata:
            rows.append(("Mean reward", f"{metadata['mean_reward']:.4f}"))
    elif metadata:
        rows.append(("SFT settings", f"{metadata['epochs']} epochs, batch {metadata['batch_size']}, lr {metadata['learning_rate']}, {metadata['examples']} examples"))
    return "<dl>" + "".join(
        f'<dt data-i18n="info_{label.lower().replace(" ", "_")}">{html.escape(label)}</dt>'
        f"<dd>{html.escape(value)}</dd>" for label, value in rows
    ) + "</dl>"


def create_app(
    model,
    tokenizer,
    device,
    max_new_tokens,
    sentence_stop_after,
    model_info,
    translation_service=None,
    preference_path=TEMP_PREFERENCES_PATH,
    repetition_penalty=1.0,
    allow_training_mode=True,
):
    app = Flask(__name__, root_path=str(Path(__file__).resolve().parent))
    app.wsgi_app = CloudflareRealIPMiddleware(app.wsgi_app)
    translation_service = translation_service or TranslationService()
    translation_cache = TranslationCache()
    preference_store = PreferenceStore(preference_path)

    @app.get("/api/health")
    def api_health():
        response = jsonify(status="ok")
        response.headers["Access-Control-Allow-Origin"] = "*"
        return response

    @app.get("/")
    def index():
        return render_template("chat.html", model_info=model_info, allow_training_mode=allow_training_mode)

    @app.before_request
    def check_training_origin():
        if request.path in {"/api/chat", "/api/preferences"}:
            origin = request.headers.get("Origin")
            if ((origin and urlsplit(origin).netloc.lower() != request.host.lower())
                    or request.headers.get("Sec-Fetch-Site") == "cross-site"):
                return jsonify(error="Cross-origin requests are not allowed."), 403

    @app.after_request
    def prevent_chat_caching(response):
        if request.path == "/api/chat":
            response.headers["Cache-Control"] = "no-store"
        return response

    def generate_response(english_message, temperature=0.6, history=None):
        prompt = format_prompt(english_message, "")
        if history:
            for turn in reversed(history):
                previous = format_prompt(turn["prompt"], "") + turn["response"] + "\n"
                if len(tokenizer.encode(previous + prompt)) > model.context_length:
                    break
                prompt = previous + prompt
        input_ids = torch.tensor([tokenizer.encode(prompt)], device=device)
        next_instruction_tokens = tokenizer.encode("### Instruction:")

        def response_is_complete(token_ids):
            if sentence_stop_after == 0:
                return False
            generated_tokens = token_ids[input_ids.size(1):].tolist()
            if len(generated_tokens) < sentence_stop_after:
                return False
            generated_text = tokenizer.decode(generated_tokens).strip()
            return bool(re.search(r"[.!?](?:\s|$)", generated_text))

        generation_options = {}
        if isinstance(model, GPTV15):
            generation_options["repetition_penalty"] = repetition_penalty
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=40,
            eos_token_id=tokenizer.enc.eot_token,
            stop_token_sequences=[next_instruction_tokens],
            stop_callback=response_is_complete,
            **generation_options,
        )
        generated_tokens = output_ids[0, input_ids.size(1):].tolist()
        if generated_tokens and generated_tokens[-1] == tokenizer.enc.eot_token:
            generated_tokens.pop()
        return tokenizer.decode(generated_tokens).split("### Instruction:", 1)[0].strip()

    @app.route("/api/chat", methods=["GET", "POST"])
    def chat():
        record_id = None
        try:
            data = {"message": request.args.get("message", "")} if request.method == "GET" else request.get_json(silent=True)
            if not isinstance(data, dict):
                raise ValueError("Request must be a JSON object.")
            message = data.get("message", "")
            if not isinstance(message, str):
                raise ValueError("Message must be a string.")
            message = message.strip()
            if not message:
                raise ValueError("Message cannot be empty")
            training = data.get("training", False)
            if not isinstance(training, bool):
                raise ValueError("Training mode must be true or false.")
            if training and not allow_training_mode:
                return jsonify(error="Preference comparison mode is disabled."), 403
            history = data.get("history", [])
            if (not isinstance(history, list) or len(history) > 20
                    or any(not isinstance(turn, dict)
                           or not isinstance(turn.get("prompt"), str)
                           or not isinstance(turn.get("response"), str)
                           or not turn["prompt"].strip() or not turn["response"].strip()
                           or len(turn["prompt"]) > 4000 or len(turn["response"]) > 4000
                           for turn in history)):
                raise ValueError("History must contain at most 20 non-empty prompt/response pairs.")
            if len(message) > 4000:
                raise ValueError("Message must not exceed 4000 characters.")
            if training:
                record_id = preference_store.create(message)
            english_message, user_language, cache_hit = translation_cache.translate(message, translation_service)
            if not training:
                english_response = generate_response(english_message, history=history)
                response = translation_service.translate_from_english(english_response, user_language)
                return jsonify(response=response, language=user_language, translation_cache_hit=cache_hit,
                               context={"prompt": english_message, "response": english_response})

            candidates = []
            responses = []
            for attempt in range(4):
                candidate = generate_response(english_message, temperature=0.6 if attempt < 2 else 1.0)
                if not candidate or candidate in candidates:
                    continue
                response = translation_service.translate_from_english(candidate, user_language)
                if not response or response in responses:
                    continue
                candidates.append(candidate)
                responses.append(response)
                if len(candidates) == 2:
                    break
            if not candidates:
                raise NoDistinctResponsesError(
                    "The model could not produce a non-empty answer after four attempts."
                )

            def save_candidates(record):
                record.update(prompt=english_message, candidate_a=candidates[0], response_a=responses[0])
                if len(candidates) == 2:
                    record.update(status="awaiting_selection", candidate_b=candidates[1], response_b=responses[1])
                else:
                    record["status"] = "awaiting_correction"

            preference_store.update(record_id, save_candidates)
            return jsonify(preference_id=record_id, responses=responses, language=user_language,
                           translation_cache_hit=cache_hit, needs_correction=len(candidates) == 1)
        except (TypeError, ValueError, TranslationError) as error:
            if record_id is not None:
                try:
                    preference_store.update(record_id, lambda record: record.update(status="failed"))
                except (OSError, ValueError, json.JSONDecodeError):
                    app.logger.exception("Could not update failed preference record %s", record_id)
            if isinstance(error, NoDistinctResponsesError):
                return jsonify(error=str(error), error_code="no_distinct_responses"), 400
            return jsonify(error=str(error)), 400
        except OSError as error:
            app.logger.exception("Could not save preference data")
            return jsonify(error=f"Could not save preference data: {error}"), 500

    @app.post("/api/preferences")
    def choose_preference():
        data = request.get_json(silent=True) or {}
        if (not isinstance(data, dict) or not isinstance(data.get("id"), str)
                or not isinstance(data.get("choice"), str) or data["choice"] not in {"A", "B", "correction"}):
            return jsonify(error="A preference ID and choice A, B, or correction are required."), 400

        correction = None
        if data["choice"] == "correction":
            rejected_choice = data.get("rejected_choice")
            if rejected_choice is not None and rejected_choice not in ("A", "B"):
                return jsonify(error="Select model answer A or B to compare."), 400
            correction = data.get("answer")
            if not isinstance(correction, str) or not correction.strip():
                return jsonify(error="Enter a non-empty improved answer."), 400
            correction = correction.strip()
            try:
                english_correction, _ = translation_service.translate_to_english(correction)
            except TranslationError as error:
                return jsonify(error=str(error)), 400
            if not english_correction or not english_correction.strip():
                return jsonify(error="The translated answer is empty."), 400
            english_correction = english_correction.strip()

        def save_choice(record):
            if data["choice"] == "correction":
                status = record.get("status")
                if status == "awaiting_selection":
                    if rejected_choice not in ("A", "B"):
                        raise ValueError("Select model answer A or B to compare.")
                    rejected = record[f"candidate_{rejected_choice.lower()}"]
                elif status == "awaiting_correction":
                    if rejected_choice not in (None, "A"):
                        raise ValueError("Only model answer A is available.")
                    rejected = record["candidate_a"]
                else:
                    raise ValueError("This preference is not awaiting a correction.")
                if english_correction == rejected:
                    raise ValueError("The improved answer must differ from the model's answer.")
                record.update(status="selected", chosen=english_correction,
                              rejected=rejected, chosen_display=correction,
                              source="human_correction")
                return
            if record.get("status") != "awaiting_selection":
                raise ValueError("This preference is not awaiting a selection.")
            first, second = record["candidate_a"], record["candidate_b"]
            chosen, rejected = (first, second) if data["choice"] == "A" else (second, first)
            record.update(status="selected", chosen=chosen, rejected=rejected)

        try:
            preference_store.update(data["id"], save_choice)
        except (ValueError, KeyError) as error:
            return jsonify(error=str(error)), 400
        except OSError as error:
            app.logger.exception("Could not save preference selection")
            return jsonify(error=f"Could not save preference selection: {error}"), 500
        return jsonify(saved=True)

    return app


def main():
    deployment_config = load_config().get("deployment", {})
    parser = argparse.ArgumentParser(description="Serve a local web chat UI for the fine-tuned model.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--port", type=int, default=deployment_config.get("port", 5002))
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=deployment_config.get("max_new_tokens", 1024),
    )
    parser.add_argument(
        "--sentence-stop-after",
        type=int,
        default=deployment_config.get("sentence_stop_after", 24),
        help="Stop after the first complete sentence once this many tokens have been generated; use 0 to disable.",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be greater than zero")
    repetition_penalty = deployment_config.get("repetition_penalty", 1.0)
    if not isinstance(repetition_penalty, (int, float)) or not 1 <= repetition_penalty < float("inf"):
        parser.error("deployment repetition_penalty must be finite and at least 1")
    allow_training_mode = deployment_config.get("allow_training_mode", True)
    if not isinstance(allow_training_mode, bool):
        parser.error("deployment allow_training_mode must be true or false")
    args.checkpoint = resolve_checkpoint(args.checkpoint)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {args.checkpoint}")

    model, tokenizer, device, checkpoint = load_model(args.checkpoint)
    sentence_stop_after = args.sentence_stop_after
    if sentence_stop_after < 0:
        parser.error("--sentence-stop-after must be 0 or greater")
    model_info = build_model_info(
        model, checkpoint, args.checkpoint, args.max_new_tokens, sentence_stop_after
    )
    app = create_app(
        model, tokenizer, device, args.max_new_tokens, sentence_stop_after, model_info,
        repetition_penalty=repetition_penalty, allow_training_mode=allow_training_mode,
    )
    print(f"Chat UI: http://127.0.0.1:{args.port}")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()