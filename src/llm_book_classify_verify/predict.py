from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from threading import Lock, local
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pandas as pd
import yaml

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None

from openai import OpenAI
from tqdm import tqdm

DEFAULT_PROMPT = """
You are a library classification assistant.
Given bibliographic metadata, predict the most likely full Dewey Decimal Classification (DDC).

Rules:
1) Return one full DDC value only (not just hundred-bucket), e.g. 305.8, 823.912, 641.5.
2) If uncertain, return the most likely DDC based on the provided fields.
3) Output only the DDC value. No explanation. No JSON.

Book metadata:
{book_info}
""".strip()

# Error classes that should not be retried: retrying cannot change the outcome.
NON_RETRYABLE_MARKERS = (
    "invalid api key",
    "invalid_api_key",
    "authentication",
    "unauthorized",
    "permission",
    "400",
    "401",
    "402",
    "403",
    "404",
    "422",
    "invalid request",
    "bad request",
)
RATE_LIMIT_MARKERS = ("429", "rate limit", "too many requests", "throttl", "quota")

# Errors that make the whole run pointless to continue. They abort every
# remaining call instead of being recorded as ordinary per-row failures.
QUOTA_EXHAUSTED_MARKERS = (
    "insufficient_quota",
    "quota_exceeded",
    "quota exceeded",
    "exceeded your current quota",
    "billing_hard_limit_reached",
    "credit balance",
    "insufficient balance",
    "free tier",
    "usage limit",
    "额度不足",
    "额度耗尽",
    "余额不足",
)
QUOTA_EXHAUST_CONTEXT = (
    "exceed", "insufficient", "exhaust", "run out", "limit reached", "depleted", "used up"
)
FATAL_AUTH_MARKERS = (
    "invalid api key",
    "invalid_api_key",
    "authentication",
    "unauthorized",
    "permission denied",
    "401",
    "403",
)


class RunAbortError(RuntimeError):
    """Global API failure (quota/auth): abort the whole prediction run."""


class MinIntervalLimiter:
    """Per-model rate limiter: at most `rpm` starts per minute, smoothed."""

    def __init__(self, rpm: float) -> None:
        self.min_interval = 60.0 / max(1.0, float(rpm))
        self._lock = Lock()
        self._next_start = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_start)
            self._next_start = start + self.min_interval
        delay = start - now
        if delay > 0:
            time.sleep(delay)


@dataclass(frozen=True)
class ModelRuntime:
    models: list[str]
    temperature: float | None
    max_tokens: int | None
    enable_thinking: bool | None
    retries: int
    thinking_budget_tokens: int | None = None


@dataclass(frozen=True)
class InputVariant:
    code: str
    fields: list[str]


@dataclass(frozen=True)
class ApiRuntime:
    api_key_env: str
    api_key: str
    base_url: str
    platform: str = "qianwen"
    platform_label: str = "qianwen"
    thinking_param_style: str = "enable_thinking"
    api_key_aliases: list[str] | None = None
    api_keys: list[str] | None = None
    api_key_pool_file: str = ""


@dataclass(frozen=True)
class PredictConfig:
    input_csv: Path
    output_dir: Path
    summary_file: str
    true_label_col: str
    true_bucket_col: str
    variants: list[InputVariant]
    prompt_template: str
    max_concurrency: int
    model_parallel_workers: int
    per_model_rpm: float
    progress_heartbeat_seconds: int
    max_rows: int | None
    model_runtime: ModelRuntime
    api_runtime: ApiRuntime
    model_overrides: dict[str, dict[str, Any]]
    resume: bool
    resume_run_id: str | None
    checkpoint_dir: Path
    manifest_file: str


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", (value or "").strip()).strip("-").lower()


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def _extract_ddc_value(raw_value: str) -> str:
    text = _clean_cell(raw_value).upper()
    if not text:
        return ""

    # Capture a typical DDC expression (integer or decimal), e.g. 305.8 / 823.912 / 641.
    match = re.search(r"\d{1,3}(?:\.\d+)?", text)
    return match.group(0) if match else ""


def _ddc_to_bucket(ddc_value: str) -> str:
    if not ddc_value:
        return ""
    m = re.search(r"\d{1,3}(?:\.\d+)?", ddc_value)
    if not m:
        return ""
    try:
        n = int(float(m.group(0)))
    except ValueError:
        return ""
    n = max(0, min(999, n))
    base = (n // 100) * 100
    return f"{base:03d}-{base + 99:03d}"


def _extract_json_payload(raw_output: str) -> dict[str, Any]:
    cleaned = _clean_cell(raw_output)
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
    except Exception:
        pass

    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        try:
            payload = json.loads(cleaned[start_idx : end_idx + 1])
            if isinstance(payload, dict):
                return payload
        except Exception:
            return {}

    return {}


def _extract_pred_ddc(raw_output: str) -> str:
    payload = _extract_json_payload(raw_output)
    for key in ["pred_ddc", "ddc", "prediction", "pred_label", "label"]:
        if key in payload:
            val = _extract_ddc_value(str(payload[key]))
            if val:
                return val

    return _extract_ddc_value(raw_output)


def _build_book_info(row: Mapping[str, Any], fields: list[str]) -> str:
    field_label_map = {
        "title": "Title",
        "abstract": "Abstract",
        "subjects_650": "Subject Headings",
        "publisher": "Publisher",
    }

    lines: list[str] = []
    for field in fields:
        value = _clean_cell(row.get(field, ""))
        if value:
            label = field_label_map.get(field, field)
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


def _variant_fields_from_code(code: str) -> list[str]:
    token_to_field = {
        "T": "title",
        "A": "abstract",
        "S": "subjects_650",
        "P": "publisher",
    }

    normalized = code.strip().upper()
    if not normalized:
        return []

    fields: list[str] = []
    for token in normalized.split("+"):
        token = token.strip()
        if not token:
            continue
        if token not in token_to_field:
            raise ValueError(f"Unsupported variant token '{token}' in code '{code}'")

        field = token_to_field[token]
        if field not in fields:
            fields.append(field)
    return fields


def _error_backoff_seconds(exc: Exception, attempt: int) -> float | None:
    """Return retry delay, or None when the error is not retryable."""
    msg = str(exc).lower()
    if any(marker in msg for marker in NON_RETRYABLE_MARKERS):
        return None
    if any(marker in msg for marker in RATE_LIMIT_MARKERS):
        return min(30.0, (2**attempt) * 2.0 + random.uniform(0.0, 1.0))
    return 1.0 + attempt + random.uniform(0.0, 0.5)


def _abort_reason(exc: Exception) -> str:
    """Return a stable reason when the error must abort the whole run."""
    msg = str(exc).lower()
    if any(marker in msg for marker in QUOTA_EXHAUSTED_MARKERS):
        return "quota_exhausted"
    # TokenHub uses 402 for both "model service not activated" and quota issues.
    # Neither can be fixed by retrying the same call, so abort the whole run.
    if "402" in msg:
        if any(word in msg for word in ("未开通", "quota", "额度", "余额", "insufficient", "balance")):
            return "quota_exhausted"
        return "model_not_activated"
    # Plain throttling is transient; keep it retryable rather than aborting.
    if any(marker in msg for marker in ("rate limit", "too many requests", "throttl")):
        return ""
    if "quota" in msg and any(word in msg for word in QUOTA_EXHAUST_CONTEXT):
        return "quota_exhausted"
    if any(marker in msg for marker in FATAL_AUTH_MARKERS):
        return "auth_error"
    return ""


def _usage_dict(response: Any) -> dict[str, int]:
    """Extract token usage without assuming a specific SDK version."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def read(name: str) -> int:
        value = getattr(usage, name, None)
        if value is None and isinstance(usage, dict):
            value = usage.get(name)
        return int(value) if isinstance(value, (int, float)) else 0

    prompt_tokens = read("prompt_tokens")
    completion_tokens = read("completion_tokens")
    total_tokens = read("total_tokens") or (prompt_tokens + completion_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _thinking_extra_body(
    enabled: bool, style: str, budget_tokens: int | None = None
) -> dict[str, Any]:
    """Encode the thinking switch according to the selected API platform."""
    if style == "none":
        return {}
    if style == "thinking_type":
        value: dict[str, Any] = {"type": "enabled" if enabled else "disabled"}
        if enabled and budget_tokens is not None:
            value["budget_tokens"] = int(budget_tokens)
        return {"thinking": value}
    return {"enable_thinking": enabled}


def _effective_runtime(base: ModelRuntime, override: Mapping[str, Any]) -> ModelRuntime:
    """Apply per-model overrides without mutating the shared runtime."""
    changes: dict[str, Any] = {}
    if "temperature" in override:
        raw_temperature = override["temperature"]
        changes["temperature"] = None if raw_temperature is None else float(raw_temperature)
    if "max_tokens" in override:
        raw = override["max_tokens"]
        changes["max_tokens"] = None if raw in (None, "", 0) else int(raw)
    if "enable_thinking" in override:
        changes["enable_thinking"] = override["enable_thinking"]
    if "retries" in override:
        changes["retries"] = int(override["retries"])
    if "thinking_budget_tokens" in override:
        raw_budget = override["thinking_budget_tokens"]
        changes["thinking_budget_tokens"] = (
            None if raw_budget in (None, "", 0) else int(raw_budget)
        )
    return replace(base, **changes) if changes else base


def _call_model_with_retry(
    client: OpenAI | "KeyPoolClient",
    model_name: str,
    prompt: str,
    runtime: ModelRuntime,
    thinking_param_style: str = "enable_thinking",
    stream: bool = False,
) -> tuple[str, dict[str, int], str]:
    last_exc: Exception | None = None
    for attempt in range(runtime.retries):
        try:
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
            }
            if runtime.temperature is not None:
                kwargs["temperature"] = runtime.temperature
            if runtime.max_tokens is not None:
                kwargs["max_tokens"] = runtime.max_tokens
            if runtime.enable_thinking is not None:
                extra_body = _thinking_extra_body(
                    runtime.enable_thinking, thinking_param_style, runtime.thinking_budget_tokens
                )
                if extra_body:
                    kwargs["extra_body"] = extra_body

            if stream:
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}
                response = client.chat.completions.create(**kwargs)
                parts: list[str] = []
                last_usage: Any = None
                for chunk in response:
                    if getattr(chunk, "usage", None) is not None:
                        last_usage = chunk.usage
                    if not getattr(chunk, "choices", None):
                        continue
                    delta = chunk.choices[0].delta
                    text = getattr(delta, "content", None)
                    if text:
                        parts.append(text)
                return (
                    _clean_cell("".join(parts)),
                    _usage_dict(SimpleNamespace(usage=last_usage)),
                    str(getattr(client, "current_alias", "")),
                )

            response = client.chat.completions.create(**kwargs)
            content = _clean_cell(response.choices[0].message.content if response.choices else "")
            return content, _usage_dict(response), str(getattr(client, "current_alias", ""))
        except Exception as exc:
            last_exc = exc
            reason = _abort_reason(exc)
            if reason:
                raise RunAbortError(f"{reason}: {exc}") from exc
            delay = _error_backoff_seconds(exc, attempt)
            if delay is None or attempt == runtime.retries - 1:
                raise
            time.sleep(delay)

    raise RuntimeError("Unexpected retry loop exit") from last_exc


class KeyPoolClient:
    """OpenAI-compatible client that rotates keys on key-level failures only."""

    def __init__(self, base_url: str, aliases: list[str], keys: list[str]) -> None:
        if len(aliases) != len(keys) or not keys:
            raise ValueError("Key pool requires matching non-empty aliases and keys")
        self._clients = [OpenAI(api_key=key, base_url=base_url) for key in keys]
        self._aliases = list(aliases)
        self._retired: set[int] = set()
        self._cursor = 0
        self._lock = Lock()
        self._local = local()
        self.chat = SimpleNamespace(completions=self)

    @property
    def current_alias(self) -> str:
        return str(getattr(self._local, "alias", ""))

    def create(self, **kwargs: Any) -> Any:
        attempted = 0
        while attempted < len(self._clients):
            with self._lock:
                available = [i for i in range(len(self._clients)) if i not in self._retired]
                if not available:
                    raise RunAbortError(
                        "quota_exhausted: all API keys in pool are unavailable"
                    )
                idx = next((i for i in available if i >= self._cursor), available[0])
                self._cursor = (idx + 1) % len(self._clients)
            attempted += 1
            alias = self._aliases[idx]
            self._local.alias = alias
            try:
                return self._clients[idx].chat.completions.create(**kwargs)
            except Exception as exc:
                reason = _abort_reason(exc)
                if reason not in {"quota_exhausted", "auth_error"}:
                    raise
                with self._lock:
                    self._retired.add(idx)
                tqdm.write(f"[KEY_POOL] retiring alias={alias} reason={reason}")
                continue
        raise RunAbortError("quota_exhausted: all API keys in pool are unavailable")


def _resolve_checkpoint_run_dir(cfg: PredictConfig, current_run_id: str) -> Path:
    """Pick the per-run checkpoint directory: current run, or an explicit/latest one on resume."""
    if cfg.resume:
        if cfg.resume_run_id:
            run_dir = cfg.checkpoint_dir / cfg.resume_run_id
            if not run_dir.is_dir():
                raise FileNotFoundError(f"resume_run_id checkpoint directory not found: {run_dir}")
            return run_dir
        existing = [
            p for p in cfg.checkpoint_dir.iterdir()
            if p.is_dir() and re.fullmatch(r"\d{8}_\d{6}", p.name)
        ] if cfg.checkpoint_dir.exists() else []
        if existing:
            return max(existing, key=lambda p: p.name)
    return cfg.checkpoint_dir / current_run_id


def _checkpoint_path(run_dir: Path, model_tag: str, variant_tag: str) -> Path:
    return run_dir / f"{model_tag}__{variant_tag}.jsonl"


def _load_checkpoint(path: Path) -> tuple[set[str], list[dict[str, Any]]]:
    """Return completed record ids and rows from a JSONL checkpoint.

    Failed rows are ignored so resume retries them; duplicate record ids keep
    only the last successful row, which fixes progress/token overcounting.
    """
    done: set[str] = set()
    rows_by_id: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done, []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A truncated final line is expected after an interrupted run.
                continue
            if not isinstance(row, dict):
                continue
            if _clean_cell(row.get("fail_type")):
                continue
            record_id = _clean_cell(row.get("record_id"))
            if not record_id:
                continue
            rows_by_id[record_id] = row
    done = set(rows_by_id)
    return done, list(rows_by_id.values())


def _append_checkpoint(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# File-level hash is kept for provenance in the manifest, but excluded from
# fingerprint comparison: toggling resume/max_concurrency does not change any
# prediction and must not raise a stale-checkpoint warning.
FINGERPRINT_IGNORED_KEYS = frozenset({"config_sha256"})


def _fingerprint_payload(cfg: PredictConfig, config_path: Path) -> dict[str, Any]:
    """Fields that determine whether old checkpoint predictions are still valid."""
    return {
        "config_sha256": _file_sha256(config_path),
        "input_csv": str(cfg.input_csv),
        "input_sha256": _file_sha256(cfg.input_csv),
        "max_rows": cfg.max_rows,
        "true_label_col": cfg.true_label_col,
        "true_bucket_col": cfg.true_bucket_col,
        "prompt_template": cfg.prompt_template,
        "models": cfg.model_runtime.models,
        "model_overrides": cfg.model_overrides,
        "variants": [{"code": v.code, "fields": v.fields} for v in cfg.variants],
        "temperature": cfg.model_runtime.temperature,
        "max_tokens": cfg.model_runtime.max_tokens,
        "enable_thinking": cfg.model_runtime.enable_thinking,
        "thinking_budget_tokens": cfg.model_runtime.thinking_budget_tokens,
        "retries": cfg.model_runtime.retries,
        "max_concurrency": cfg.max_concurrency,
        "model_parallel_workers": cfg.model_parallel_workers,
        "per_model_rpm": cfg.per_model_rpm,
        "base_url": cfg.api_runtime.base_url,
        "api_key_env": cfg.api_runtime.api_key_env,
        "platform": cfg.api_runtime.platform,
        "platform_label": cfg.api_runtime.platform_label,
        "thinking_param_style": cfg.api_runtime.thinking_param_style,
    }


def _fingerprint_signature(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fingerprint_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "config_fingerprint.json"


def _check_fingerprint(checkpoint_dir: Path, payload: Mapping[str, Any]) -> list[str]:
    """Warn (do not block) when resume would reuse predictions from another config."""
    path = _fingerprint_path(checkpoint_dir)
    if not path.exists():
        return []
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    saved_payload = saved.get("payload") if isinstance(saved, dict) else None
    if not isinstance(saved_payload, dict):
        return []
    changed = [
        key
        for key in sorted(set(saved_payload) | set(payload))
        if key not in FINGERPRINT_IGNORED_KEYS
        and saved_payload.get(key) != payload.get(key)
    ]
    if changed:
        tqdm.write(
            "[WARN][CONFIG MISMATCH] Checkpoint was written with a different configuration; "
            f"resume may reuse stale predictions. Changed fields: {', '.join(changed)}"
        )
    return changed


def _write_fingerprint(checkpoint_dir: Path, payload: Mapping[str, Any]) -> str:
    signature = _fingerprint_signature(payload)
    _fingerprint_path(checkpoint_dir).write_text(
        json.dumps(
            {"signature": signature, "payload": dict(payload)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return signature


def _load_api_platforms(path: Path) -> dict[str, dict[str, Any]]:
    """Load named API platform presets (base URL, key env, thinking parameter style)."""
    if not path.exists():
        raise FileNotFoundError(f"API platform registry not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("platforms"), dict):
        raise ValueError("API platform registry must be a mapping with a 'platforms' mapping")
    return {str(k): v for k, v in data["platforms"].items() if isinstance(v, dict)}


def _load_api_key_pool(path: Path) -> tuple[list[str], list[str], str]:
    """Load non-empty keys from a local JSON pool; key values are never logged."""
    if not path.exists():
        raise FileNotFoundError(f"API key pool file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
        raise ValueError("API key pool must be an object with a 'keys' array")

    aliases: list[str] = []
    keys: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(data["keys"], start=1):
        if not isinstance(item, dict):
            continue
        api_key = str(item.get("api_key", "")).strip()
        if not api_key:
            continue
        alias = str(item.get("alias", "")).strip() or f"key{index}"
        if alias in seen:
            raise ValueError(f"Duplicate alias in API key pool: {alias}")
        seen.add(alias)
        aliases.append(alias)
        keys.append(api_key)

    if not keys:
        raise ValueError(f"API key pool has no non-empty keys: {path}")

    default_alias = str(data.get("default", "")).strip()
    if default_alias in aliases:
        pos = aliases.index(default_alias)
        if pos:
            aliases = [aliases[pos]] + aliases[:pos] + aliases[pos + 1 :]
            keys = [keys[pos]] + keys[:pos] + keys[pos + 1 :]

    return aliases, keys, default_alias


def _load_predict_config(config_path: Path, project_root: Path) -> PredictConfig:
    if not config_path.exists():
        raise FileNotFoundError(f"Prediction config not found: {config_path}")

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Prediction config must be a mapping")

    input_cfg = data.get("input", {})
    output_cfg = data.get("output", {})
    pred_cfg = data.get("prediction", {})
    model_cfg = data.get("model", {})
    api_cfg = data.get("api", {})

    input_csv = Path(
        str(input_cfg.get("csv", "data/sample/cornell_sample_equal_ddc_1000_plus5fields.csv"))
    )
    if not input_csv.is_absolute():
        input_csv = project_root / input_csv

    output_dir = Path(str(output_cfg.get("dir", "data/aliyun_bailian_20260618")))
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    platform_name = str(api_cfg.get("platform", "qianwen")).strip() or "qianwen"
    platforms_file = Path(str(api_cfg.get("platforms_file", "configs/api_platforms.yaml")))
    if not platforms_file.is_absolute():
        platforms_file = project_root / platforms_file

    platform_profile: dict[str, Any] = {}
    if "platform" in api_cfg or platform_name != "qianwen":
        profiles = _load_api_platforms(platforms_file)
        if platform_name not in profiles:
            raise ValueError(
                f"Unknown api.platform '{platform_name}'. "
                f"Available: {', '.join(sorted(profiles))}"
            )
        platform_profile = profiles[platform_name]

    api_key_env = str(
        api_cfg.get("api_key_env", platform_profile.get("api_key_env", "DASHSCOPE_API_KEY"))
    )
    pool_file_raw = api_cfg.get(
        "api_key_pool_file", platform_profile.get("api_key_pool_file", "")
    )
    if isinstance(pool_file_raw, str) and pool_file_raw.startswith("env:"):
        pool_env_name = pool_file_raw[4:].strip()
        pool_file_raw = os.getenv(pool_env_name, "") if pool_env_name else ""
    api_key_pool_file = ""
    api_key_aliases: list[str] | None = None
    api_keys: list[str] | None = None
    if pool_file_raw:
        pool_path = Path(str(pool_file_raw))
        if not pool_path.is_absolute():
            pool_path = project_root / pool_path
        aliases, keys, _default_alias = _load_api_key_pool(pool_path)
        api_key_pool_file = str(pool_path)
        api_key_aliases = aliases
        api_keys = keys
        api_key = keys[0]
        api_key_env = ""
    else:
        api_key = os.getenv(api_key_env, "")
        if not api_key:
            raise EnvironmentError(f"Missing API key in environment variable: {api_key_env}")

    base_url = str(
        api_cfg.get(
            "base_url",
            platform_profile.get(
                "base_url", "https://maas.qianwenaiapi.com/compatible-mode/v1"
            ),
        )
    )
    platform_label = str(
        api_cfg.get("platform_label", platform_profile.get("label", platform_name))
    )
    thinking_param_style = str(
        api_cfg.get(
            "thinking_param_style",
            platform_profile.get("thinking_param_style", "enable_thinking"),
        )
    )
    if thinking_param_style not in {"enable_thinking", "thinking_type", "none"}:
        raise ValueError(
            "api.thinking_param_style must be one of: enable_thinking, thinking_type, none"
        )

    max_tokens_raw = model_cfg.get("max_tokens")
    max_tokens = None if max_tokens_raw in (None, "", 0) else int(max_tokens_raw)

    runtime = ModelRuntime(
        models=[str(m).strip() for m in model_cfg.get("models", []) if str(m).strip()],
        temperature=(
            None
            if model_cfg.get("temperature") is None
            else float(model_cfg.get("temperature", 0.0))
        ),
        max_tokens=max_tokens,
        enable_thinking=model_cfg.get("enable_thinking"),
        retries=int(model_cfg.get("retries", 3)),
    )
    if not runtime.models:
        raise ValueError("model.models cannot be empty")

    overrides_raw = model_cfg.get("overrides", {}) or {}
    if not isinstance(overrides_raw, dict):
        raise ValueError("model.overrides must be a mapping")
    model_overrides: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in overrides_raw.items() if isinstance(v, dict)
    }

    api_runtime = ApiRuntime(
        api_key_env=api_key_env,
        api_key=api_key,
        base_url=base_url,
        platform=platform_name,
        platform_label=platform_label,
        thinking_param_style=thinking_param_style,
        api_key_aliases=api_key_aliases,
        api_keys=api_keys,
        api_key_pool_file=api_key_pool_file,
    )

    variants: list[InputVariant] = []
    variant_codes_raw = pred_cfg.get("variant_codes", [])
    for item in variant_codes_raw:
        code = str(item).strip()
        if not code:
            continue
        fields = _variant_fields_from_code(code)
        if fields:
            variants.append(InputVariant(code=code, fields=fields))

    # Backward compatibility for old config style.
    if not variants:
        variants_raw = pred_cfg.get("variant_cases", [])
        for item in variants_raw:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code", "")).strip()
            fields = [str(x).strip() for x in item.get("fields", []) if str(x).strip()]
            if code and fields:
                variants.append(InputVariant(code=code, fields=fields))

    if not variants:
        variants = [
            InputVariant(code="T", fields=["title"]),
            InputVariant(code="T+A", fields=["title", "abstract"]),
        ]

    checkpoint_dir = Path(
        str(pred_cfg.get("checkpoint_dir", output_dir / "checkpoints"))
    )
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = project_root / checkpoint_dir

    return PredictConfig(
        input_csv=input_csv,
        output_dir=output_dir,
        summary_file=str(output_cfg.get("summary_file", "ddc_prediction_summary.md")),
        true_label_col=str(pred_cfg.get("true_label_col", "ddc_raw")),
        true_bucket_col=str(pred_cfg.get("true_bucket_col", "ddc_bucket")),
        variants=variants,
        prompt_template=str(pred_cfg.get("prompt_template", DEFAULT_PROMPT)),
        max_concurrency=max(1, int(pred_cfg.get("max_concurrency", 8))),
        model_parallel_workers=max(1, int(pred_cfg.get("model_parallel_workers", 1))),
        per_model_rpm=max(0.0, float(pred_cfg.get("per_model_rpm", 0))),
        progress_heartbeat_seconds=max(5, int(pred_cfg.get("progress_heartbeat_seconds", 30))),
        max_rows=(
            int(input_cfg["max_rows"])
            if "max_rows" in input_cfg and input_cfg["max_rows"] is not None
            else None
        ),
        model_runtime=runtime,
        api_runtime=api_runtime,
        model_overrides=model_overrides,
        resume=bool(pred_cfg.get("resume", False)),
        resume_run_id=str(pred_cfg.get("resume_run_id", "") or "").strip() or None,
        checkpoint_dir=checkpoint_dir,
        manifest_file=str(pred_cfg.get("manifest_file", "run_manifest.json")),
    )


_RUN_LOCK_HANDLE: Any = None


def _acquire_single_instance_lock(project_root: Path) -> bool:
    """Prevent two processes from writing the same prediction output tree."""
    global _RUN_LOCK_HANDLE
    lock_path = project_root / ".workbuddy" / "run_predict_ddc.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write("0")
        handle.flush()
    handle.seek(0)
    try:
        if msvcrt is not None:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:  # pragma: no cover - non-Windows fallback
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return False
    _RUN_LOCK_HANDLE = handle
    return True


def run_ddc_prediction(config_path: Path, project_root: Path) -> dict[str, Any]:
    if not _acquire_single_instance_lock(project_root):
        raise RuntimeError(
            "Another DDC prediction run is already active. "
            "Stop it before starting a new one."
        )
    cfg = _load_predict_config(config_path=config_path, project_root=project_root)

    if not cfg.input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {cfg.input_csv}")

    df = pd.read_csv(cfg.input_csv, encoding="utf-8-sig")
    if cfg.max_rows is not None:
        df = df.head(cfg.max_rows).copy()

    if cfg.true_label_col not in df.columns:
        raise ValueError(f"true label column not found: {cfg.true_label_col}")

    if cfg.true_bucket_col not in df.columns:
        df[cfg.true_bucket_col] = df[cfg.true_label_col].astype(str).map(_ddc_to_bucket)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_run_dir = _resolve_checkpoint_run_dir(cfg, timestamp)
    checkpoint_run_dir.mkdir(parents=True, exist_ok=True)

    if cfg.api_runtime.api_keys and cfg.api_runtime.api_key_aliases:
        client: OpenAI | KeyPoolClient = KeyPoolClient(
            base_url=cfg.api_runtime.base_url,
            aliases=cfg.api_runtime.api_key_aliases,
            keys=cfg.api_runtime.api_keys,
        )
    else:
        client = OpenAI(api_key=cfg.api_runtime.api_key, base_url=cfg.api_runtime.base_url)
    combos = [
        (model_name, variant) for model_name in cfg.model_runtime.models for variant in cfg.variants
    ]
    total_calls = len(df) * len(combos)

    success_calls = 0
    failed_calls = 0
    parse_failed_calls = 0
    api_failed_calls = 0
    resumed_calls = 0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    total_tokens_total = 0
    key_usage: dict[str, dict[str, int]] = {}

    output_files: list[Path] = []
    checkpoint_files: list[Path] = []
    stage_timing: dict[str, float] = {}
    abort_reasons: list[str] = []
    stats_lock = Lock()

    fingerprint_payload = _fingerprint_payload(cfg, config_path)
    fingerprint_changed = (
        _check_fingerprint(checkpoint_run_dir, fingerprint_payload) if cfg.resume else []
    )
    fingerprint_signature = _write_fingerprint(checkpoint_run_dir, fingerprint_payload)

    t_start = time.perf_counter()
    progress = tqdm(total=total_calls, desc="DDC prediction calls", mininterval=1.0)
    last_heartbeat_ts = time.time()
    run_start_ts = time.time()

    def emit_heartbeat(force: bool = False) -> None:
        nonlocal last_heartbeat_ts
        now = time.time()
        if not force and (now - last_heartbeat_ts) < cfg.progress_heartbeat_seconds:
            return

        done = progress.n
        elapsed = max(1e-9, now - run_start_ts)
        rate = float(progress.format_dict.get("rate") or (done / elapsed))
        remaining = max(0, total_calls - done)
        eta_sec = int(remaining / rate) if rate > 0 else -1
        tqdm.write(
            f"[heartbeat] progress={done}/{total_calls}, success={success_calls}, "
            f"failed={failed_calls} (parse={parse_failed_calls}, api={api_failed_calls}), "
            f"resumed={resumed_calls}, tokens={total_tokens_total}, "
            f"rate={rate:.2f}/s, eta~{eta_sec}s"
        )
        last_heartbeat_ts = now

    row_payloads = list(df.to_dict(orient="records"))
    row_ids = [_clean_cell(row.get("record_id")) for row in row_payloads]

    def process_single_call(
        row_data: dict[str, Any],
        model_name: str,
        variant: InputVariant,
        limiter: MinIntervalLimiter | None = None,
        runtime: ModelRuntime | None = None,
        thinking_style: str | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        book_info = _build_book_info(row_data, variant.fields)
        prompt = cfg.prompt_template.replace("{instruction}", "").format(book_info=book_info)

        raw_output = ""
        pred_ddc = ""
        error_text = ""
        key_alias = ""
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        try:
            if limiter is not None:
                limiter.wait()
            raw_output, usage, key_alias = _call_model_with_retry(
                client=client,
                model_name=model_name,
                prompt=prompt,
                runtime=runtime or cfg.model_runtime,
                thinking_param_style=thinking_style or cfg.api_runtime.thinking_param_style,
                stream=stream,
            )
            pred_ddc = _extract_pred_ddc(raw_output)
        except RunAbortError:
            raise
        except Exception as exc:
            error_text = f"ERROR: {exc}"
            raw_output = error_text

        out = dict(row_data)
        out["true_label"] = _clean_cell(row_data.get(cfg.true_label_col, ""))
        out["true_bucket"] = _clean_cell(row_data.get(cfg.true_bucket_col, ""))
        out["pred_label"] = pred_ddc
        out["pred_bucket"] = _ddc_to_bucket(pred_ddc)
        out["raw_model_output"] = raw_output
        out["model"] = model_name
        out["platform"] = cfg.api_runtime.platform_label
        out["api_key_alias"] = key_alias
        out["variant_code"] = variant.code
        out["variant_fields"] = "|".join(variant.fields)
        out["parse_ok"] = bool(pred_ddc)
        out["error"] = error_text
        out["prompt_tokens"] = usage["prompt_tokens"]
        out["completion_tokens"] = usage["completion_tokens"]
        out["total_tokens"] = usage["total_tokens"]

        if error_text:
            out["fail_type"] = "api_error"
        elif pred_ddc:
            out["fail_type"] = ""
        else:
            out["fail_type"] = "parse_fail"
        return out

    def record_result(out: dict[str, Any]) -> None:
        nonlocal success_calls, failed_calls, parse_failed_calls, api_failed_calls
        nonlocal prompt_tokens_total, completion_tokens_total, total_tokens_total
        with stats_lock:
            fail_type = _clean_cell(out.get("fail_type"))
            if not fail_type:
                success_calls += 1
            else:
                failed_calls += 1
                if fail_type == "api_error":
                    api_failed_calls += 1
                else:
                    parse_failed_calls += 1
            for key, target in (
                ("prompt_tokens", "p"),
                ("completion_tokens", "c"),
                ("total_tokens", "t"),
            ):
                value = out.get(key, 0)
                if not isinstance(value, (int, float)):
                    continue
                if target == "p":
                    prompt_tokens_total += int(value)
                elif target == "c":
                    completion_tokens_total += int(value)
                else:
                    total_tokens_total += int(value)
            alias = _clean_cell(out.get("api_key_alias")) or "unknown"
            bucket = key_usage.setdefault(
                alias,
                {"calls": 0, "success": 0, "failed": 0, "total_tokens": 0},
            )
            bucket["calls"] += 1
            if fail_type:
                bucket["failed"] += 1
            else:
                bucket["success"] += 1
            token_value = out.get("total_tokens", 0)
            if isinstance(token_value, (int, float)):
                bucket["total_tokens"] += int(token_value)
            progress.update(1)
            emit_heartbeat()

    def failed_row(row_ref: dict[str, Any], model_name: str, variant: InputVariant, exc: Exception) -> dict[str, Any]:
        out = dict(row_ref)
        out["true_label"] = _clean_cell(row_ref.get(cfg.true_label_col, ""))
        out["true_bucket"] = _clean_cell(row_ref.get(cfg.true_bucket_col, ""))
        out["pred_label"] = ""
        out["pred_bucket"] = ""
        out["raw_model_output"] = f"ERROR: {exc}"
        out["model"] = model_name
        out["platform"] = cfg.api_runtime.platform_label
        out["api_key_alias"] = ""
        out["variant_code"] = variant.code
        out["variant_fields"] = "|".join(variant.fields)
        out["parse_ok"] = False
        out["error"] = f"ERROR: {exc}"
        out["fail_type"] = "api_error"
        out["prompt_tokens"] = 0
        out["completion_tokens"] = 0
        out["total_tokens"] = 0
        return out

    def process_model(model_name: str) -> str:
        """Run all variants for one model; a quota/auth abort stops only this model."""
        nonlocal resumed_calls
        model_abort = ""
        limiter = MinIntervalLimiter(cfg.per_model_rpm) if cfg.per_model_rpm > 0 else None
        model_override = cfg.model_overrides.get(model_name, {})
        runtime = _effective_runtime(cfg.model_runtime, model_override)
        thinking_style = str(
            model_override.get("thinking_param_style", cfg.api_runtime.thinking_param_style)
        )
        stream = bool(model_override.get("stream", False))
        for variant in cfg.variants:
            combo_t0 = time.perf_counter()
            model_tag = _safe_name(model_name)
            variant_tag = _safe_name(variant.code)
            ckpt_path = _checkpoint_path(checkpoint_run_dir, model_tag, variant_tag)

            done_ids: set[str] = set()
            rows_out: list[dict[str, Any]] = []
            if cfg.resume:
                done_ids, rows_out = _load_checkpoint(ckpt_path)
                for row in rows_out:
                    record_result(row)
                with stats_lock:
                    resumed_calls += len(rows_out)

            pending = [
                row_data
                for row_data, rid in zip(row_payloads, row_ids)
                if rid not in done_ids
            ]

            if cfg.max_concurrency == 1:
                for row_data in pending:
                    try:
                        out = process_single_call(
                            row_data, model_name, variant, limiter, runtime, thinking_style, stream
                        )
                    except RunAbortError as exc:
                        model_abort = str(exc)
                        break
                    rows_out.append(out)
                    if not _clean_cell(out.get("fail_type")):
                        _append_checkpoint(ckpt_path, out)
                    record_result(out)
            else:
                with ThreadPoolExecutor(max_workers=cfg.max_concurrency) as executor:
                    future_to_row = {
                        executor.submit(
                            process_single_call,
                            row_data,
                            model_name,
                            variant,
                            limiter,
                            runtime,
                            thinking_style,
                            stream,
                        ): row_data
                        for row_data in pending
                    }
                    for future in as_completed(future_to_row):
                        row_ref = future_to_row[future]
                        try:
                            out = future.result()
                        except RunAbortError as exc:
                            model_abort = str(exc)
                            for pending_future in future_to_row:
                                pending_future.cancel()
                            break
                        except Exception as exc:
                            out = failed_row(row_ref, model_name, variant, exc)
                        rows_out.append(out)
                        if not _clean_cell(out.get("fail_type")):
                            _append_checkpoint(ckpt_path, out)
                        record_result(out)

            rows_out.sort(key=lambda row: _clean_cell(row.get("record_id")))
            output_path = (
                cfg.output_dir
                / f"ddc_predictions_model-{model_tag}_variant-{variant_tag}_{timestamp}.csv"
            )
            pd.DataFrame(rows_out).to_csv(output_path, index=False, encoding="utf-8-sig")
            with stats_lock:
                output_files.append(output_path)
                checkpoint_files.append(ckpt_path)
                stage_timing[f"{model_tag}__{variant_tag}"] = round(
                    time.perf_counter() - combo_t0, 3
                )
            emit_heartbeat(force=True)
            if model_abort:
                tqdm.write(
                    f"[ABORT][{model_name}] {model_abort}; stopping this model's remaining calls."
                )
                break
        return model_abort

    if cfg.model_parallel_workers == 1:
        for model_name in cfg.model_runtime.models:
            reason = process_model(model_name)
            if reason:
                abort_reasons.append(f"{model_name}: {reason}")
    else:
        with ThreadPoolExecutor(max_workers=cfg.model_parallel_workers) as model_executor:
            model_futures = {
                model_executor.submit(process_model, model_name): model_name
                for model_name in cfg.model_runtime.models
            }
            for future in as_completed(model_futures):
                model_name = model_futures[future]
                try:
                    reason = future.result()
                except Exception as exc:
                    reason = f"unexpected_error: {exc}"
                if reason:
                    abort_reasons.append(f"{model_name}: {reason}")

    abort_reason = "; ".join(abort_reasons)

    progress.close()
    stage_timing["total_seconds"] = round(time.perf_counter() - t_start, 3)

    summary_path = cfg.output_dir / cfg.summary_file
    summary_lines = [
        "# DDC Prediction Summary",
        "",
        f"- timestamp: {timestamp}",
        f"- input_csv: {cfg.input_csv}",
        f"- rows: {len(df)}",
        f"- true_label_col: {cfg.true_label_col}",
        f"- true_bucket_col: {cfg.true_bucket_col}",
        f"- platform: {cfg.api_runtime.platform}",
        f"- platform_label: {cfg.api_runtime.platform_label}",
        f"- base_url: {cfg.api_runtime.base_url}",
        f"- api_key_env: {cfg.api_runtime.api_key_env or 'none'}",
        f"- api_key_pool_file: {cfg.api_runtime.api_key_pool_file or 'none'}",
        f"- api_key_aliases: {', '.join(cfg.api_runtime.api_key_aliases or []) or 'none'}",
        f"- thinking_param_style: {cfg.api_runtime.thinking_param_style}",
        f"- models: {', '.join(cfg.model_runtime.models)}",
        f"- model_overrides: {cfg.model_overrides}",
        f"- variants: {', '.join([v.code for v in cfg.variants])}",
        f"- max_concurrency: {cfg.max_concurrency}",
        f"- model_parallel_workers: {cfg.model_parallel_workers}",
        f"- per_model_rpm: {cfg.per_model_rpm}",
        f"- progress_heartbeat_seconds: {cfg.progress_heartbeat_seconds}",
        f"- resume: {cfg.resume}",
        f"- resume_run_id: {cfg.resume_run_id or 'none'}",
        f"- checkpoint_dir: {cfg.checkpoint_dir}",
        f"- checkpoint_run_id: {checkpoint_run_dir.name}",
        f"- config_fingerprint: {fingerprint_signature}",
        f"- config_fingerprint_mismatch: {', '.join(fingerprint_changed) or 'none'}",
        f"- abort_reason: {abort_reason or 'none'}",
        f"- total_calls: {total_calls}",
        f"- success_calls(parse_ok): {success_calls}",
        f"- failed_calls: {failed_calls}",
        f"- failed_parse_calls: {parse_failed_calls}",
        f"- failed_api_calls: {api_failed_calls}",
        f"- resumed_calls: {resumed_calls}",
        f"- prompt_tokens: {prompt_tokens_total}",
        f"- completion_tokens: {completion_tokens_total}",
        f"- total_tokens: {total_tokens_total}",
        "",
        "## api_key_usage",
    ]
    for alias, stats in sorted(key_usage.items()):
        summary_lines.append(
            f"- {alias}: calls={stats['calls']}, success={stats['success']}, "
            f"failed={stats['failed']}, total_tokens={stats['total_tokens']}"
        )
    summary_lines.extend(["", "## output_files"])
    summary_lines.extend([f"- {p.name}" for p in output_files])
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    manifest_path = cfg.output_dir / cfg.manifest_file
    manifest: dict[str, Any] = {
        "run_id": timestamp,
        "status": (
            "aborted"
            if abort_reason
            else ("completed" if failed_calls == 0 else "completed_with_failures")
        ),
        "abort_reason": abort_reason,
        "config_fingerprint": fingerprint_signature,
        "config_fingerprint_mismatch": fingerprint_changed,
        "checkpoint_run_id": checkpoint_run_dir.name,
        "resume_run_id": cfg.resume_run_id,
        "input_csv": str(cfg.input_csv),
        "input_sha256": _file_sha256(cfg.input_csv),
        "config_sha256": _file_sha256(config_path),
        "source_sha256": _file_sha256(Path(__file__)),
        "settings": {
            "n_books": int(len(df)),
            "platform": cfg.api_runtime.platform,
            "platform_label": cfg.api_runtime.platform_label,
            "base_url": cfg.api_runtime.base_url,
            "api_key_env": cfg.api_runtime.api_key_env,
            "api_key_pool_file": cfg.api_runtime.api_key_pool_file,
            "api_key_aliases": cfg.api_runtime.api_key_aliases or [],
            "thinking_param_style": cfg.api_runtime.thinking_param_style,
            "models": cfg.model_runtime.models,
            "model_overrides": cfg.model_overrides,
            "variants": [v.code for v in cfg.variants],
            "temperature": cfg.model_runtime.temperature,
            "max_concurrency": cfg.max_concurrency,
            "model_parallel_workers": cfg.model_parallel_workers,
            "per_model_rpm": cfg.per_model_rpm,
            "resume": cfg.resume,
            "resume_run_id": cfg.resume_run_id,
        },
        "usage": {
            "prompt_tokens": prompt_tokens_total,
            "completion_tokens": completion_tokens_total,
            "total_tokens": total_tokens_total,
        },
        "api_key_usage": key_usage,
        "stage_timing_seconds": stage_timing,
        "output_files": [p.name for p in output_files],
        "checkpoint_files": [p.name for p in checkpoint_files],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )

    return {
        "timestamp": timestamp,
        "input_csv": str(cfg.input_csv),
        "rows": int(len(df)),
        "models": cfg.model_runtime.models,
        "variants": [v.code for v in cfg.variants],
        "total_calls": int(total_calls),
        "success_calls": int(success_calls),
        "failed_calls": int(failed_calls),
        "failed_parse_calls": int(parse_failed_calls),
        "failed_api_calls": int(api_failed_calls),
        "resumed_calls": int(resumed_calls),
        "abort_reason": abort_reason,
        "config_fingerprint": fingerprint_signature,
        "config_fingerprint_mismatch": fingerprint_changed,
        "checkpoint_run_id": checkpoint_run_dir.name,
        "resume_run_id": cfg.resume_run_id,
        "prompt_tokens": int(prompt_tokens_total),
        "completion_tokens": int(completion_tokens_total),
        "total_tokens": int(total_tokens_total),
        "api_key_usage": key_usage,
        "summary": str(summary_path),
        "manifest": str(manifest_path),
        "output_files": [str(p) for p in output_files],
    }


def main() -> None:
    project_root = Path.cwd()
    config_path = project_root / "configs" / "predict_ddc.yaml"
    result = run_ddc_prediction(config_path=config_path, project_root=project_root)

    print("DDC prediction completed.")
    print(f"Summary: {result['summary']}")
    print(f"Manifest: {result['manifest']}")
    print(f"Tokens: {result['total_tokens']}")
    print("Output files:")
    for path in result["output_files"]:
        print(f"- {path}")
