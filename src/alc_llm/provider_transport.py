from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable
import urllib.error
import urllib.request


ENDPOINT = "https://api.deepseek.com/chat/completions"
MAX_RESPONSE_BYTES = 2_000_000


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):

        raise urllib.error.HTTPError(req.full_url, code, "RedirectDenied", None, None)


def _transport(request, timeout):
    return urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout)


def _invalid_constant(value):
    raise ValueError("NonfiniteJSON")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("NonfiniteJSON")
    return parsed


def _strict_loads(value):
    return json.loads(value, parse_constant=_invalid_constant, parse_float=_finite_float)


def _usage_only(value):
    if not isinstance(value, dict):
        return {}
    result = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens",
                "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
                "prompt_tokens_details", "completion_tokens_details",
                "cached_tokens", "reasoning_tokens"):
        number = value.get(key)
        if isinstance(number, dict):
            result[key] = _usage_only(number)
        elif isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result[key] = number
    return result


class RuntimeClient:

    def __init__(self, api_key: str, model: str = "deepseek-flash",
                 max_calls: int = 220, timeout: float = 45, log_path=None,
                 *, transport: Callable | None = None, thinking=True, max_tokens=32768, reasoning_effort="high"):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("A nonempty API key is required")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A nonempty model name is required")
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 0:
            raise ValueError("max_calls must be a nonnegative integer")
        if not isinstance(timeout, (float, int)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self._api_key = api_key.strip()
        self.model = model
        self.thinking = thinking
        if reasoning_effort not in {"low", "high", "max"}:
            raise ValueError("Unsupported reasoning effort")
        self.reasoning_effort = reasoning_effort if thinking else 'low'
        self.max_tokens = max_tokens
        self.max_calls = max_calls
        self.timeout = timeout
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._transport = transport or _transport
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(3)
        self._attempts = 0
        self._api_calls = 0
        self._halt_status = None
        self._records = []
        self._cache = {}
        self._inflight = {}
        self._load_history()

    def _load_history(self):
        if not self.log_path or not self.log_path.exists():
            return
        final_by_call = {}
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = _strict_loads(line)
                    meta = record["metadata"]
                    if not isinstance(meta, dict) or not isinstance(record, dict):
                        raise ValueError("InvalidAuditRecord")
                except (ValueError, KeyError, TypeError):
                    raise ValueError("Invalid existing audit log; preserve it and use a new log_path") from None
                self._records.append(record)
                self._attempts = max(self._attempts, int(meta.get("attempt_index") or 0))
                self._api_calls = max(self._api_calls, int(meta.get("call_index") or 0))
                if meta.get("status") in {"http_401", "http_402"}:
                    self._halt_status = meta["status"]
                if record.get("cache_key") and meta.get("call_index") is not None:
                    if meta.get("status") != "budget_exhausted" and not meta.get("replayed"):
                        final_by_call[meta["call_index"]] = record

        for record in final_by_call.values():
            if record["metadata"]["status"] == "dispatched_pending":
                record = copy.deepcopy(record)
                record["metadata"].update(
                    status="interrupted_unknown", error_type="ProcessInterrupted",
                    recovered_at_utc=datetime.now(timezone.utc).isoformat())
                if self._append_record_locked(record):
                    raise ValueError("Cannot persist recovered audit record; no requests dispatched")
            self._cache[record["cache_key"]] = copy.deepcopy({
                key: record[key] for key in ("payload", "raw_content", "metadata")})

    @property
    def attempts(self):
        with self._lock:
            return self._attempts

    @property
    def api_calls(self):
        with self._lock:
            return self._api_calls

    @property
    def calls(self):
        return self.api_calls

    @property
    def records(self):
        with self._lock:
            return copy.deepcopy(sorted(self._records,
                                        key=lambda x: x["metadata"]["attempt_index"]))

    def _safe(self, value):
        if isinstance(value, str):
            return value.replace(self._api_key, "[REDACTED]")
        if isinstance(value, dict):
            return {self._safe(str(k)): ("[REDACTED]" if str(k).lower() in {
                "api_key", "apikey", "authorization", "headers", "password", "secret"
            } else self._safe(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [self._safe(v) for v in value]
        return value

    def _append_record_locked(self, record):
        error_type = None
        if self.log_path:
            try:
                line = json.dumps(record, ensure_ascii=False, allow_nan=False)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception as exc:

                error_type = type(exc).__name__
                record["metadata"]["log_error_type"] = error_type
        self._records.append(copy.deepcopy(record))
        return error_type

    def _write_pending(self, result, system, context, cache_key):
        record = self._safe({"system": system, "context": context,
                             "cache_key": cache_key, **copy.deepcopy(result)})
        record["metadata"]["status"] = "dispatched_pending"
        with self._lock:
            return self._append_record_locked(record)

    def _finish(self, result, system, context, cache_key=None):
        result = self._safe(result)
        record = {"system": self._safe(system), "context": self._safe(context),
                  "cache_key": cache_key, **result}
        with self._lock:
            self._append_record_locked(record)
            if cache_key:
                meta = result["metadata"]
                if meta["call_index"] is not None and not meta.get("replayed"):
                    self._cache[cache_key] = copy.deepcopy(result)
                event = self._inflight.pop(cache_key, None)
                if event:
                    event.set()
        return result

    def call(self, system: str, context) -> dict:
        with self._lock:
            self._attempts += 1
            attempt_index = self._attempts
        metadata = {"status": "pending", "model_requested": self.model,
                    "thinking_enabled": self.thinking, "reasoning_effort": self.reasoning_effort,
                    "model_returned": None, "usage": {}, "latency_seconds": 0.0,
                    "request_id": None, "call_index": None,
                    "attempt_index": attempt_index,
                    "replayed": False,
                    "started_at_utc": datetime.now(timezone.utc).isoformat()}
        result = {"payload": None, "raw_content": None, "metadata": metadata}

        try:
            if not isinstance(system, str):
                raise TypeError("SystemMustBeString")
            context_json = json.dumps(context, ensure_ascii=False, allow_nan=False)
            context = _strict_loads(context_json)
            cache_key = hashlib.sha256(json.dumps(
                {"system": system, "context": context, "model": self.model,"thinking":self.thinking,"reasoning_effort":self.reasoning_effort,"max_tokens":self.max_tokens},
                ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode("utf-8")).hexdigest()
            body = json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system +
                     (Path(__file__).resolve().parents[2] / "prompts/system_suffix.txt").read_text(encoding="utf-8")},
                    {"role": "user", "content": context_json}],
                "response_format": {"type": "json_object"},
                "thinking": {"type": "enabled" if self.thinking else "disabled"},
                "reasoning_effort": self.reasoning_effort,
                **({} if self.thinking else {"temperature": 0}),
                "max_tokens": self.max_tokens, "stream": False,
            }, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except Exception as exc:
            metadata.update(status="invalid_input", error_type=type(exc).__name__)
            return self._finish(result, system if isinstance(system, str) else None, None)


        while True:
            with self._lock:
                cached = copy.deepcopy(self._cache.get(cache_key))
                event = self._inflight.get(cache_key)
                if cached is None and event is None:
                    self._inflight[cache_key] = threading.Event()
                    break
            if cached is not None:
                cached["metadata"].update(
                    attempt_index=attempt_index, replayed=True,
                    replayed_at_utc=metadata["started_at_utc"],
                    original_latency_seconds=cached["metadata"]["latency_seconds"],
                    latency_seconds=0.0)
                return self._finish(cached, system, context, cache_key)
            event.wait()

        with self._slots:
            with self._lock:
                if self._halt_status:
                    metadata["status"] = "halted_" + self._halt_status
                elif self._api_calls >= self.max_calls:
                    metadata["status"] = "budget_exhausted"
                else:
                    self._api_calls += 1
                    metadata["call_index"] = self._api_calls
            if metadata["status"] != "pending":
                return self._finish(result, system, context, cache_key)


            log_error = self._write_pending(result, system, context, cache_key)
            if log_error:
                metadata.update(status="audit_log_error", error_type=log_error)
                return self._finish(result, system, context, cache_key)
            start = time.monotonic()
            try:
                request = urllib.request.Request(
                    ENDPOINT, data=body, method="POST", headers={
                        "Authorization": "Bearer " + self._api_key,
                        "Content-Type": "application/json"})
                with self._transport(request, self.timeout) as response:
                    raw = response.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    metadata["status"] = "response_too_large"
                else:
                    self._parse_response(raw, result)
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                metadata.update(status=f"http_{code}", error_type="HTTPError")
                if code in (401, 402):
                    with self._lock:
                        self._halt_status = f"http_{code}"

                exc.close()
            except Exception as exc:
                metadata.update(status="transport_error", error_type=type(exc).__name__)
            finally:
                metadata["latency_seconds"] = round(time.monotonic() - start, 6)
        return self._finish(result, system, context, cache_key)

    def _parse_response(self, raw, result):
        metadata = result["metadata"]
        try:
            response = _strict_loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError, AttributeError) as exc:
            metadata.update(status="invalid_response_json", error_type=type(exc).__name__)
            return
        if not isinstance(response, dict):
            metadata["status"] = "invalid_response_shape"
            return
        metadata["model_returned"] = response.get("model") if isinstance(response.get("model"), str) else None
        metadata["request_id"] = response.get("id") if isinstance(response.get("id"), str) else None
        metadata["usage"] = _usage_only(response.get("usage"))
        try:
            choice = response["choices"][0]
            message = choice["message"]
            if message.get("role") != "assistant" or not isinstance(message.get("content"), str):
                raise ValueError("MissingAssistantContent")
            result["raw_content"] = message["content"]
            metadata["finish_reason"] = choice.get("finish_reason") if isinstance(choice.get("finish_reason"), str) else None
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            metadata["status"] = "invalid_response_shape"
            return
        if metadata["finish_reason"] == "length":
            metadata["status"] = "truncated_output"
            return
        try:
            payload = _strict_loads(result["raw_content"])
        except ValueError as exc:
            metadata.update(status="invalid_payload_json", error_type=type(exc).__name__)
            return
        if not isinstance(payload, dict):
            metadata["status"] = "invalid_payload_shape"
            return
        result["payload"] = payload
        metadata["status"] = "ok"
