from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import httpx


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MODEL_ID = "claude-haiku-4-5-20251001"
INPUT_PRICE_PER_MILLION = 1.0
OUTPUT_PRICE_PER_MILLION = 5.0
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


@dataclass(frozen=True)
class ClaudeRequest:
    custom_id: str
    system: str
    prompt: str
    max_tokens: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_api_key() -> str:
    value = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not value:
        configured = os.environ.get("ANTHROPIC_API_KEY_FILE", "").strip()
        paths = [Path(configured)] if configured else []
        paths.extend((REPO_ROOT / ".claude", HERE / ".claude"))
        for path in paths:
            if path.is_file():
                value = path.read_text(encoding="utf-8").strip()
                break
    if "=" in value:
        name, candidate = value.split("=", 1)
        if name.strip() == "ANTHROPIC_API_KEY":
            value = candidate.strip().strip("'\"")
    if not value.startswith("sk-ant-"):
        raise ValueError("No valid Anthropic key found in ANTHROPIC_API_KEY or repository .claude")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest_rows(rows: Iterable[Iterable[object]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        for value in row:
            digest.update(str(value).encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()


def read_progress(path: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return results
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                results[str(item["custom_id"])] = item
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid progress record at {path}:{line_number}") from exc
    return results


def append_progress(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def conservative_cost(requests: Iterable[ClaudeRequest]) -> float:
    items = list(requests)
    input_ceiling = sum(len(item.system.encode()) + len(item.prompt.encode()) + 64 for item in items)
    output_ceiling = sum(item.max_tokens for item in items)
    return input_ceiling * INPUT_PRICE_PER_MILLION / 1_000_000 + output_ceiling * OUTPUT_PRICE_PER_MILLION / 1_000_000


def usage_summary(results: dict[str, dict[str, Any]], request_ids: Iterable[str]) -> dict[str, Any]:
    usage = {"input_tokens": 0, "output_tokens": 0}
    failed = 0
    for custom_id in request_ids:
        item = results.get(custom_id, {})
        failed += bool(item.get("error"))
        item_usage = item.get("usage", {})
        for key in usage:
            usage[key] += int(item_usage.get(key, 0) or 0)
    usage["estimated_cost_usd"] = round(
        usage["input_tokens"] * INPUT_PRICE_PER_MILLION / 1_000_000
        + usage["output_tokens"] * OUTPUT_PRICE_PER_MILLION / 1_000_000,
        6,
    )
    usage["failed_requests"] = failed
    return usage


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        raw = response.headers.get("retry-after", "").strip()
        try:
            if raw:
                return min(60.0, max(0.25, float(raw)))
        except ValueError:
            pass
    return min(60.0, 2.0**attempt) + random.random()


async def _call_one(
    client: httpx.AsyncClient,
    request: ClaudeRequest,
    retries: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    last_error = ""
    for attempt in range(retries + 1):
        response: httpx.Response | None = None
        try:
            response = await client.post(
                API_URL,
                json={
                    "model": MODEL_ID,
                    "max_tokens": request.max_tokens,
                    "system": request.system,
                    "messages": [{"role": "user", "content": request.prompt}],
                },
            )
            if response.status_code in TRANSIENT_STATUS and attempt < retries:
                await asyncio.sleep(_retry_delay(response, attempt))
                continue
            response.raise_for_status()
            payload = response.json()
            text = "".join(
                str(block.get("text", ""))
                for block in payload.get("content", [])
                if block.get("type") == "text"
            ).strip()
            usage = payload.get("usage", {})
            return {
                "custom_id": request.custom_id,
                "response": text,
                "error": "",
                "seconds": round(time.perf_counter() - started, 6),
                "usage": {
                    "input_tokens": int(usage.get("input_tokens", 0) or 0),
                    "output_tokens": int(usage.get("output_tokens", 0) or 0),
                },
                "message_id": str(payload.get("id", "")),
                "model": str(payload.get("model", MODEL_ID)),
                "stop_reason": str(payload.get("stop_reason", "")),
            }
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                try:
                    api_error = exc.response.json().get("error", {})
                    last_error = f"HTTP {exc.response.status_code} {api_error.get('type', '')}: {api_error.get('message', '')}".strip()
                except (ValueError, AttributeError):
                    last_error = f"HTTP {exc.response.status_code}"
                transient = exc.response.status_code in TRANSIENT_STATUS
            else:
                last_error = f"{type(exc).__name__}: {exc}"
                transient = True
            if transient and attempt < retries:
                await asyncio.sleep(_retry_delay(response, attempt))
                continue
            break
    return {
        "custom_id": request.custom_id,
        "response": "",
        "error": last_error or "Unknown API failure",
        "seconds": round(time.perf_counter() - started, 6),
        "usage": {},
    }


async def _run_async(
    requests: list[ClaudeRequest],
    progress_path: Path,
    concurrency: int,
    retries: int,
) -> dict[str, dict[str, Any]]:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    results = read_progress(progress_path)
    pending = [item for item in requests if results.get(item.custom_id, {}).get("error", "missing")]
    print(f"[Claude realtime] resumed={len(requests) - len(pending)} pending={len(pending)}", flush=True)
    if not pending:
        return results
    queue: asyncio.Queue[ClaudeRequest] = asyncio.Queue()
    for item in pending:
        queue.put_nowait(item)
    headers = {
        "x-api-key": load_api_key(),
        "anthropic-version": API_VERSION,
        "content-type": "application/json",
    }
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(120.0, connect=30.0)
    write_lock = asyncio.Lock()
    completed = 0
    async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits, trust_env=True) as client:
        async def worker() -> None:
            nonlocal completed
            while True:
                try:
                    request = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                item = await _call_one(client, request, retries)
                async with write_lock:
                    append_progress(progress_path, item)
                    results[request.custom_id] = item
                    completed += 1
                    if completed == 1 or completed % 25 == 0 or completed == len(pending):
                        failures = sum(bool(results.get(req.custom_id, {}).get("error")) for req in requests)
                        print(
                            f"[Claude realtime] processed={completed}/{len(pending)} new; failures={failures}",
                            flush=True,
                        )
                queue.task_done()

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results


def run_realtime(
    requests: list[ClaudeRequest],
    progress_path: Path,
    *,
    concurrency: int = 5,
    retries: int = 8,
) -> dict[str, dict[str, Any]]:
    ids = [item.custom_id for item in requests]
    if len(ids) != len(set(ids)):
        raise ValueError("Claude request custom IDs must be unique")
    return asyncio.run(_run_async(requests, progress_path, concurrency, retries))


def request_metadata(
    requests: list[ClaudeRequest],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "model": MODEL_ID,
        "api_mode": "realtime_messages",
        "requests": len(requests),
        "conservative_max_cost_usd": round(conservative_cost(requests), 6),
        **usage_summary(results, (item.custom_id for item in requests)),
    }


def config_dict(value: Any) -> dict[str, Any]:
    result = asdict(value)
    for key, item in list(result.items()):
        if isinstance(item, Path):
            result[key] = str(item)
    return result
