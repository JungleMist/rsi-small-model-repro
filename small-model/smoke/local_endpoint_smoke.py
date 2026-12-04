#!/usr/bin/env python3
"""本地 vLLM 端点冒烟（纯标准库，不依赖 gepa/skillopt）。

对 target 与 optimizer 两个 OpenAI 兼容端点分别：

1. GET  {base}/models，确认 served model 名存在；
2. POST {base}/chat/completions，关闭 thinking，要求回复恰好是 OK。

默认端点（可用环境变量覆盖）：

    LOCAL_TARGET_BASE_URL=http://127.0.0.1:8002/v1   LOCAL_TARGET_MODEL=qwen3.5-4b
    LOCAL_OPTIMIZER_BASE_URL=http://127.0.0.1:8001/v1 LOCAL_OPTIMIZER_MODEL=qwen3.5-9b

用法：
    python3 smoke/local_endpoint_smoke.py
    python3 smoke/local_endpoint_smoke.py --timeout 300
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request


def _default_endpoints() -> list[tuple[str, str, str]]:
    return [
        (
            "target",
            os.environ.get("LOCAL_TARGET_BASE_URL", "http://127.0.0.1:8002/v1").rstrip("/"),
            os.environ.get("LOCAL_TARGET_MODEL", "qwen3.5-4b"),
        ),
        (
            "optimizer",
            os.environ.get("LOCAL_OPTIMIZER_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/"),
            os.environ.get("LOCAL_OPTIMIZER_MODEL", "qwen3.5-9b"),
        ),
    ]


def _request_json(url: str, payload: dict | None, timeout: float) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # 空 ProxyHandler：本地请求不走环境里的 HTTP(S)_PROXY。
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _check(role: str, base_url: str, model: str, timeout: float) -> bool:
    try:
        models = _request_json(f"{base_url}/models", None, timeout)
        ids = [item.get("id") for item in models.get("data", [])]
        print(f"[{role}] {base_url}/models -> {ids}")
        if model not in ids:
            raise RuntimeError(f"served model {model!r} not found; available={ids}")

        completion = _request_json(
            f"{base_url}/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
                "max_tokens": 32,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout,
        )
        text = completion["choices"][0]["message"].get("content", "").strip()
        usage = completion.get("usage") or {}
        print(f"[{role}] {model} -> {text!r} usage={usage}")
        if text != "OK":
            raise RuntimeError(f"expected 'OK', got {text!r}")
        return True
    except (urllib.error.URLError, KeyError, IndexError, ValueError, RuntimeError) as exc:
        print(f"[{role}] FAIL: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test local vLLM OpenAI-compatible endpoints")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    results = [_check(role, base, model, args.timeout) for role, base, model in _default_endpoints()]
    if all(results):
        print(f"LOCAL ENDPOINT SMOKE OK: {len(results)}/{len(results)} endpoints passed")
        return 0
    print(f"LOCAL ENDPOINT SMOKE FAILED: {sum(results)}/{len(results)} endpoints passed")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
