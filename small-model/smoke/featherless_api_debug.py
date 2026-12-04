#!/usr/bin/env python3
"""Featherless API 调试（纯标准库，不依赖 gepa/skillopt）。

分三段，密钥缺失也能跑前两段：

1. 无密钥探测：GET {base}/models（Featherless 的模型列表不要求鉴权），
   检查默认的 4B/9B 模型在不在列表里（顺带打印 context_length）。
2. api_key 空位：真实 key 统一存放在 small-model/.env（本脚本不读取
   该文件），运行时只认已导出的环境变量 FEATHERLESS_API_KEY。没设置时
   打印填写提示并以退出码 2 结束（表示“等 key”，不是故障）。
3. 有 key 时：Bearer 鉴权重取 /models，再对 4B/9B 各做一次最小对话
   （关闭 thinking，要求回复恰好是 OK），打印耗时与 usage；HTTP 错误
   会把响应体截断打印出来，便于区分 401/403/429/模型名错误。

用法：
    export FEATHERLESS_API_KEY='<粘贴 .env 里的 key>'   # 脚本不读 .env
    python3 smoke/featherless_api_debug.py
    # 可选：
    python3 smoke/featherless_api_debug.py --models Qwen/Qwen3.5-4B --timeout 180
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://api.featherless.ai/v1"
DEFAULT_MODELS = "Qwen/Qwen3.5-4B,Qwen/Qwen3.5-9B"
KEY_ENV = "FEATHERLESS_API_KEY"


def _request(
    method: str,
    url: str,
    api_key: str | None,
    payload: dict | None,
    timeout: float,
) -> tuple[int, str, float]:
    """返回 (HTTP 状态码, 响应体, 耗时秒)；HTTPError 也按状态码返回，不抛异常。"""
    data = None
    headers = {
        "Accept": "application/json",
        "User-Agent": "rsi-small-model-repro/featherless-debug",
    }
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), time.monotonic() - start
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace"), time.monotonic() - start


def _short(body: str, limit: int = 300) -> str:
    body = " ".join(body.split())
    return body if len(body) <= limit else body[:limit] + "…"


def _load_models(body: str) -> dict[str, dict]:
    obj = json.loads(body)
    return {item["id"]: item for item in obj.get("data", []) if "id" in item}


def main() -> int:
    parser = argparse.ArgumentParser(description="Debug the Featherless OpenAI-compatible API")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("FEATHERLESS_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI 兼容 base URL（默认读 FEATHERLESS_BASE_URL）",
    )
    parser.add_argument("--models", default=DEFAULT_MODELS, help="逗号分隔的模型 id 列表")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"Featherless 调试: base_url={base_url}")

    # 1) 无密钥探测
    print("[1/3] 无密钥探测 GET /models ...")
    try:
        status, body, elapsed = _request("GET", f"{base_url}/models", None, None, args.timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  FAIL 网络不可达: {type(exc).__name__}: {exc}")
        return 1
    if status != 200:
        print(f"  FAIL HTTP {status} ({elapsed:.2f}s): {_short(body)}")
        return 1
    try:
        catalog = _load_models(body)
    except (ValueError, KeyError, TypeError) as exc:
        print(f"  FAIL /models 响应不可解析: {type(exc).__name__}: {exc}: {_short(body)}")
        return 1
    print(f"  OK HTTP 200, {len(catalog)} 个模型 ({elapsed:.2f}s)")
    missing = []
    for model in models:
        info = catalog.get(model)
        if info is None:
            missing.append(model)
            print(f"  - {model}: 不在列表里")
            continue
        print(
            f"  - {model}: 在列, context_length={info.get('context_length')}, "
            f"max_completion_tokens={info.get('max_completion_tokens')}"
        )

    # 2) api_key 空位
    api_key = os.environ.get(KEY_ENV, "").strip()
    if not api_key:
        print(f"[2/3] api_key: 空位（未设置 {KEY_ENV}）")
        print("      真实 key 存放在 small-model/.env；按约定脚本不读取该文件。")
        print("      手动导出后重跑本脚本：")
        print(f"        export {KEY_ENV}='<粘贴 .env 里的 key>'")
        print("[3/3] 跳过鉴权与对话冒烟。")
        return 2

    print("[2/3] 密钥鉴权 GET /models ...")
    status, body, elapsed = _request("GET", f"{base_url}/models", api_key, None, args.timeout)
    if status != 200:
        print(f"  FAIL HTTP {status} ({elapsed:.2f}s): {_short(body)}")
        return 1
    print(f"  OK HTTP 200 ({elapsed:.2f}s), key 可用")

    # 3) 最小对话冒烟
    print("[3/3] 最小对话冒烟（thinking 已关）...")
    failures = 0
    for model in models:
        if model in missing:
            print(f"  {model}: SKIP（不在 /models 列表里）")
            failures += 1
            continue
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Reply with exactly: OK"},
            ],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        status, body, elapsed = _request(
            "POST", f"{base_url}/chat/completions", api_key, payload, args.timeout
        )
        if status != 200:
            print(f"  {model}: FAIL HTTP {status} ({elapsed:.2f}s): {_short(body)}")
            failures += 1
            continue
        try:
            completion = json.loads(body)
            message = completion["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            print(f"  {model}: FAIL 响应不可解析: {type(exc).__name__}: {exc}: {_short(body)}")
            failures += 1
            continue
        text = (message.get("content") or "").strip()
        reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
        usage = completion.get("usage") or {}
        print(f"  {model}: {elapsed:.1f}s reply={text[:80]!r} usage={usage}")
        if reasoning:
            print(f"    注意: 返回了 reasoning 内容（thinking 未关？）: {reasoning[:100]!r}")
        if text != "OK":
            print(f"    提示: 期望恰好是 'OK'，实际是 {text[:80]!r}")
            failures += 1

    if failures:
        print(f"FEATHERLESS DEBUG FAILED: {failures} 项未通过")
        return 1
    print("FEATHERLESS DEBUG OK: /models、密钥鉴权、4B/9B 对话均通")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
