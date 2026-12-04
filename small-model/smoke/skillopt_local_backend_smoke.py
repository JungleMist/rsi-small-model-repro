#!/usr/bin/env python3
"""SkillOpt qwen_chat 后端直连本地 vLLM 的冒烟。

不走训练循环，只验证复现真正使用的 SkillOpt 后端能连上两个本地端点：

    target    -> qwen3.5-4b @ http://127.0.0.1:8002/v1
    optimizer -> qwen3.5-9b @ http://127.0.0.1:8001/v1

端点/模型可用与运行脚本相同的环境变量覆盖（LOCAL_TARGET_BASE_URL 等）。

依赖：需要能 import `skillopt.model`（会间接 import `openai`）。
本机可直接用 vLLM 环境运行：

    /home/sujunhang/envs/vllm/bin/python smoke/skillopt_local_backend_smoke.py

用法：
    python3 smoke/skillopt_local_backend_smoke.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLOPT_ROOT = REPO_ROOT / "skillopt"
if str(SKILLOPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILLOPT_ROOT))

OPTIMIZER_MODEL = os.environ.get("LOCAL_OPTIMIZER_MODEL", "qwen3.5-9b")
OPTIMIZER_BASE_URL = os.environ.get("LOCAL_OPTIMIZER_BASE_URL", "http://127.0.0.1:8001/v1")
TARGET_MODEL = os.environ.get("LOCAL_TARGET_MODEL", "qwen3.5-4b")
TARGET_BASE_URL = os.environ.get("LOCAL_TARGET_BASE_URL", "http://127.0.0.1:8002/v1")


def _configure_env() -> None:
    """qwen_backend 在 import 时读取环境变量，所以必须先设置再 import。"""
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["OPTIMIZER_QWEN_CHAT_BASE_URL"] = OPTIMIZER_BASE_URL
    os.environ["OPTIMIZER_QWEN_CHAT_MODEL"] = OPTIMIZER_MODEL
    os.environ["OPTIMIZER_QWEN_CHAT_THINKING_MODE"] = "disabled"
    os.environ["OPTIMIZER_QWEN_CHAT_TEMPERATURE"] = "0"
    os.environ["TARGET_QWEN_CHAT_BASE_URL"] = TARGET_BASE_URL
    os.environ["TARGET_QWEN_CHAT_MODEL"] = TARGET_MODEL
    os.environ["TARGET_QWEN_CHAT_THINKING_MODE"] = "disabled"
    os.environ["TARGET_QWEN_CHAT_TEMPERATURE"] = "0"

    # 本地请求绕过代理。
    for key in ("NO_PROXY", "no_proxy"):
        raw = os.environ.get(key, "")
        kept = [p.strip() for p in raw.split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in kept:
                kept.append(host)
        os.environ[key] = ",".join(kept)


def main() -> int:
    _configure_env()

    try:
        from skillopt.model import qwen_backend as backend
    except ImportError as exc:
        print(f"FAIL: 无法 import skillopt.model.qwen_backend: {exc}", file=sys.stderr)
        print(
            "提示：可用 /home/sujunhang/envs/vllm/bin/python 运行（该环境已装 openai）。",
            file=sys.stderr,
        )
        return 2

    print(
        "target backend:",
        backend.TARGET_CONFIG.deployment,
        backend.TARGET_CONFIG.base_url,
        f"thinking={backend.TARGET_CONFIG.thinking_mode}",
    )
    print(
        "optimizer backend:",
        backend.OPTIMIZER_CONFIG.deployment,
        backend.OPTIMIZER_CONFIG.base_url,
        f"thinking={backend.OPTIMIZER_CONFIG.thinking_mode}",
    )

    text, usage = backend.chat_target(
        "You are a helpful assistant.",
        "Reply with exactly: OK",
        max_completion_tokens=32,
    )
    print(f"target ({TARGET_MODEL}): {text!r} usage={usage}")
    if text.strip() != "OK":
        print(f"FAIL: target returned {text!r}, expected 'OK'", file=sys.stderr)
        return 1

    text2, usage2 = backend.chat_optimizer(
        "You are a helpful assistant.",
        "Reply with exactly: OK",
        max_completion_tokens=32,
    )
    print(f"optimizer ({OPTIMIZER_MODEL}): {text2!r} usage={usage2}")
    if text2.strip() != "OK":
        print(f"FAIL: optimizer returned {text2!r}, expected 'OK'", file=sys.stderr)
        return 1

    print("SKILLOPT LOCAL BACKEND SMOKE OK: target and optimizer both passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
