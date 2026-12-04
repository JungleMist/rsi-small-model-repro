#!/usr/bin/env python3
"""SkillOpt 后端冒烟：直连 Featherless 小模型。

用 `qwen_chat` 后端（不是 `openai_compatible`），原因在 2026-11-21 的
冒烟里实测出来了：Qwen3 的 chat template 默认开 thinking，
`openai_compatible` 后端不发 `chat_template_kwargs`，4B 的回复会先吐
一段 "Thinking Process..." 再答题，白白烧掉输出预算、还会污染解析；
`qwen_chat` 后端支持 `QWEN_CHAT_THINKING_MODE=disabled`，会发
`chat_template_kwargs: {"enable_thinking": false}`，且同样是 OpenAI
兼容协议、同样可配任意 base_url。仍不改上游一行代码，只换后端名。

密钥：真实 key 统一存 small-model/.env（本脚本不读取该文件），只认已
export 的 FEATHERLESS_API_KEY。

用法：
    .venv-skillopt/bin/python smoke/skillopt_backend_smoke.py
"""
from __future__ import annotations

import os
import sys

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2] / "skillopt"
sys.path.insert(0, str(REPO_ROOT))


def resolve_api_key() -> str:
    key = os.environ.get("FEATHERLESS_API_KEY", "").strip()
    if key:
        return key
    raise SystemExit("请先 export FEATHERLESS_API_KEY")


def main() -> int:
    api_key = resolve_api_key()
    os.environ["OPTIMIZER_BACKEND"] = "qwen_chat"
    os.environ["TARGET_BACKEND"] = "qwen_chat"
    os.environ["QWEN_CHAT_BASE_URL"] = "https://api.featherless.ai/v1"
    os.environ["QWEN_CHAT_API_KEY"] = api_key
    os.environ["OPTIMIZER_QWEN_CHAT_MODEL"] = "Qwen/Qwen3.5-9B"
    os.environ["TARGET_QWEN_CHAT_MODEL"] = "Qwen/Qwen3.5-4B"
    os.environ["QWEN_CHAT_THINKING_MODE"] = "disabled"
    os.environ["QWEN_CHAT_TEMPERATURE"] = "0"
    # 后端配置在 import 时从环境变量读一次，所以必须先设 env 再 import。
    from skillopt.model import qwen_backend as backend

    text, usage = backend.chat_target(
        "You are a helpful assistant.",
        "Reply with exactly: OK",
        max_completion_tokens=32,
    )
    print(f"target (Qwen3.5-4B): {text!r} usage={usage}")
    assert text.strip() == "OK", f"unexpected target reply: {text!r}"

    text2, usage2 = backend.chat_optimizer(
        "You are a helpful assistant.",
        "Reply with exactly: OK",
        max_completion_tokens=32,
    )
    print(f"optimizer (Qwen3.5-9B): {text2!r} usage={usage2}")
    assert text2.strip() == "OK", f"unexpected optimizer reply: {text2!r}"

    print("SMOKE OK: SkillOpt qwen_chat 后端直连 4B/9B 均通（thinking 已关）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
