#!/usr/bin/env python3
"""GEPA/LiteLLM 诊断：单次调用与小批量调用是否通。

2026-11-21 GEPA 冒烟在种子验证集评估时失败：
LM.batch_complete 里拿到 InternalServerError 对象而非响应。
本脚本隔离变量：先 1 次单调用，再 3 次小批量，定位是单点 500、
并发问题，还是模型名/端点问题。密钥从 FEATHERLESS_API_KEY 读取。
"""
from __future__ import annotations

import os
key = os.environ.get("FEATHERLESS_API_KEY", "").strip()
if not key:
    raise SystemExit("请先 export FEATHERLESS_API_KEY")
os.environ["OPENAI_API_BASE"] = "https://api.featherless.ai/v1"
os.environ["OPENAI_API_KEY"] = key


import litellm

print("== 单次 completion ==")
try:
    resp = litellm.completion(
        model="openai/Qwen/Qwen3.5-4B",
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        max_tokens=16,
    )
    print("OK:", repr(resp.choices[0].message.content))
except Exception as e:
    print("FAIL:", type(e).__name__, str(e)[:500])

print("== batch_completion x3 ==")
try:
    resps = litellm.batch_completion(
        model="openai/Qwen/Qwen3.5-4B",
        messages=[
            [{"role": "user", "content": "Reply with exactly: OK"}],
            [{"role": "user", "content": "Reply with exactly: OK"}],
            [{"role": "user", "content": "Reply with exactly: OK"}],
        ],
        max_tokens=16,
    )
    for i, r in enumerate(resps):
        print(i, type(r).__name__, repr(getattr(getattr(r, "choices", [None])[0], "message", None)))
except Exception as e:
    print("FAIL:", type(e).__name__, str(e)[:500])
