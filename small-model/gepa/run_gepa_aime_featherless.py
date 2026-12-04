#!/usr/bin/env python3
"""GEPA 小模型复现驱动：AIME system prompt 优化（Featherless OpenAI 兼容 API）。

不改 GEPA 上游一行代码，只在驱动里做两件配置级的事：

1. 用显式 LM 实例（而非模型名字符串）：`LM("openai/...", api_base=...,
   api_key=..., extra_body={"chat_template_kwargs": {"enable_thinking":
   False}})`，把 thinking 关掉——Qwen3 模板默认开 thinking，不关的话
   回复先吐 "Thinking Process..." 再答题，烧输出预算还污染解析
   （SkillOpt 侧同一问题已用 qwen_chat 后端解决，见 ../README.md）。
2. 密钥：真实 key 只存 small-model/.env；本驱动不读取该文件，只认已
   export 的 FEATHERLESS_API_KEY。

用法：
    export FEATHERLESS_API_KEY='你的 key'   # 从 small-model/.env 复制后 export（脚本不读 .env）
    pip install gepa                        # 或 PYTHONPATH=../gepa/src python ...
    python run_gepa_aime_featherless.py --max-metric-calls 30   # 冒烟（默认 30）

可覆盖：--task-model / --reflection-model / --train-size / --val-size。
默认 task=Qwen3.5-4B、reflection=Qwen3.5-9B；27B 可选，但它在 Featherless
上默认开 thinking，extra_body 已统一关掉，仍请先小预算验证。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

FEATHERLESS_BASE_URL = "https://api.featherless.ai/v1"
# 本文件在 <repo>/small-model/gepa/ 下，parents[2] 是工作区根目录。
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = str(REPO_ROOT / "runs" / "gepa_aime_featherless")
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"


def _resolve_api_key() -> str:
    key = os.environ.get("FEATHERLESS_API_KEY", "").strip()
    if key:
        return key
    raise SystemExit("请先 export FEATHERLESS_API_KEY")


def _make_task_adapter(task_lm, max_workers: int = 10):
    """让 DefaultAdapter 走 `LM.batch_complete` 并发路径。

    上游 `DefaultAdapter.evaluate` 只有在 model 是字符串时才用 batch_complete；
    传显式 LM 实例会退化成逐条串行调用（2026-11-23 本地 vLLM 实测：一次
    10 条验证集同时只有 1 个请求在跑）。子类补上 self._lm，其余复用上游。
    """
    from gepa.adapters.default_adapter.default_adapter import DefaultAdapter

    class _ParallelDefaultAdapter(DefaultAdapter):
        def __init__(self, lm):
            super().__init__(model=lm, max_litellm_workers=max_workers)
            self._lm = lm

    return _ParallelDefaultAdapter(task_lm)


def main() -> int:
    # huggingface.co 直连被重置（本机）；AIME 数据集走 hf-mirror。
    # HF_ENDPOINT 必须在 import datasets/huggingface_hub 之前设置。
    os.environ.setdefault("HF_ENDPOINT", DEFAULT_HF_ENDPOINT)
    parser = argparse.ArgumentParser(description="GEPA AIME prompt optimization on small models via Featherless")
    parser.add_argument("--task-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--reflection-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--max-metric-calls", type=int, default=30)
    parser.add_argument("--train-size", type=int, default=20)
    parser.add_argument("--val-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    # 2048 会把 AIME 解法截断（2026-11-21 冒烟每条任务 finish_reason='length'），
    # 分数因此不可信；Featherless 上 4B/9B 上下文 32k，8192 留足余量。
    parser.add_argument("--task-max-tokens", type=int, default=8192)
    parser.add_argument("--reflection-max-tokens", type=int, default=8192)
    args = parser.parse_args()

    api_key = _resolve_api_key()
    base_url = os.environ.get("FEATHERLESS_BASE_URL", FEATHERLESS_BASE_URL)
    # LiteLLM 读这两个标准环境变量；显式 LM 实例下面也会直传 api_base/api_key，
    # 双保险（字符串模型名走前者，LM 实例走后者）。
    os.environ["OPENAI_API_BASE"] = base_url
    os.environ["OPENAI_API_KEY"] = api_key

    import gepa
    from gepa.lm import LM

    trainset, valset, _ = gepa.examples.aime.init_dataset()
    trainset = trainset[: args.train_size]
    valset = valset[: args.val_size]

    seed_prompt = {
        "system_prompt": (
            "You are a helpful assistant. Answer the question. "
            "Put your final answer in the format '### <answer>'"
        )
    }

    # 显式 LM 实例：api_base/api_key 直传 litellm.completion；
    # extra_body 关 thinking（见文件头说明）；temperature=0 求可复现。
    lm_kwargs = {
        "api_base": base_url,
        "api_key": api_key,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    task_lm = LM(
        f"openai/{args.task_model}", temperature=0, max_tokens=args.task_max_tokens, **lm_kwargs
    )
    reflection_lm = LM(
        f"openai/{args.reflection_model}",
        temperature=0,
        max_tokens=args.reflection_max_tokens,
        **lm_kwargs,
    )

    print(f"task_lm=openai/{args.task_model}  reflection_lm=openai/{args.reflection_model}")
    print(f"train={len(trainset)} val={len(valset)} max_metric_calls={args.max_metric_calls}")

    # 传 adapter= 而不是 task_lm=，否则上游会逐条串行评测（见 _make_task_adapter）。
    task_adapter = _make_task_adapter(task_lm)
    result = gepa.optimize(
        seed_candidate=seed_prompt,
        trainset=trainset,
        valset=valset,
        adapter=task_adapter,
        max_metric_calls=args.max_metric_calls,
        reflection_lm=reflection_lm,
        seed=args.seed,
        run_dir=args.run_dir,
    )

    print("Optimized prompt:", result.best_candidate["system_prompt"])
    print("Best val score:", result.best_score if hasattr(result, "best_score") else "see run_dir")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
