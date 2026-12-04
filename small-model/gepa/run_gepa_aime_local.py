#!/usr/bin/env python3
"""GEPA 本地 vLLM 驱动：AIME system prompt 优化。

本地小模型适配：

1. 确保 127.0.0.1 与 localhost 直连。
2. 显式 LM 实例 + `extra_body={"chat_template_kwargs":
   {"enable_thinking": False}}` 关闭 Qwen3 默认 thinking。
3. 本地 vLLM 没有 --api-key；LiteLLM 的 openai provider 要求非空
   key，因此默认使用占位符 `EMPTY`（vLLM 不校验）。

另外两处本地环境适配（2026-11-23 冒烟时补上）：

4. AIME 数据集由 `gepa.examples.aime.init_dataset()` 用 `datasets` 从
   HuggingFace 拉取，而本机 huggingface.co 直连被重置：默认把
   `HF_ENDPOINT` 指到 hf-mirror.com（可用 `--hf-endpoint` 覆盖）。
5. `runs/` 默认锚定到工作区根目录（本文件在 small-model/gepa/ 下），
   不随当前目录变化；此前默认是相对路径，从 `small-model/` 启动会把
   产物落到 `small-model/runs/`，与 README 记录的 `runs/` 不一致。

默认分工（与 SkillOpt 本地启动器一致）：

    task        : qwen3.5-4b @ http://127.0.0.1:8002/v1
    reflection  : qwen3.5-9b @ http://127.0.0.1:8001/v1

只接 9B（两个角色都用 8001）：

    python run_gepa_aime_local.py \
      --task-model qwen3.5-9b --task-base-url http://127.0.0.1:8001/v1

用法（在 small-model/ 下）：

    .venv-gepa/bin/python gepa/run_gepa_aime_local.py --max-metric-calls 30

依赖：见 small-model/README.md 的 `.venv-gepa` 一节（litellm、datasets、
tenacity、tqdm、cloudpickle）；GEPA 本体用本仓库的 ../gepa/src，不装包、
不改上游。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

# 本文件在 <repo>/small-model/gepa/ 下，parents[2] 是工作区根目录。
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_TASK_MODEL = "qwen3.5-4b"
DEFAULT_TASK_BASE_URL = "http://127.0.0.1:8002/v1"
DEFAULT_REFLECTION_MODEL = "qwen3.5-9b"
DEFAULT_REFLECTION_BASE_URL = "http://127.0.0.1:8001/v1"
DEFAULT_RUN_DIR = str(REPO_ROOT / "runs" / "gepa_aime_local")
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
# vLLM 默认不校验 key；非空只为满足 LiteLLM 的 openai provider。
DEFAULT_API_KEY = "EMPTY"


def _configure_env(hf_endpoint: str) -> None:
    """设置本地直连与 HuggingFace 镜像；必须在 import gepa/datasets 之前调用。

    只改本进程的环境变量，不动系统配置。
    """
    for key in ("NO_PROXY", "no_proxy"):
        raw = os.environ.get(key, "")
        kept = [part.strip() for part in raw.split(",") if part.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in kept:
                kept.append(host)
        os.environ[key] = ",".join(kept)

    # huggingface.co 直连被重置（见 AGENTS.md）；默认走 hf-mirror。
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _add_gepa_src() -> None:
    """未安装 gepa 时，回退到本仓库的 ../gepa/src（优先于任何已装版本）。"""
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "gepa" / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _http_json(url: str, payload: dict | None, api_key: str, timeout: float) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _preflight(base_url: str, model: str, api_key: str, role: str) -> None:
    """启动前确认端点可用、模型名正确、thinking 已关。

    否则 LiteLLM 会先重试 3 次再抛一个不带上下文的长异常；8002 没起时
    尤其难排查（README 记录过）。`/models` 不通或模型名不在列表里直接
    SystemExit；chat 探测只告警（端点忙/排队时不该阻断冒烟）。
    """
    base = base_url.rstrip("/")
    try:
        models = _http_json(f"{base}/models", None, api_key, timeout=10.0)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise SystemExit(
            f"[preflight] {role} 端点不可用：{base}（{exc}）。"
            "检查 vLLM 是否已启动，或用 --task-base-url/--reflection-base-url 指定其它端点。"
        ) from exc

    model_ids = [item.get("id") for item in models.get("data", [])]
    if model not in model_ids:
        raise SystemExit(
            f"[preflight] {role} 模型 {model!r} 不在 {base}/models 里；"
            f"可用模型：{model_ids}。注意要写 served-model-name，不是 HuggingFace id。"
        )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
        "temperature": 0,
        # 与 LM 实例所发字段一致，顺便验证模板接受该参数。
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        reply = _http_json(f"{base}/chat/completions", payload, api_key, timeout=60.0)
        content = (reply["choices"][0]["message"].get("content") or "").strip()
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
        # /models 已经通过，说明端点活着；chat 失败多半是排队/瞬时问题
        # （8001 常被其它训练任务占满），不值得让整个冒烟起不来。
        print(
            f"[preflight] 警告：{role} 的 chat/completions 探测失败（{exc}）；"
            "继续运行，模型真不可用会在首次评测时报错。",
            file=sys.stderr,
        )
        return
    print(f"[preflight] {role}: {model} @ {base} -> {content[:40]!r}")


def _make_task_adapter(task_lm, max_workers: int):
    """构造一个走 `LM.batch_complete` 并发路径的 DefaultAdapter。

    上游 `DefaultAdapter.evaluate` 只有在 `model` 是**字符串**时才调用
    `LM.batch_complete`；传显式 `LM` 实例（为了 api_base / extra_body 关
    thinking 只能这么传）会落到 `[model_fn(messages) for ...]` 的串行分支。
    AIME val=10、单题最长 8192 token 时，串行会把一次全量验证拖到 40 分钟
    以上（2026-11-23 实测：vLLM 的 num_requests_running 恒为 1）。

    这个子类只补上 `self._lm`，其余评测/打分逻辑完全复用上游实现。
    """
    from gepa.adapters.default_adapter.default_adapter import DefaultAdapter

    class _ParallelDefaultAdapter(DefaultAdapter):
        def __init__(self, lm):
            super().__init__(model=lm, max_litellm_workers=max_workers)
            self._lm = lm

    return _ParallelDefaultAdapter(task_lm)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GEPA AIME prompt optimization on local vLLM endpoints"
    )
    parser.add_argument("--task-model", default=os.environ.get("LOCAL_TASK_MODEL", DEFAULT_TASK_MODEL))
    parser.add_argument("--task-base-url", default=os.environ.get("LOCAL_TASK_BASE_URL", DEFAULT_TASK_BASE_URL))
    parser.add_argument(
        "--reflection-model",
        default=os.environ.get("LOCAL_REFLECTION_MODEL", DEFAULT_REFLECTION_MODEL),
    )
    parser.add_argument(
        "--reflection-base-url",
        default=os.environ.get("LOCAL_REFLECTION_BASE_URL", DEFAULT_REFLECTION_BASE_URL),
    )
    parser.add_argument("--api-key", default=os.environ.get("LOCAL_API_KEY", DEFAULT_API_KEY))
    parser.add_argument("--run-dir", default=os.environ.get("LOCAL_RUN_DIR", DEFAULT_RUN_DIR))
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT))
    parser.add_argument("--max-metric-calls", type=int, default=30)
    parser.add_argument("--train-size", type=int, default=20)
    parser.add_argument("--val-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    # AIME 推理很长：2048 会顶到上限被截断（2026-11-21 Featherless 冒烟的
    # stderr 里每条任务都是 finish_reason='length'）。本地无费用，默认放宽。
    parser.add_argument("--task-max-tokens", type=int, default=8192)
    parser.add_argument("--reflection-max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=600.0, help="单次 LiteLLM 请求超时（秒）")
    # 与 vLLM 的 --max-num-seqs 对齐；batch_complete 的并发上限。
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--progress", action="store_true", help="显示 tqdm 进度条")
    parser.add_argument("--skip-preflight", action="store_true", help="跳过端点/模型预检")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    _configure_env(args.hf_endpoint)
    if not args.skip_preflight:
        _preflight(args.task_base_url, args.task_model, args.api_key, "task")
        _preflight(args.reflection_base_url, args.reflection_model, args.api_key, "reflection")
    _add_gepa_src()

    try:
        import gepa
        import litellm
        from gepa.lm import LM
    except ImportError as exc:
        raise SystemExit(
            f"缺少 GEPA 依赖：{exc}。按 small-model/README.md 重建 .venv-gepa"
            "（litellm、datasets、tenacity、tqdm、cloudpickle），GEPA 本体走 ../gepa/src。"
        ) from exc

    # vLLM 的 served-model-name 不在 LiteLLM 的成本表里，LM 里的
    # completion_cost 会走未知 provider 分支并打印一屏 "Provider List"
    # （真正的异常已被 LM 吞掉，属纯噪声）。关掉这段调试输出。
    litellm.suppress_debug_info = True

    trainset, valset, _ = gepa.examples.aime.init_dataset()
    trainset = trainset[: args.train_size]
    valset = valset[: args.val_size]
    if not trainset or not valset:
        raise SystemExit(f"数据集切分后为空：train={len(trainset)} val={len(valset)}")

    seed_prompt = {
        "system_prompt": (
            "You are a helpful assistant. Answer the question. "
            "Put your final answer in the format '### <answer>'"
        )
    }

    lm_common = {
        "api_key": args.api_key,
        "timeout": args.timeout,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    task_lm = LM(
        f"openai/{args.task_model}",
        temperature=0,
        max_tokens=args.task_max_tokens,
        api_base=args.task_base_url,
        **lm_common,
    )
    reflection_lm = LM(
        f"openai/{args.reflection_model}",
        temperature=0,
        max_tokens=args.reflection_max_tokens,
        api_base=args.reflection_base_url,
        **lm_common,
    )

    print(f"task_lm=openai/{args.task_model} @ {args.task_base_url}", flush=True)
    print(f"reflection_lm=openai/{args.reflection_model} @ {args.reflection_base_url}", flush=True)
    print(f"train={len(trainset)} val={len(valset)} max_metric_calls={args.max_metric_calls}", flush=True)
    print(f"run_dir={args.run_dir} max_workers={args.max_workers}", flush=True)

    # 注意：不能把 LM 实例直接作为 task_lm 传——那样上游 DefaultAdapter 会逐条
    # 串行调用（见 _make_task_adapter 的注释）。用 adapter= 才能并发。
    task_adapter = _make_task_adapter(task_lm, args.max_workers)
    result = gepa.optimize(
        seed_candidate=seed_prompt,
        trainset=trainset,
        valset=valset,
        adapter=task_adapter,
        max_metric_calls=args.max_metric_calls,
        reflection_lm=reflection_lm,
        seed=args.seed,
        run_dir=args.run_dir,
        display_progress_bar=args.progress,
    )

    print("Optimized prompt:", result.best_candidate["system_prompt"])
    print(f"Best val score: {result.best_score:.4f}")
    print(f"Candidates: {result.num_candidates}")
    for idx, (candidate, score) in enumerate(zip(result.candidates, result.val_aggregate_scores, strict=True)):
        print(f"  candidate[{idx}] val={score:.4f} prompt={candidate['system_prompt']!r}")
    print(
        f"task tokens in/out={task_lm.total_tokens_in}/{task_lm.total_tokens_out} "
        f"reflection tokens in/out={reflection_lm.total_tokens_in}/{reflection_lm.total_tokens_out}"
    )
    print(f"artifact dir: {result.run_dir or args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
