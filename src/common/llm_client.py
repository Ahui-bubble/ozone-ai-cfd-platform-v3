# -*- coding: utf-8 -*-
"""
统一 LLM 客户端 (src/common/llm_client.py)

默认后端: DeepSeek V4 (OpenAI 兼容端点), Key 取环境变量 DEEPSEEK_API_KEY。
可选后端: 通义千问 Qwen (dashscope 兼容端点), Key 取 DASHSCOPE_API_KEY。

设计要点:
    - 所有模块只依赖 chat() / chat_json() 两个函数, 换后端不改业务代码。
    - 无 Key 或调用失败时不抛异常中断管线, 而是返回 LLMResponse(ok=False),
      由调用方决定用本地兜底逻辑, 保证离线也能跑通闭环。
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from common.paths import get_logger

logger = get_logger("llm_client")

# ---- 后端注册表: name -> (base_url, 默认模型, 环境变量名) ----
BACKENDS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "chat_model": "deepseek-v4",
        "vision_model": "deepseek-v4",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "chat_model": "qwen-plus",
        "vision_model": "qwen-vl-plus",
        "env_key": "DASHSCOPE_API_KEY",
    },
}

DEFAULT_BACKEND = os.environ.get("OZONE_LLM_BACKEND", "deepseek").lower()


@dataclass
class LLMResponse:
    """统一返回体。ok=False 时 error 说明原因, 调用方走本地兜底。"""
    ok: bool
    content: str = ""
    error: str = ""
    backend: str = ""
    model: str = ""
    payload: Dict = field(default_factory=dict)


def resolve_backend(backend: Optional[str] = None) -> str:
    """确定实际使用的后端: 显式指定 > 默认后端 > 任一已配置 Key 的后端。"""
    name = (backend or DEFAULT_BACKEND).lower()
    if name in BACKENDS and os.environ.get(BACKENDS[name]["env_key"]):
        return name
    for candidate, cfg in BACKENDS.items():
        if os.environ.get(cfg["env_key"]):
            return candidate
    return name if name in BACKENDS else "deepseek"


def get_api_key(backend: str, api_key: Optional[str] = None) -> str:
    return api_key or os.environ.get(BACKENDS[backend]["env_key"], "")


def chat(
    messages: List[Dict],
    backend: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
    timeout: float = 180.0,
    vision: bool = False,
) -> LLMResponse:
    """
    发起一次对话补全。

    messages: OpenAI 格式消息列表 (多模态时 content 可为 list)。
    vision:   True 时使用后端的视觉模型 (如需读云图)。
    """
    name = resolve_backend(backend)
    cfg = BACKENDS[name]
    key = get_api_key(name, api_key)
    mdl = model or (cfg["vision_model"] if vision else cfg["chat_model"])

    if not key:
        msg = f"未配置 {cfg['env_key']}, 跳过 LLM 调用"
        logger.warning(msg)
        return LLMResponse(ok=False, error=msg, backend=name, model=mdl)

    try:
        from openai import OpenAI
    except ImportError as e:
        msg = f"未安装 openai SDK ({e}), 请 pip install openai"
        logger.error(msg)
        return LLMResponse(ok=False, error=msg, backend=name, model=mdl)

    try:
        client = OpenAI(api_key=key, base_url=cfg["base_url"],
                        timeout=timeout, max_retries=2)
        logger.info("调用 LLM: backend=%s model=%s", name, mdl)
        resp = client.chat.completions.create(
            model=mdl, messages=messages, temperature=temperature)
        content = resp.choices[0].message.content or ""
        return LLMResponse(ok=True, content=content, backend=name, model=mdl)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        logger.error("LLM 调用失败: %s", msg)
        return LLMResponse(ok=False, error=msg, backend=name, model=mdl)


def extract_json(text: str) -> Dict:
    """
    从 LLM 回复中稳健抽取 JSON 对象。

    兼容 ```json 代码块包裹、前后夹带解释性文字等常见情况。
    """
    if not text:
        raise ValueError("LLM 返回为空")
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`")
        if body.lower().startswith("json"):
            body = body[4:]
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"回复中未找到 JSON: {body[:200]}")
    return json.loads(body[start:end + 1])


def chat_json(
    system_prompt: str,
    user_prompt: str,
    backend: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
) -> LLMResponse:
    """要求 LLM 返回结构化 JSON, 解析结果写入 payload。"""
    resp = chat(
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": user_prompt}],
        backend=backend, model=model, api_key=api_key, temperature=temperature)
    if not resp.ok:
        return resp
    try:
        resp.payload = extract_json(resp.content)
    except Exception as e:
        resp.ok = False
        resp.error = f"JSON 解析失败: {e}"
        logger.error(resp.error)
    return resp


def chat_vision_json(
    system_prompt: str,
    user_text: str,
    image_b64_list: List[str],
    backend: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
) -> LLMResponse:
    """把若干 PNG/JPEG 的 base64 图交给视觉模型, 要求返回 JSON。"""
    content = [{"type": "text", "text": user_text}]
    for b64 in image_b64_list:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    resp = chat(
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": content}],
        backend=backend, model=model, api_key=api_key,
        temperature=temperature, vision=True)
    if not resp.ok:
        return resp
    try:
        resp.payload = extract_json(resp.content)
    except Exception as e:
        resp.ok = False
        resp.error = f"JSON 解析失败: {e}"
        logger.error(resp.error)
    return resp


def backend_status() -> Dict[str, bool]:
    """返回各后端 Key 配置情况, 供 UI 展示。"""
    return {name: bool(os.environ.get(cfg["env_key"]))
            for name, cfg in BACKENDS.items()}


if __name__ == "__main__":
    logger.info("默认后端: %s", resolve_backend())
    logger.info("Key 配置情况: %s", backend_status())
