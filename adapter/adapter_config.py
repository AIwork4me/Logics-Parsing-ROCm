"""Adapter configuration for Logics-Parsing-ROCm.

Logics-Parsing-v2: Qwen3-VL model served via vLLM on ROCm.
Direct Python API also available via transformers backend.
"""
from __future__ import annotations

BACKEND = "vllm"

SERVER_URL = "http://127.0.0.1:8000/v1"

API_MODEL_NAME = "logics-parsing-v2"

WEIGHTS_DIR = "weights/Logics-Parsing-v2"

INFERENCE_PARAMS = {
    "prompt": "QwenVL HTML",
    "temperature": 0.1,
    "top_p": 0.5,
    "repetition_penalty": 1.05,
    "max_new_tokens": 16384,
    "max_pixels": 7200 * 32 * 32,
    "min_pixels": 3136,
    "attn_implementation": "flash_attention_2",
    "dtype": "bfloat16",
}


def as_dict() -> dict:
    return {
        "backend": BACKEND,
        "server_url": SERVER_URL,
        "api_model_name": API_MODEL_NAME,
        "weights_dir": WEIGHTS_DIR,
        "inference_params": INFERENCE_PARAMS,
    }
