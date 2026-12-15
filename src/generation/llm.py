"""
llm.py
------
Local LLM wrapper around llama_cpp.Llama using the chat-completion API.

Supports:
  - Blocking generation via chat() / generate()
  - Token streaming via chat_stream() (for progressive UI display)
  - Token counting via count_tokens() (for prompt-size diagnostics)
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterator, List, Optional

from llama_cpp import Llama

import config


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    prompt_ms: float
    completion_ms: float
    total_ms: float
    finish_reason: str

    def to_dict(self) -> Dict:
        return asdict(self)


class LLM:
    """Thin wrapper around llama.cpp with chat-template support."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_ctx: Optional[int] = None,
        n_threads: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        self.model_path = model_path or config.get_llm_path()
        self.n_ctx = n_ctx if n_ctx is not None else config.LLM_N_CTX
        self.n_threads = n_threads if n_threads is not None else config.LLM_N_THREADS
        self.n_gpu_layers = (
            n_gpu_layers if n_gpu_layers is not None else config.LLM_N_GPU_LAYERS
        )

        self.model = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layers,
            verbose=verbose,
        )

    # ---------- Token counting ----------
    def count_tokens(self, text: str) -> int:
        """Count tokens with the model's own tokenizer (fast, local)."""
        try:
            return len(self.model.tokenize(text.encode("utf-8")))
        except Exception:
            return max(1, len(text.split()))

    # ---------- Blocking chat ----------
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 0.9,
    ) -> LLMResponse:
        max_tokens = max_tokens if max_tokens is not None else config.LLM_MAX_TOKENS
        temperature = (
            temperature if temperature is not None else config.LLM_TEMPERATURE
        )

        t0 = time.perf_counter()
        out = self.model.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        total_ms = (time.perf_counter() - t0) * 1000

        choice = out["choices"][0]
        usage = out.get("usage", {}) or {}
        timings = out.get("timings", {}) or {}

        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))

        # Some llama-cpp-python builds do not return timings; estimate.
        prompt_ms = float(timings.get("prompt_ms", 0.0))
        predicted_ms = float(timings.get("predicted_ms", 0.0))
        if prompt_ms <= 0.0 and predicted_ms <= 0.0:
            total_tokens = prompt_tokens + completion_tokens
            if total_tokens > 0:
                prompt_ms = total_ms * (prompt_tokens / total_tokens)
                predicted_ms = total_ms * (completion_tokens / total_tokens)
            else:
                prompt_ms = 0.0
                predicted_ms = total_ms

        return LLMResponse(
            text=(choice["message"].get("content") or "").strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_ms=prompt_ms,
            completion_ms=predicted_ms,
            total_ms=total_ms,
            finish_reason=str(choice.get("finish_reason", "")),
        )

    # ---------- Streaming chat ----------
    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 0.9,
    ) -> Iterator[str]:
        """Yield text chunks as they are generated (ChatML applied)."""
        max_tokens = max_tokens if max_tokens is not None else config.LLM_MAX_TOKENS
        temperature = (
            temperature if temperature is not None else config.LLM_TEMPERATURE
        )

        stream = self.model.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=True,
        )
        for chunk in stream:
            choice = chunk["choices"][0]
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if content:
                yield content

    def generate(
        self,
        system: str,
        user: str,
        **kwargs,
    ) -> LLMResponse:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self.chat(messages, **kwargs)