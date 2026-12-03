"""Gemini API LLM client with Pydantic structured output, transient retry fallback, and offline mock."""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class BaseLLMClient(ABC):
    """Abstract interface for text generation and Pydantic-validated structured output."""

    @abstractmethod
    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        """Generate a text/markdown response."""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
        temperature: float = 0.0,
        max_retries: int = 1,
    ) -> T:
        last_err: Exception | None = None
        prompt_to_send = user_prompt
        for attempt in range(max_retries + 1):
            try:
                raw_json = self._generate_json_raw(
                    system_prompt=system_prompt,
                    user_prompt=prompt_to_send,
                    schema=schema,
                    temperature=temperature,
                )
                return schema.model_validate_json(raw_json)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_err = exc
                if attempt < max_retries:
                    prompt_to_send = (
                        f"{user_prompt}\n\nPREVIOUS OUTPUT FAILED VALIDATION ({exc}). "
                        "Return ONLY valid JSON conforming strictly to the schema."
                    )
        raise RuntimeError(f"Structured generation failed: {last_err}")

    @abstractmethod
    def _generate_json_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[BaseModel],
        temperature: float,
    ) -> str:
        """Generate raw JSON string conforming to `schema`."""


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini API client via `google-genai` SDK with transient error fallback."""

    _FALLBACK_MODELS = (
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
    )

    def __init__(self, model_name: str = "gemini-3.8-flash", api_key: str | None = None) -> None:
        from google import genai
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise EnvironmentError("GEMINI_API_KEY is not set.")
        self.client = genai.Client(api_key=key)
        self.types = types
        self.model_name = model_name

    def _call_with_fallback(self, contents: str, config_kwargs: dict) -> str:
        candidates = [self.model_name, *(m for m in self._FALLBACK_MODELS if m != self.model_name)]
        last_exc: Exception | None = None
        for round_idx in range(2):
            for model in candidates:
                try:
                    resp = self.client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=self.types.GenerateContentConfig(
                            **config_kwargs,
                            http_options=self.types.HttpOptions(timeout=35000),
                        ),
                    )
                    return (resp.text or "").strip()
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    if any(code in msg for code in ("503", "504", "429", "404", "UNAVAILABLE", "DEADLINE_EXCEEDED", "timed out", "NOT_FOUND")):
                        continue
                    raise
            time.sleep(1.5 * (round_idx + 1))
        raise RuntimeError(f"All Gemini models failed: {last_exc}")

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        return self._call_with_fallback(
            contents=user_prompt,
            config_kwargs={"system_instruction": system_prompt, "temperature": temperature},
        )

    def _generate_json_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[BaseModel],
        temperature: float,
    ) -> str:
        raw = self._call_with_fallback(
            contents=user_prompt,
            config_kwargs={
                "system_instruction": system_prompt,
                "temperature": temperature,
                "response_mime_type": "application/json",
                "response_schema": schema,
            },
        )
        return raw or "{}"


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM mock used for unit tests and zero-API ablations."""

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        return "Mock synthesis based strictly on retrieved evidence."

    def _generate_json_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[BaseModel],
        temperature: float,
    ) -> str:
        return "{}"


def create_llm_client(provider: str = "gemini", model_name: str = "gemini-3.8-flash") -> BaseLLMClient:
    if provider == "gemini":
        return GeminiLLMClient(model_name=model_name)
    return MockLLMClient()
