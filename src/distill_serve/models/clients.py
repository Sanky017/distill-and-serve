"""Live HTTP & HuggingFace model clients implementing LLMClientProtocol."""

from __future__ import annotations

import os

import httpx

from distill_serve.interfaces import LLMClientProtocol
from distill_serve.models.stubs import DeterministicOfflineLLMStub
from distill_serve.prompts import build_prompt_messages, get_guided_json_schema
from distill_serve.schemas import GenerationResponse, TicketInput
from distill_serve.utils.tracing import StepTimer


class OpenAICompatibleTeacherClient(LLMClientProtocol):
    """Live HTTP client for Frontier Teacher LLMs (OpenAI / OpenRouter / Anthropic-compat)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float = 0.2,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._base_url = (
            base_url or os.environ.get("TEACHER_API_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self._api_key = api_key or os.environ.get("TEACHER_API_KEY", "")
        self._model_name = model_name or os.environ.get(
            "TEACHER_MODEL_NAME", "gpt-4o-2024-08-06"
        )
        self._temperature = temperature
        self._timeout = timeout_seconds

    @property
    def model_id(self) -> str:
        return self._model_name

    @property
    def is_synthetic_stub(self) -> bool:
        return False

    def generate_triage(self, ticket: TicketInput) -> GenerationResponse:
        if not self._api_key or self._api_key.startswith("sk-replace"):
            raise RuntimeError(
                "TEACHER_API_KEY is not configured. Set DISTILL_SERVE_MODE=offline for "
                "deterministic stub execution or provide a valid TEACHER_API_KEY in .env."
            )
        timer = StepTimer()
        with timer.measure("prompt_build_ms"):
            messages = build_prompt_messages(ticket, mode="teacher")
            payload = {
                "model": self._model_name,
                "messages": messages,
                "temperature": self._temperature,
                "response_format": {"type": "json_object"},
            }

        with timer.measure("inference_ms"):
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                body = resp.json()

        choice = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return GenerationResponse(
            model_id=self._model_name,
            raw_text=choice,
            prompt_tokens=int(usage.get("prompt_tokens", 200)),
            completion_tokens=int(usage.get("completion_tokens", 65)),
            prompt_build_ms=timer.timings["prompt_build_ms"],
            inference_ms=timer.timings["inference_ms"],
            is_synthetic_stub=False,
        )


class VLLMStudentClient(LLMClientProtocol):
    """Live HTTP client for the vLLM OpenAI-compatible server with guided_json schema enforcement."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        served_model_name: str | None = None,
        enforce_guided_json: bool = True,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._base_url = (
            base_url or os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
        ).rstrip("/")
        self._api_key = api_key or os.environ.get("VLLM_API_KEY", "EMPTY")
        self._model_name = served_model_name or os.environ.get(
            "VLLM_SERVED_MODEL_NAME", "qwen2.5-1.5b-triage-awq"
        )
        self._enforce_guided_json = enforce_guided_json
        self._timeout = timeout_seconds

    @property
    def model_id(self) -> str:
        return self._model_name

    @property
    def is_synthetic_stub(self) -> bool:
        return False

    def generate_triage(self, ticket: TicketInput) -> GenerationResponse:
        timer = StepTimer()
        with timer.measure("prompt_build_ms"):
            messages = build_prompt_messages(ticket, mode="distilled")
            payload: dict[str, object] = {
                "model": self._model_name,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 220,
            }
            if self._enforce_guided_json:
                payload["guided_json"] = get_guided_json_schema()

        with timer.measure("inference_ms"):
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                body = resp.json()

        choice = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return GenerationResponse(
            model_id=self._model_name,
            raw_text=choice,
            prompt_tokens=int(usage.get("prompt_tokens", 125)),
            completion_tokens=int(usage.get("completion_tokens", 60)),
            prompt_build_ms=timer.timings["prompt_build_ms"],
            inference_ms=timer.timings["inference_ms"],
            is_synthetic_stub=False,
        )


def get_model_client(profile: str = "student-lora-filtered-stub") -> LLMClientProtocol:
    """Resolve an LLMClientProtocol implementation from a profile name or environment mode."""
    if profile in DeterministicOfflineLLMStub.SUPPORTED_PROFILES:
        return DeterministicOfflineLLMStub(profile=profile)
    if profile == "live-teacher":
        return OpenAICompatibleTeacherClient()
    if profile == "live-vllm-student":
        return VLLMStudentClient()
    return DeterministicOfflineLLMStub(profile="student-lora-filtered-stub")
