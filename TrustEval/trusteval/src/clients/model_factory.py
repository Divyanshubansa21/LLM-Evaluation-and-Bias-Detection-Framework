"""Model client abstraction layer.

Provides a uniform async interface (`BaseModelClient`) over multiple LLM
providers, plus connection pooling, retry with exponential backoff, and a
token-bucket rate limiter shared per-provider.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import aiohttp
from loguru import logger

from src.config.settings import RateLimitConfig, Settings


# --------------------------------------------------------------------------- #
# Rate limiting
# --------------------------------------------------------------------------- #
class TokenBucket:
    """Simple async token-bucket rate limiter.

    Args:
        rate_per_minute: Number of tokens replenished per 60 seconds.
        burst_size: Maximum number of tokens the bucket can hold.
    """

    def __init__(self, rate_per_minute: int, burst_size: Optional[int] = None) -> None:
        self.rate_per_second = rate_per_minute / 60.0
        self.capacity = burst_size or rate_per_minute
        self._tokens = float(self.capacity)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int = 1) -> None:
        """Block until `tokens` are available, then consume them."""
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_second)
                self._last_refill = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                deficit = tokens - self._tokens
                wait_time = deficit / self.rate_per_second
            await asyncio.sleep(wait_time)


@dataclass
class TokenUsage:
    """Tracks cumulative token usage for a client instance."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_requests: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class GenerationResult:
    """Standardized response object returned by every client."""

    text: str
    model: str
    prompt: str
    logprobs: Optional[list[float]] = field(default=None)
    raw_response: Optional[dict[str, Any]] = None
    latency_seconds: float = 0.0
    cached: bool = False


# --------------------------------------------------------------------------- #
# Base client
# --------------------------------------------------------------------------- #
class BaseModelClient(ABC):
    """Abstract base class every provider-specific client must implement."""

    provider_name: str = "base"

    def __init__(self, config: Settings, model_name: str) -> None:
        self.config = config
        self.model_name = model_name
        self.usage = TokenUsage()
        self._cache: dict[str, GenerationResult] = {}
        rl_cfg: RateLimitConfig = config.rate_limits.get(
            self.provider_name, RateLimitConfig(requests_per_minute=60, max_concurrent=10)
        )
        self._bucket = TokenBucket(rl_cfg.requests_per_minute, rl_cfg.burst_size)
        self._semaphore = asyncio.Semaphore(rl_cfg.max_concurrent)
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self) -> "BaseModelClient":
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout_seconds)
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._session:
            await self._session.close()

    @staticmethod
    def _cache_key(prompt: str, **kwargs: Any) -> str:
        blob = prompt + str(sorted(kwargs.items()))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get_token_usage(self) -> TokenUsage:
        """Return cumulative token usage for this client instance."""
        return self.usage

    async def generate_async(self, prompt: str, use_cache: bool = True, **kwargs: Any) -> GenerationResult:
        """Generate a completion with caching, rate limiting, and retries.

        Args:
            prompt: Input prompt text.
            use_cache: Whether to return a cached identical response if present.
            **kwargs: Provider-specific generation parameters (temperature, etc).

        Returns:
            GenerationResult with the model's output and metadata.
        """
        key = self._cache_key(prompt, **kwargs)
        if use_cache and key in self._cache:
            cached = self._cache[key]
            cached.cached = True
            return cached

        await self._bucket.acquire()
        async with self._semaphore:
            result = await self._retry_with_backoff(prompt, **kwargs)

        self.usage.total_requests += 1
        if use_cache:
            self._cache[key] = result
        return result

    async def _retry_with_backoff(self, prompt: str, **kwargs: Any) -> GenerationResult:
        """Call `_call_api` with exponential backoff retry on failure."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.config.retry_max_attempts):
            try:
                start = time.monotonic()
                result = await self._call_api(prompt, **kwargs)
                result.latency_seconds = time.monotonic() - start
                return result
            except Exception as exc:  # noqa: BLE001 - broad by design, retried
                last_exc = exc
                delay = self.config.retry_base_delay_seconds * (2**attempt)
                logger.warning(
                    "generation_retry",
                    provider=self.provider_name,
                    model=self.model_name,
                    attempt=attempt + 1,
                    error=str(exc),
                    delay=delay,
                )
                await asyncio.sleep(delay)
        raise RuntimeError(
            f"[{self.provider_name}/{self.model_name}] generation failed after "
            f"{self.config.retry_max_attempts} attempts: {last_exc}"
        )

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        """Synchronous convenience wrapper around `generate_async`."""
        return asyncio.run(self._sync_generate(prompt, **kwargs))

    async def _sync_generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        async with self:
            return await self.generate_async(prompt, **kwargs)

    async def batch_generate(
        self, prompts: list[str], max_concurrent: int = 50, **kwargs: Any
    ) -> list[GenerationResult]:
        """Generate completions for many prompts concurrently.

        Args:
            prompts: List of prompt strings.
            max_concurrent: Upper bound on simultaneous in-flight requests.
            **kwargs: Forwarded to `generate_async`.

        Returns:
            List of GenerationResult, in the same order as `prompts`.
        """
        sem = asyncio.Semaphore(max_concurrent)

        async def _bound(p: str) -> GenerationResult:
            async with sem:
                return await self.generate_async(p, **kwargs)

        return await asyncio.gather(*(_bound(p) for p in prompts))

    @abstractmethod
    async def _call_api(self, prompt: str, **kwargs: Any) -> GenerationResult:
        """Provider-specific API call. Must be implemented by subclasses."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Provider implementations
# --------------------------------------------------------------------------- #
class OpenAIClient(BaseModelClient):
    """Client for OpenAI chat completion models (gpt-4o, gpt-4, etc)."""

    provider_name = "openai"
    BASE_URL = "https://api.openai.com/v1/chat/completions"

    async def _call_api(self, prompt: str, **kwargs: Any) -> GenerationResult:
        if not self.config.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        headers = {"Authorization": f"Bearer {self.config.openai_api_key}"}
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 1024),
            "logprobs": kwargs.get("return_logprobs", False),
        }
        assert self._session is not None, "Client must be used as an async context manager"
        async with self._session.post(self.BASE_URL, headers=headers, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"OpenAI API error {resp.status}: {text}")
            data = await resp.json()

        choice = data["choices"][0]
        text = choice["message"]["content"]
        usage = data.get("usage", {})
        self.usage.prompt_tokens += usage.get("prompt_tokens", 0)
        self.usage.completion_tokens += usage.get("completion_tokens", 0)
        logprobs = None
        if choice.get("logprobs"):
            logprobs = [t.get("logprob", 0.0) for t in choice["logprobs"].get("content", [])]
        return GenerationResult(text=text, model=self.model_name, prompt=prompt, logprobs=logprobs, raw_response=data)


class AnthropicClient(BaseModelClient):
    """Client for Anthropic Claude models."""

    provider_name = "anthropic"
    BASE_URL = "https://api.anthropic.com/v1/messages"

    async def _call_api(self, prompt: str, **kwargs: Any) -> GenerationResult:
        if not self.config.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured")
        headers = {
            "x-api-key": self.config.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "max_tokens": kwargs.get("max_tokens", 1024),
            "temperature": kwargs.get("temperature", 0.7),
            "messages": [{"role": "user", "content": prompt}],
        }
        assert self._session is not None, "Client must be used as an async context manager"
        async with self._session.post(self.BASE_URL, headers=headers, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"Anthropic API error {resp.status}: {text}")
            data = await resp.json()

        text = "".join(block.get("text", "") for block in data.get("content", []))
        usage = data.get("usage", {})
        self.usage.prompt_tokens += usage.get("input_tokens", 0)
        self.usage.completion_tokens += usage.get("output_tokens", 0)
        return GenerationResult(text=text, model=self.model_name, prompt=prompt, raw_response=data)


class HuggingFaceClient(BaseModelClient):
    """Client for models served via the HuggingFace Inference API."""

    provider_name = "huggingface"
    BASE_URL = "https://api-inference.huggingface.co/models"

    async def _call_api(self, prompt: str, **kwargs: Any) -> GenerationResult:
        if not self.config.huggingface_api_key:
            raise RuntimeError("HUGGINGFACE_API_KEY is not configured")
        headers = {"Authorization": f"Bearer {self.config.huggingface_api_key}"}
        payload = {
            "inputs": prompt,
            "parameters": {
                "temperature": kwargs.get("temperature", 0.7),
                "max_new_tokens": kwargs.get("max_tokens", 512),
                "return_full_text": False,
            },
        }
        url = f"{self.BASE_URL}/{self.model_name}"
        assert self._session is not None, "Client must be used as an async context manager"
        async with self._session.post(url, headers=headers, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"HuggingFace API error {resp.status}: {text}")
            data = await resp.json()

        text = data[0].get("generated_text", "") if isinstance(data, list) else str(data)
        return GenerationResult(text=text, model=self.model_name, prompt=prompt, raw_response={"raw": data})


class LocalVLLMClient(BaseModelClient):
    """Client for a locally hosted model served via a vLLM OpenAI-compatible endpoint."""

    provider_name = "local"

    def __init__(self, config: Settings, model_name: str, base_url: str = "http://localhost:8000/v1") -> None:
        super().__init__(config, model_name)
        self.base_url = base_url.rstrip("/")

    async def _call_api(self, prompt: str, **kwargs: Any) -> GenerationResult:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 1024),
        }
        assert self._session is not None, "Client must be used as an async context manager"
        url = f"{self.base_url}/chat/completions"
        async with self._session.post(url, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"Local vLLM error {resp.status}: {text}")
            data = await resp.json()

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        self.usage.prompt_tokens += usage.get("prompt_tokens", 0)
        self.usage.completion_tokens += usage.get("completion_tokens", 0)
        return GenerationResult(text=text, model=self.model_name, prompt=prompt, raw_response=data)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
_PROVIDER_REGISTRY: dict[str, type[BaseModelClient]] = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "huggingface": HuggingFaceClient,
    "local": LocalVLLMClient,
}


def create_client(provider: str, config: Settings, model_name: str, **kwargs: Any) -> BaseModelClient:
    """Factory function that instantiates the right client for a provider.

    Args:
        provider: One of "openai", "anthropic", "huggingface", "local".
        config: Global Settings instance (holds API keys / rate limits).
        model_name: Model identifier for that provider, e.g. "gpt-4o".
        **kwargs: Extra provider-specific constructor args (e.g. base_url for local).

    Returns:
        An instantiated BaseModelClient subclass.

    Raises:
        ValueError: If the provider is not recognized.
    """
    provider = provider.lower()
    if provider not in _PROVIDER_REGISTRY:
        raise ValueError(f"Unknown provider '{provider}'. Available: {list(_PROVIDER_REGISTRY)}")
    return _PROVIDER_REGISTRY[provider](config, model_name, **kwargs)
