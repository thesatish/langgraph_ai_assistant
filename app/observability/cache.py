"""LLM Completion and Semantic Response Cache with Redis and In-Memory Fallback."""

import hashlib
import json
from typing import Any, Dict, Optional
import redis

from app.config.settings import get_settings
from app.core.logging import logger
from app.observability.schemas import CacheMetrics


class ResponseCache:
    """Caches deterministic LLM outputs using Redis with local in-memory fallback."""

    def __init__(self, redis_url: Optional[str] = None, default_ttl: int = 3600) -> None:
        settings = get_settings()
        self.redis_url = redis_url or settings.REDIS_URL
        self.default_ttl = default_ttl
        self._redis_client: Optional[redis.Redis] = None
        self._is_redis_connected = False
        self._memory_cache: Dict[str, tuple[str, float]] = {}  # key -> (content, expiry_ts)
        self._hits: int = 0
        self._misses: int = 0
        self._init_redis()

    def _init_redis(self) -> None:
        try:
            client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            client.ping()
            self._redis_client = client
            self._is_redis_connected = True
            logger.info(f"ResponseCache connected to Redis at {self.redis_url}")
        except Exception as e:
            logger.warning(
                f"ResponseCache Redis unavailable ({e}). Using local in-memory completion cache."
            )
            self._redis_client = None
            self._is_redis_connected = False

    @staticmethod
    def generate_cache_key(model: str, temperature: float, prompt: Any) -> str:
        """Create a deterministic SHA-256 hash key from query inputs."""
        serialized = json.dumps(str(prompt), sort_keys=True)
        raw_key = f"{model.strip().lower()}:{temperature:.2f}:{serialized}"
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        return f"llm_cache:{digest}"

    def get(self, model: str, temperature: float, prompt: Any) -> Optional[str]:
        """Lookup cached response. Returns None on cache miss or expiration."""
        # High temperatures indicate non-deterministic intent, bypass cache
        if temperature > 0.7:
            self._misses += 1
            return None

        key = self.generate_cache_key(model, temperature, prompt)

        # 1. Try Redis
        if self._is_redis_connected and self._redis_client:
            try:
                cached = self._redis_client.get(key)
                if cached is not None:
                    self._hits += 1
                    logger.debug(f"[Cache HIT] Redis key={key[:18]}...")
                    return cached
            except Exception as e:
                logger.warning(f"Redis cache lookup error: {e}")

        # 2. Try In-Memory Fallback
        import time
        if key in self._memory_cache:
            content, expiry = self._memory_cache[key]
            if time.time() < expiry:
                self._hits += 1
                logger.debug(f"[Cache HIT] Memory key={key[:18]}...")
                return content
            else:
                self._memory_cache.pop(key, None)

        self._misses += 1
        return None

    def set(
        self,
        model: str,
        temperature: float,
        prompt: Any,
        response_text: str,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """Cache an LLM response string."""
        if temperature > 0.7 or not response_text.strip():
            return False

        key = self.generate_cache_key(model, temperature, prompt)
        ttl = ttl_seconds or self.default_ttl

        # 1. Store in Redis
        if self._is_redis_connected and self._redis_client:
            try:
                self._redis_client.set(key, response_text, ex=ttl)
                return True
            except Exception as e:
                logger.warning(f"Redis cache write error: {e}")

        # 2. Store in Memory
        import time
        self._memory_cache[key] = (response_text, time.time() + ttl)
        return True

    def get_metrics(self) -> CacheMetrics:
        """Calculate and return cache hit/miss observability metrics."""
        total = self._hits + self._misses
        hit_ratio = round(self._hits / total, 3) if total > 0 else 0.0

        cached_entries = 0
        if self._is_redis_connected and self._redis_client:
            try:
                keys = self._redis_client.keys("llm_cache:*")
                cached_entries = len(keys)
            except Exception:
                cached_entries = len(self._memory_cache)
        else:
            cached_entries = len(self._memory_cache)

        return CacheMetrics(
            hits=self._hits,
            misses=self._misses,
            hit_ratio=hit_ratio,
            total_cached_entries=cached_entries,
        )

    def clear(self) -> None:
        """Clear all cached responses and reset metrics."""
        self._hits = 0
        self._misses = 0
        self._memory_cache.clear()
        if self._is_redis_connected and self._redis_client:
            try:
                keys = self._redis_client.keys("llm_cache:*")
                if keys:
                    self._redis_client.delete(*keys)
            except Exception:
                pass

