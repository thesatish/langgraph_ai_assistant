"""Sliding Window Rate Limiter supporting Redis and In-Memory Fallback."""

import time
from typing import Dict, List, Optional
import redis

from app.config.settings import get_settings
from app.core.exceptions import RateLimitExceededError
from app.core.logging import logger
from app.observability.schemas import RateLimitStatus


class RateLimiter:
    """Enforces request rate limits per client using a sliding window algorithm."""

    def __init__(self, redis_url: Optional[str] = None) -> None:
        settings = get_settings()
        self.redis_url = redis_url or settings.REDIS_URL
        self._redis_client: Optional[redis.Redis] = None
        self._is_redis_connected = False
        # In-memory sliding window fallback: client_id -> list of timestamps
        self._memory_store: Dict[str, List[float]] = {}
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
            logger.info(f"RateLimiter connected to Redis at {self.redis_url}")
        except Exception as e:
            logger.warning(
                f"RateLimiter Redis unavailable ({e}). Using local in-memory sliding window."
            )
            self._redis_client = None
            self._is_redis_connected = False

    def check_rate_limit(
        self,
        client_id: str,
        limit: int = 60,
        window_seconds: int = 60,
    ) -> RateLimitStatus:
        """Evaluate if the client is within their rate limit without raising an exception."""
        now = time.time()
        window_start = now - window_seconds

        # 1. Redis Sliding Window implementation using Sorted Set
        if self._is_redis_connected and self._redis_client:
            key = f"ratelimit:{client_id}"
            try:
                pipeline = self._redis_client.pipeline()
                # Remove timestamps older than current window
                pipeline.zremrangebyscore(key, 0, window_start)
                # Count current requests in window
                pipeline.zcard(key)
                # Add current request timestamp
                pipeline.zadd(key, {str(now): now})
                # Set TTL on key
                pipeline.expire(key, window_seconds + 5)
                results = pipeline.execute()

                current_count = results[1]
                allowed = current_count < limit
                remaining = max(0, limit - (current_count + 1)) if allowed else 0
                reset_in = round(window_seconds - (now - window_start), 1)

                return RateLimitStatus(
                    allowed=allowed,
                    remaining_requests=remaining,
                    reset_in_seconds=max(0.1, reset_in),
                    client_id=client_id,
                    limit=limit,
                )
            except Exception as e:
                logger.warning(f"Redis rate limit failed, using in-memory fallback: {e}")

        # 2. In-Memory Sliding Window Fallback
        timestamps = self._memory_store.get(client_id, [])
        # Evict timestamps outside the window
        valid_timestamps = [t for t in timestamps if t > window_start]

        if len(valid_timestamps) >= limit:
            oldest_in_window = valid_timestamps[0]
            reset_in = round(max(0.1, (oldest_in_window + window_seconds) - now), 1)
            self._memory_store[client_id] = valid_timestamps
            return RateLimitStatus(
                allowed=False,
                remaining_requests=0,
                reset_in_seconds=reset_in,
                client_id=client_id,
                limit=limit,
            )

        # Allow request and append timestamp
        valid_timestamps.append(now)
        self._memory_store[client_id] = valid_timestamps
        remaining = max(0, limit - len(valid_timestamps))
        return RateLimitStatus(
            allowed=True,
            remaining_requests=remaining,
            reset_in_seconds=float(window_seconds),
            client_id=client_id,
            limit=limit,
        )

    def enforce_rate_limit(
        self,
        client_id: str,
        limit: int = 60,
        window_seconds: int = 60,
    ) -> RateLimitStatus:
        """Check rate limit and raise RateLimitExceededError if limit is reached."""
        status = self.check_rate_limit(
            client_id=client_id, limit=limit, window_seconds=window_seconds
        )
        if not status.allowed:
            logger.warning(
                f"Rate limit exceeded for client '{client_id}': limit={limit}/{window_seconds}s, "
                f"reset_in={status.reset_in_seconds}s"
            )
            raise RateLimitExceededError(
                message=f"Rate limit of {limit} requests per {window_seconds}s exceeded.",
                retry_after=status.reset_in_seconds,
                details={
                    "client_id": client_id,
                    "limit": limit,
                    "reset_in_seconds": status.reset_in_seconds,
                },
            )
        return status

    def reset(self, client_id: Optional[str] = None) -> None:
        """Reset rate limits for a specific client or all clients."""
        if client_id:
            self._memory_store.pop(client_id, None)
            if self._is_redis_connected and self._redis_client:
                try:
                    self._redis_client.delete(f"ratelimit:{client_id}")
                except Exception:
                    pass
        else:
            self._memory_store.clear()
            if self._is_redis_connected and self._redis_client:
                try:
                    keys = self._redis_client.keys("ratelimit:*")
                    if keys:
                        self._redis_client.delete(*keys)
                except Exception:
                    pass

