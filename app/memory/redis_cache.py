"""Redis-backed session cache for conversation metadata and fast state caching."""

import json
from typing import Any, Dict, List, Optional
import redis

from app.config.settings import get_settings
from app.core.logging import logger
from app.memory.schemas import SessionMetadata


class RedisSessionCache:
    """Manages ephemeral conversation session metadata and state caching with graceful fallback."""

    def __init__(self, redis_url: Optional[str] = None) -> None:
        settings = get_settings()
        self.redis_url = redis_url or settings.REDIS_URL
        self._client: Optional[redis.Redis] = None
        self._fallback_cache: Dict[str, str] = {}
        self._is_connected = False
        self._connect()

    def _connect(self) -> None:
        """Establish Redis connection with connection pooling and error handling."""
        try:
            client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
            client.ping()
            self._client = client
            self._is_connected = True
            logger.info(f"Connected to Redis session cache at {self.redis_url}")
        except Exception as e:
            logger.warning(
                f"Redis unavailable ({e}). Falling back to local in-memory session cache."
            )
            self._client = None
            self._is_connected = False

    @property
    def is_connected(self) -> bool:
        """Check if connected to live Redis server."""
        return self._is_connected

    def set_session_metadata(
        self,
        session: SessionMetadata,
        ttl_seconds: int = 86400,
    ) -> bool:
        """Store or update session metadata with TTL."""
        key = f"session:meta:{session.conversation_id}"
        user_key = f"user:sessions:{session.user_id}"
        payload = session.model_dump_json()

        try:
            if self._is_connected and self._client:
                pipeline = self._client.pipeline()
                pipeline.set(key, payload, ex=ttl_seconds)
                pipeline.sadd(user_key, session.conversation_id)
                pipeline.expire(user_key, ttl_seconds)
                pipeline.execute()
                return True
            else:
                self._fallback_cache[key] = payload
                user_sessions_raw = self._fallback_cache.get(user_key, "[]")
                user_sessions = json.loads(user_sessions_raw)
                if session.conversation_id not in user_sessions:
                    user_sessions.append(session.conversation_id)
                self._fallback_cache[user_key] = json.dumps(user_sessions)
                return True
        except Exception as e:
            logger.error(f"Failed to cache session metadata: {e}")
            return False

    def get_session_metadata(self, conversation_id: str) -> Optional[SessionMetadata]:
        """Retrieve session metadata for a conversation thread."""
        key = f"session:meta:{conversation_id}"
        try:
            if self._is_connected and self._client:
                data = self._client.get(key)
            else:
                data = self._fallback_cache.get(key)

            if data:
                return SessionMetadata.model_validate_json(data)
            return None
        except Exception as e:
            logger.error(f"Failed to get session metadata for {conversation_id}: {e}")
            return None

    def list_user_sessions(self, user_id: str) -> List[SessionMetadata]:
        """List all active conversation sessions belonging to a specific user (tenant isolation)."""
        user_key = f"user:sessions:{user_id}"
        sessions: List[SessionMetadata] = []

        try:
            if self._is_connected and self._client:
                conv_ids = self._client.smembers(user_key)
            else:
                raw = self._fallback_cache.get(user_key, "[]")
                conv_ids = set(json.loads(raw))

            for conv_id in conv_ids:
                meta = self.get_session_metadata(conv_id)
                if meta and meta.user_id == user_id:
                    sessions.append(meta)

            sessions.sort(key=lambda s: s.updated_at, reverse=True)
            return sessions
        except Exception as e:
            logger.error(f"Failed to list user sessions for {user_id}: {e}")
            return []

    def delete_session(self, user_id: str, conversation_id: str) -> bool:
        """Delete session metadata and remove from user session index."""
        key = f"session:meta:{conversation_id}"
        user_key = f"user:sessions:{user_id}"

        try:
            if self._is_connected and self._client:
                pipeline = self._client.pipeline()
                pipeline.delete(key)
                pipeline.srem(user_key, conversation_id)
                pipeline.execute()
            else:
                self._fallback_cache.pop(key, None)
                raw = self._fallback_cache.get(user_key, "[]")
                user_sessions = json.loads(raw)
                if conversation_id in user_sessions:
                    user_sessions.remove(conversation_id)
                self._fallback_cache[user_key] = json.dumps(user_sessions)
            return True
        except Exception as e:
            logger.error(f"Failed to delete session {conversation_id}: {e}")
            return False

    def cache_state(self, conversation_id: str, state_data: Dict[str, Any], ttl_seconds: int = 3600) -> bool:
        """Cache ephemeral state dictionary in Redis."""
        key = f"session:state:{conversation_id}"
        try:
            payload = json.dumps(state_data, default=str)
            if self._is_connected and self._client:
                self._client.set(key, payload, ex=ttl_seconds)
            else:
                self._fallback_cache[key] = payload
            return True
        except Exception as e:
            logger.error(f"Failed to cache state for {conversation_id}: {e}")
            return False

    def get_cached_state(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached state dictionary."""
        key = f"session:state:{conversation_id}"
        try:
            if self._is_connected and self._client:
                data = self._client.get(key)
            else:
                data = self._fallback_cache.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            logger.error(f"Failed to retrieve cached state for {conversation_id}: {e}")
            return None

    def invalidate_state(self, conversation_id: str) -> bool:
        """Invalidate cached state for a conversation."""
        key = f"session:state:{conversation_id}"
        try:
            if self._is_connected and self._client:
                self._client.delete(key)
            else:
                self._fallback_cache.pop(key, None)
            return True
        except Exception as e:
            logger.error(f"Failed to invalidate state for {conversation_id}: {e}")
            return False


_default_redis_cache: Optional[RedisSessionCache] = None


def get_redis_cache() -> RedisSessionCache:
    """Retrieve singleton Redis session cache."""
    global _default_redis_cache
    if _default_redis_cache is None:
        _default_redis_cache = RedisSessionCache()
    return _default_redis_cache
