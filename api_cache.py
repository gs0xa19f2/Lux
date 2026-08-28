import time
from collections import OrderedDict


class TTLCache:
    """Универсальный кэш с Time-To-Live и защитой от переполнения памяти."""

    def __init__(self, max_size: int = 1000):
        self._max_size = max_size
        self._cache = OrderedDict()  # key -> (data, expire_at)

    def get(self, key: str):
        """Возвращает значение из кэша, если срок жизни не истек."""
        if key in self._cache:
            data, expire_at = self._cache[key]
            if time.time() < expire_at:
                self._cache.move_to_end(key)
                return data
            else:
                del self._cache[key]
        return None

    def set(self, key: str, data, ttl_seconds: int):
        """Сохраняет значение с TTL и вытесняет устаревшие записи при переполнении."""
        if len(self._cache) >= self._max_size:
            self._evict_expired()
            if len(self._cache) >= self._max_size:
                self._cache.popitem(last=False)

        expire_at = time.time() + ttl_seconds
        self._cache[key] = (data, expire_at)
        self._cache.move_to_end(key)

    def _evict_expired(self):
        """Очищает записи с истекшим сроком жизни."""
        now = time.time()
        expired_keys = [k for k, (_, exp) in self._cache.items() if now >= exp]
        for k in expired_keys:
            del self._cache[k]

    def clear(self):
        """Очищает весь кэш."""
        self._cache.clear()


API_CACHE = TTLCache(max_size=1000)
