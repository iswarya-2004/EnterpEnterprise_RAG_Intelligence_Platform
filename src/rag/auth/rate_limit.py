"""Rate limiting (Phase 5.4, threats T5 brute force and T8 cost abuse).

Sliding window per key, in process memory. Correct for one API process; a deployment with
several processes or machines needs a shared store (e.g. Redis): Phase 9. Exceeding a limit
is a 429 with Retry-After.
"""

import math
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, status


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._clock = clock

    def check(self, key: str, limit: int, window_s: float = 60.0) -> None:
        """Record a hit for `key`, or raise 429 if `limit` hits already fell in the window."""
        now = self._clock()
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= now - window_s:
                hits.popleft()
            if len(hits) >= limit:
                retry = max(1, math.ceil(hits[0] + window_s - now))
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    "too many requests",
                    headers={"Retry-After": str(retry)},
                )
            hits.append(now)
            if len(self._hits) > 100_000:  # bound memory under key-spraying
                self._evict(now, window_s)

    def _evict(self, now: float, window_s: float) -> None:
        stale = [k for k, h in self._hits.items() if not h or h[-1] <= now - window_s]
        for k in stale:
            del self._hits[k]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()
