from __future__ import annotations

from typing import Any, Iterable, Iterator, Optional


class Environment:
    """Simple stream-like environment that yields observations one by one."""

    def __init__(self, observations: Iterable[Any]):
        self._observation_stream: Iterator[Any] = iter(observations)

    def observe(self) -> Optional[dict[str, Any]]:
        try:
            return {"observation": next(self._observation_stream)}
        except StopIteration:
            return None
