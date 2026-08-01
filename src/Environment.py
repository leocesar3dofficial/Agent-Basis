from typing import Iterator, Iterable, Optional


class Environment:
    def __init__(self, temperatures: Iterable[int]):
        self.temperatures: Iterator[int] = iter(temperatures)

    def observe(self) -> Optional[dict]:
        try:
            return {"temperature": next(self.temperatures)}
        except StopIteration:
            return None