from dataclasses import dataclass, fields


def nonnegative(value: int, name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


@dataclass(frozen=True)
class TokenBudget:
    window: int
    system: int = 0
    query: int = 0
    history: int = 0
    tools: int = 0
    output: int = 0
    safety: int = 0

    def __post_init__(self):
        for field in fields(self):
            nonnegative(getattr(self, field.name), field.name)
        if self.window == 0 or self.available < 0:
            raise ValueError("Invalid window or excessive reservations")

    @property
    def available(self) -> int:
        return self.window - sum((self.system, self.query, self.history,
                                  self.tools, self.output, self.safety))
