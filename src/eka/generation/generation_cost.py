from dataclasses import dataclass
from decimal import Decimal

from eka.generation.generation_models import TokenUsage


@dataclass(frozen=True, slots=True)
class TokenPricing:
    input_per_million: Decimal
    output_per_million: Decimal

    def __post_init__(self):
        for price in (self.input_per_million, self.output_per_million):
            if not isinstance(price, Decimal):
                raise TypeError('Price must be Decimal')
            if not price.is_finite() or price < 0:
                raise ValueError('Invalid price')

    def estimate(self, usage: TokenUsage) -> Decimal:
        return (usage.input_tokens * self.input_per_million +
                usage.output_tokens * self.output_per_million) / Decimal(1_000_000)
