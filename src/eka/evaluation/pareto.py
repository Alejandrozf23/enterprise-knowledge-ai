from math import isfinite


def pareto_frontier(configurations):
    seen = set()

    for configuration in configurations:
        configuration_id = configuration["id"]

        if not isinstance(configuration_id, str):
            raise TypeError("Configuration IDs must be strings")
        if configuration_id in seen:
            raise ValueError("Duplicate configuration ID")
        seen.add(configuration_id)

        quality = configuration["quality"]
        latency = configuration["latency_ms"]

        for name, value in (("quality", quality), ("latency_ms", latency)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric, not boolean")
            if isinstance(value, float) and not isfinite(value):
                raise ValueError(f"{name} must be finite")

        if not 0 <= quality <= 1:
            raise ValueError("quality must be between 0 and 1")
        if latency < 0:
            raise ValueError("latency_ms must be non-negative")

    frontier = []

    for current in configurations:
        dominated = False

        for other in configurations:
            if (
                other["quality"] >= current["quality"]
                and other["latency_ms"] <= current["latency_ms"]
                and (
                    other["quality"] > current["quality"]
                    or other["latency_ms"] < current["latency_ms"]
                )
            ):
                dominated = True
                break

        if not dominated:
            frontier.append(current.copy())

    return sorted(
        frontier,
        key=lambda configuration: (
            configuration["latency_ms"],
            configuration["id"],
        ),
    )