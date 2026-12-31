from time import perf_counter


class StageTimer:
    def __init__(self, clock=perf_counter):
        self._clock = clock
        self._timings = {}

    def run(self, stage_name, operation, *args, **kwargs):
        if not isinstance(stage_name, str) or not stage_name.strip():
            raise ValueError('stage name must be nonempty')
        start = self._clock()
        try:
            return operation(*args, **kwargs)
        finally:
            elapsed = (self._clock() - start) * 1000
            self._timings[stage_name] = self._timings.get(stage_name, 0) + elapsed

    @property
    def timings(self):
        return dict(self._timings)
