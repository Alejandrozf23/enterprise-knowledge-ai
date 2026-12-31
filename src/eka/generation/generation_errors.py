class GenerationError(RuntimeError):
    """Technical failure, never a semantic abstention."""

    def __init__(self, code, *, usage=None, stop_reason=None, request_id=None,
                 potential_input_tokens=0, potential_output_tokens=0,
                 provider_error_code=None, http_status=None, operation=None,
                 preflight_strategy=None):
        super().__init__(code)
        self.code = code
        self.usage = usage
        self.stop_reason = stop_reason
        self.request_id = request_id
        self.potential_input_tokens = potential_input_tokens
        self.potential_output_tokens = potential_output_tokens
        self.provider_error_code = provider_error_code
        self.http_status = http_status
        self.operation = operation
        self.preflight_strategy = preflight_strategy
