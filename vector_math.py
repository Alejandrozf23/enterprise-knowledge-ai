import math


def validate_vector(vector):
    if not isinstance(vector, (list, tuple)):
        raise TypeError('vector must be a list or tuple')
    if not vector:
        raise ValueError('vector must not be empty')
    result = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError('components must be int or float, not bool')
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError('component outside float range') from exc
        if not math.isfinite(value):
            raise ValueError('components must be finite')
        result.append(value)
    return tuple(result)


def _pair(a, b):
    a, b = validate_vector(a), validate_vector(b)
    if len(a) != len(b):
        raise ValueError('dimension mismatch')
    return a, b


def dot_product(a, b):
    a, b = _pair(a, b)
    products = [x*y for x, y in zip(a, b, strict=True)]
    if not all(math.isfinite(x) for x in products):
        raise ValueError('product outside float range')
    try:
        result = math.fsum(products)
    except OverflowError as exc:
        raise ValueError('sum outside float range') from exc
    if not math.isfinite(result):
        raise ValueError('nonfinite result')
    return result


def l2_norm(vector):
    result = math.hypot(*validate_vector(vector))
    if not math.isfinite(result):
        raise ValueError('norm outside float range')
    return result


def normalize_vector(vector):
    values = validate_vector(vector)
    scale = max(map(abs, values))
    if scale == 0:
        raise ValueError('zero vector')
    scaled = [x/scale for x in values]
    norm = math.hypot(*scaled)
    return [x/norm for x in scaled]


def cosine_similarity(a, b):
    a, b = _pair(a, b)
    return max(-1.0, min(1.0, dot_product(normalize_vector(a), normalize_vector(b))))
