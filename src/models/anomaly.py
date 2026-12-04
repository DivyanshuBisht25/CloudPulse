def threshold(val_abs_err, k=3.0):
    """Limit taken from VALIDATION errors only: mean + k * std."""
    return float(val_abs_err.mean() + k * val_abs_err.std())


def flag(abs_err, thr):
    """Retrospective: needs the actual value, so it can only be used after the fact."""
    return abs_err > thr
