def recommend(current, forecast, high=70, low=20):
    top = max(current, forecast)

    if top >= high:
        return "HIGH: review scaling out or up"

    if top < low:
        return "LOW: check whether the instance is oversized"

    return "NORMAL: no action"
