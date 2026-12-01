"""The publication pipeline uses the frozen v0.9.5 quality policy."""


def snapshot(value, job):
    if value:
        raise ValueError("This edition uses the published quality filter.")


def evaluate(settings, metrics, context, accepted, reasons):
    if settings.get("quality_extension"):
        raise ValueError("This job used a custom quality filter. Open its saved results or use its original software.")
    return accepted, reasons
