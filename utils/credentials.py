"""Read API credentials at runtime; never ship credentials in source."""
import os


def require_api_key(*environment_names, configured_key=None):
    """Use an explicit local configuration value or a nonempty environment value."""
    if configured_key and str(configured_key).strip():
        return str(configured_key).strip()
    for name in environment_names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    names = ", ".join(environment_names)
    raise ValueError("No API credential configured. Set one of: " + names)
