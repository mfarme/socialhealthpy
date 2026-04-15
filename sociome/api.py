"""Census API key management."""

import os

_CENSUS_KEY: str | None = None


def set_census_key(key: str) -> None:
    """Store Census API key for the session."""
    global _CENSUS_KEY
    _CENSUS_KEY = key


def get_census_key() -> str | None:
    """Return stored key, falling back to CENSUS_API_KEY env var."""
    return _CENSUS_KEY or os.environ.get("CENSUS_API_KEY")
