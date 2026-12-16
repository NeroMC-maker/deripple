"""deripple: remove grids, ripples and moire left by AI image generation and editing."""

__version__ = "0.2.0"

from .periodic import PeriodicParams, analyze, remove_periodic  # noqa: E402
from .pipeline import PRESETS, Settings, clean  # noqa: E402

__all__ = ["PeriodicParams", "Settings", "PRESETS", "analyze", "clean", "remove_periodic"]
