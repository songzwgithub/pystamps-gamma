"""Compatibility alias for pystamps.corrections.atmosphere.gacos."""
import sys as _sys
from pystamps.corrections.atmosphere import gacos as _impl
_sys.modules[__name__] = _impl
