"""Compatibility alias for pystamps.corrections.orbit."""
import sys as _sys
from pystamps.corrections import orbit as _impl
_sys.modules[__name__] = _impl
