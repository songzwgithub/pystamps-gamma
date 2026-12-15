"""Compatibility alias for pystamps.compat.stamps."""
import sys as _sys
from pystamps.compat import stamps as _impl
_sys.modules[__name__] = _impl
