"""Compatibility alias for pystamps.scatterers.merge."""
import sys as _sys
from pystamps.scatterers import merge as _impl
_sys.modules[__name__] = _impl
