"""Compatibility alias for pystamps.io.gamma.discovery."""
import sys as _sys
from pystamps.io.gamma import discovery as _impl
_sys.modules[__name__] = _impl
