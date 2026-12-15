"""Compatibility alias for pystamps.io.gamma.binary."""
import sys as _sys
from pystamps.io.gamma import binary as _impl
_sys.modules[__name__] = _impl
