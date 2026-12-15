"""Compatibility alias for pystamps.workflows.stamps."""
import sys as _sys
from pystamps.workflows import stamps as _impl
_sys.modules[__name__] = _impl
