"""Compatibility alias for pystamps.phase.sbas."""
import sys as _sys
if __name__ == "__main__":
    import runpy as _runpy
    _runpy.run_module('pystamps.phase.sbas', run_name="__main__")
else:
    from pystamps.phase import sbas as _impl
    _sys.modules[__name__] = _impl
