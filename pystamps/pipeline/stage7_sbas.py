"""Compatibility alias for pystamps.corrections.scla."""
import sys as _sys
if __name__ == "__main__":
    import runpy as _runpy
    _runpy.run_module('pystamps.corrections.scla', run_name="__main__")
else:
    from pystamps.corrections import scla as _impl
    _sys.modules[__name__] = _impl
