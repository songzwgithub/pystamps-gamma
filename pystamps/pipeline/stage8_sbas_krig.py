"""Compatibility alias for pystamps.corrections.atmosphere.kriging_workflow."""
import sys as _sys
if __name__ == "__main__":
    import runpy as _runpy
    _runpy.run_module('pystamps.corrections.atmosphere.kriging_workflow', run_name="__main__")
else:
    from pystamps.corrections.atmosphere import kriging_workflow as _impl
    _sys.modules[__name__] = _impl
