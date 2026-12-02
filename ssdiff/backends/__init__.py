"""Backends sub-package for SSD fitting algorithms.

Contains three fitting backends (``pls``, ``pca_sweep``, ``group``), the
formula helpers of ``fit_regression`` (``regression``) and shared math
helpers (``_sweep_math``).  The three fitting backends are imported on
demand by :class:`~ssdiff.ssd.SSD` to keep startup time low.
"""
