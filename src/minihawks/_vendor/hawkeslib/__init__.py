"""Vendored subset of hawkeslib (Caner Turkmen, MIT licence, see LICENSE).

Only the pure-Python multivariate exponential Hawkes process is kept, as
modified in the original ``hawkeslib-master/`` folder of this project. The
Cython extensions are not needed by that code path, which is why the package
now installs on any platform (including Windows ARM) without a compiler.
"""
from .model.mv_exp import MultivariateExpHawkesProcess

__all__ = ["MultivariateExpHawkesProcess"]
