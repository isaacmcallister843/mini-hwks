"""Estimator conventions, borrowed from scikit-learn.

Every model and transformer in minihawks follows the same rules, so pieces can
be swapped without reading their source:

1. ``__init__`` only stores its keyword arguments, unchanged, as attributes of
   the same name. No data, no validation, no computation.
2. ``fit(...)`` learns from data, sets learned attributes whose names end in an
   underscore (``mu_``, ``alpha_``), and returns ``self``.
3. Anything learned is read only after ``fit``; :func:`check_is_fitted`
   raises :class:`NotFittedError` otherwise.
4. ``get_params`` / ``set_params`` / ``clone`` work from the ``__init__``
   signature, which is what lets a study take "a fresh copy of this model"
   and fit it on each training window.

This is a tiny re-implementation so the core package does not depend on
scikit-learn; the behaviour matches ``sklearn.base.BaseEstimator`` for the
parts used here.
"""
from __future__ import annotations

import copy
import inspect

__all__ = ["BaseEstimator", "TransformerMixin", "NotFittedError", "check_is_fitted", "clone"]


class NotFittedError(RuntimeError):
    """Raised when a learned attribute is used before ``fit``."""


class BaseEstimator:
    @classmethod
    def _param_names(cls):
        sig = inspect.signature(cls.__init__)
        return sorted(p.name for p in sig.parameters.values()
                      if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD))

    def get_params(self, deep: bool = True) -> dict:
        out = {}
        for name in self._param_names():
            value = getattr(self, name)
            out[name] = value
            if deep and isinstance(value, BaseEstimator):
                out.update({f"{name}__{k}": v for k, v in value.get_params().items()})
        return out

    def set_params(self, **params):
        valid = set(self._param_names())
        nested = {}
        for key, value in params.items():
            name, _, sub = key.partition("__")
            if name not in valid:
                raise ValueError(f"{type(self).__name__} has no parameter {name!r}")
            if sub:
                nested.setdefault(name, {})[sub] = value
            else:
                setattr(self, name, value)
        for name, sub_params in nested.items():
            getattr(self, name).set_params(**sub_params)
        return self

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params(deep=False).items())
        return f"{type(self).__name__}({args})"


class TransformerMixin:
    """Adds ``fit_transform`` to classes that define ``fit`` and ``transform``."""

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y, **fit_params).transform(X)


def clone(estimator: BaseEstimator) -> BaseEstimator:
    """A new, unfitted estimator with the same parameters (deep-copied)."""
    params = {k: copy.deepcopy(v) for k, v in estimator.get_params(deep=False).items()}
    return type(estimator)(**params)


def check_is_fitted(estimator, attributes=None):
    attrs = attributes or [a for a in vars(estimator) if a.endswith("_") and not a.startswith("_")]
    if not attrs or any(getattr(estimator, a, None) is None for a in attrs):
        raise NotFittedError(f"{type(estimator).__name__} is not fitted yet; call fit first.")
