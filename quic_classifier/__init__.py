"""Reusable building blocks for QUIC domain-classification pipelines.

Modules under ``experiments`` and ``pipelines`` are intentionally thin
command-line workflows. Shared data contracts, preprocessing, splitting,
evaluation, models, training, and artifact I/O live in this package.
"""

from .constants import DEFENSES

__all__ = ('DEFENSES',)
