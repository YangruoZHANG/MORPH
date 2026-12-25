"""Portable AMCP-Root finder package."""

from .amcp_api import find_roots, find_roots_batch, validate_h5ad

__all__ = ["find_roots", "find_roots_batch", "validate_h5ad"]
__version__ = "2.0.0"
