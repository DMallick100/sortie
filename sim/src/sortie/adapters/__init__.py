"""Vendor-neutral adapters: each external system plugs in behind one interface."""

from sortie.adapters.base import Adapter
from sortie.adapters.log_adapter import LogAdapter

__all__ = ["Adapter", "LogAdapter"]
