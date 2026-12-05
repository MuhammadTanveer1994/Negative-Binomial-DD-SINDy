"""Ontario Lyme disease: distributed-delay sparse identification (DD-SINDy) and a distributed-lag benchmark."""
from .settings import Settings
from .data import load_data

__all__ = ["Settings", "load_data"]
