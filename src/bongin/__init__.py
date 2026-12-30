"""bongin: a sealed-data desk for analysis agents."""

from .desk import Desk, DeskError
from .stats import PlanError

__version__ = "0.1.0"
__all__ = ["Desk", "DeskError", "PlanError", "__version__"]
