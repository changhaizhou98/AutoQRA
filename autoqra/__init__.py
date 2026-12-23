"""AutoQRA. Public interfaces for search and evaluation."""

from .autoqra_runner import AutoQRA
from .core.config import AutoQRAConfig, ConfigEncoding
from .core.importance import Importance
from .core.memory import MemoryModel
from .evaluation.proxy import ProxyEvaluator
from .evaluation.real_task import RealTaskEvaluator
from .search.phase2_evolution import PhaseIIEvolution
from .search.phase3_bo import PhaseIIIBO

__version__ = "2.0.0"
__all__ = [
    "AutoQRA",
    "AutoQRAConfig",
    "ConfigEncoding",
    "Importance",
    "MemoryModel",
    "PhaseIIEvolution",
    "PhaseIIIBO",
    "ProxyEvaluator",
    "RealTaskEvaluator",
]
