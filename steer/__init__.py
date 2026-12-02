"""STEER: Selector-Tracked Eviction for Efficient Recall.

Trace-driven replay of KV-page replacement policies for sparse-attention KV offloading (Quest-style page selection),
plus the frozen evidence tables. The core package depends on NumPy only; GPU code lives in the optional ``steer.gpu``
subpackage (``pip install steer-kv[gpu]``) and is never imported by ``import steer``.

Public API::

    from steer import load_trace, simulate, pool_run, POLICIES, STEER_DEFAULT
"""
from .policies import POLICIES, STEER_DEFAULT
from .pool import FROZEN_P4, pool_run
from .simulate import COMPACT_EXACT, doc_counts, simulate
from .trace import COMPACT_FORMAT, load, load_compact, load_trace, save_compact, to_compact

__version__ = "0.1.0.dev0"
EVIDENCE_COMMIT = "e70636c9f8f6e35c1db47428eb003c5bc1ec88e0"

__all__ = ["POLICIES", "STEER_DEFAULT", "FROZEN_P4", "COMPACT_EXACT", "COMPACT_FORMAT", "EVIDENCE_COMMIT",
           "doc_counts", "load", "load_compact", "load_trace", "pool_run", "save_compact", "simulate",
           "to_compact"]
