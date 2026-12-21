"""DejaRAG: permission- and version-safe reuse of retrieval results.

Wrap your existing search function and reuse only the results that are provably still valid:

    from dejarag import CallbackPolicy, ExternalRetriever, IncrementalSearch

    search = ExternalRetriever("docs", my_search, data_version="index-v1")
    inc = IncrementalSearch([search], CallbackPolicy(can_read=my_acl_check), store="cache.sqlite3")
    r = inc.search_sync(["aws disaster recovery"], principal="alice", scope="docs")
"""

from dejarag.evidence.access import (
    AccessControl,
    AccessDenied,
    AccessPolicy,
    CallbackPolicy,
    PolicyUnavailable,
)
from dejarag.evidence.models import Evidence
from dejarag.evidence.store import DeterminismViolation, EvidenceStore
from dejarag.incremental import IncrementalSearch, SearchResult
from dejarag.operators.external import (
    ExternalRetriever,
    Hit,
    RetrieverContractError,
    SearchRequest,
)

__version__ = "0.5.0"

__all__ = [
    "AccessControl",
    "AccessDenied",
    "AccessPolicy",
    "CallbackPolicy",
    "DeterminismViolation",
    "Evidence",
    "EvidenceStore",
    "ExternalRetriever",
    "Hit",
    "IncrementalSearch",
    "PolicyUnavailable",
    "RetrieverContractError",
    "SearchRequest",
    "SearchResult",
    "__version__",
]
