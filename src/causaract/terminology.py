"""Abstract terminology lookup protocols.

Implementations: SnomedLookup, UmlsLookup.
"""

from typing import Protocol

from pydantic import BaseModel


class TerminologyMatch(BaseModel):
    code: str
    preferred_term: str
    matched_term: str


class TerminologyLookup(Protocol):
    def search(self, term: str, *, max_results: int = 10) -> list[TerminologyMatch]: ...

    def close(self) -> None: ...


class HierarchicalTerminologyLookup(TerminologyLookup, Protocol):
    def are_hierarchically_related(self, cui_a: str, cui_b: str, *, max_hops: int = 2) -> bool: ...

    def hierarchy_distance(self, cui_a: str, cui_b: str, *, max_hops: int = 2) -> int | None: ...
