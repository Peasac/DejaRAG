"""Access policy: who may read which scope, and which sources are revoked within a scope.

Authorization lives here, outside any model. The policy is versioned per scope; that version
is part of every node signature, so any revocation (or restoration) in a scope makes all prior
artifacts in that scope non-reusable. This is deliberately coarse: it can only cause extra
recomputation, never a stale reuse.

`AccessPolicy` is an in-memory reference implementation. To use your own authorization system,
pass a `CallbackPolicy` (or anything implementing `AccessControl`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Protocol, runtime_checkable

from dejarag.canonical import hash_canonical


class AccessDenied(PermissionError):
    pass


class PolicyUnavailable(AccessDenied):
    """The authorization backend failed, so access could not be established. Fails closed."""


@runtime_checkable
class AccessControl(Protocol):
    """What the runtime needs from an authorization system.

    - `can_read(principal, scope)`: may this principal read this scope right now?
    - `revoked_sources(scope)`: sources that must not be returned in this scope right now.

    The runtime reads `revoked_sources` once per request and derives the access fingerprint
    from that same set, so one request always sees one consistent view.
    """

    def can_read(self, principal: str, scope: str) -> bool: ...

    def revoked_sources(self, scope: str) -> frozenset[str]: ...


def check_access(policy: AccessControl, principal: str, scope: str) -> None:
    if not policy.can_read(principal, scope):
        raise AccessDenied(f"principal {principal!r} may not read scope {scope!r}")


class CallbackPolicy:
    """Adapter from your own authorization system to `AccessControl`. Fails closed.

        policy = CallbackPolicy(
            can_read=lambda user, scope: acl.allows(user, scope),
            revoked_sources=lambda scope: acl.hidden_documents(scope),
        )

    - `can_read` grants access only if it returns exactly `True`. Any other value, or an
      exception, means no access.
    - `revoked_sources` (optional) returns the source ids hidden in a scope. If it raises or
      returns something that is not a collection of ids, the request is refused with
      `PolicyUnavailable` before any search or reuse, because the runtime cannot know what to
      exclude.

    Scopes are the unit of access: principals that may read a scope see the same documents in
    it. If two users see different documents, give them different scopes (for example one
    scope per permission group).
    """

    def __init__(
        self,
        can_read: Callable[[str, str], bool],
        revoked_sources: Callable[[str], Iterable[str]] | None = None,
    ) -> None:
        self._can_read = can_read
        self._revoked = revoked_sources

    def can_read(self, principal: str, scope: str) -> bool:
        try:
            return self._can_read(principal, scope) is True
        except Exception:
            return False

    def revoked_sources(self, scope: str) -> frozenset[str]:
        if self._revoked is None:
            return frozenset()
        try:
            raw = self._revoked(scope)
            if isinstance(raw, (str, bytes)):
                raise TypeError("revoked_sources must return a collection of ids, not a string")
            out = frozenset(raw)
            if not all(isinstance(x, str) and x for x in out):
                raise TypeError("revoked source ids must be non-empty strings")
        except Exception as exc:
            raise PolicyUnavailable(f"revoked_sources failed for scope {scope!r}: {exc}") from exc
        return out


class AccessPolicy:
    def __init__(self) -> None:
        self._grants: defaultdict[str, set[str]] = defaultdict(set)
        self._revoked: defaultdict[str, set[str]] = defaultdict(set)

    # -- administration -------------------------------------------------------------------

    def grant(self, principal: str, scope: str) -> None:
        self._grants[principal].add(scope)

    def revoke_scope(self, principal: str, scope: str) -> None:
        self._grants[principal].discard(scope)

    def revoke_source(self, scope: str, source_id: str) -> None:
        self._revoked[scope].add(source_id)

    def restore_source(self, scope: str, source_id: str) -> None:
        self._revoked[scope].discard(source_id)

    # -- checks ---------------------------------------------------------------------------

    def can_read(self, principal: str, scope: str) -> bool:
        return scope in self._grants.get(principal, set())

    def check(self, principal: str, scope: str) -> None:
        check_access(self, principal, scope)

    def revoked_sources(self, scope: str) -> frozenset[str]:
        return frozenset(self._revoked.get(scope, set()))

    def version(self, scope: str) -> str:
        return hash_canonical(
            "access", {"scope": scope, "revoked": sorted(self._revoked.get(scope, set()))}
        )
