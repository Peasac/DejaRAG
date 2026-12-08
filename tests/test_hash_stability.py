"""Content hashes must never change across refactors or renames: every stored signature,
snapshot id and evidence id depends on them (project renamed DeltaQuery -> DejaRAG)."""

from dejarag.canonical import HASH_DOMAIN, hash_canonical


def test_hash_domain_and_value_are_frozen() -> None:
    assert HASH_DOMAIN == "deltaquery"
    value = {"b": [1, 2.5, "x"], "a": None}
    assert hash_canonical("test", value) == (
        "03e47f36501bdfa0cdf160dda6307d0c8bf74cabcd33754bae1f794e2c4deacf"
    )
