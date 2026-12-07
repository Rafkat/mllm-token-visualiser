"""Prefix sharing between prompts, as a server with prefix caching sees it.

Servers with automatic prefix caching (vLLM, SGLang) reuse the KV cache of
any earlier request that starts with the same tokens. For multimodal input
the placeholder token IDs are the same for every image, so servers also key
media positions by the media content (vLLM hashes the input). ``cache_keys``
builds that key sequence from a ``TokenReport``: token IDs, with each media
placeholder replaced by a key from the file's content hash and its offset in
the item. ``shared_prefixes`` gives, for each prompt in order, the longest
prefix it shares with any earlier prompt: the tokens an unbounded prefix
cache would not prefill again. Their sum does not depend on the order.
"""

import bisect
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MEDIA_KINDS = ("image", "video", "audio")


class MediaKeys:
    """Interns (content hash, offset) pairs as negative integers.

    Token IDs are non-negative, so the keys never collide with them, and all
    keys stay integers, which keeps sequences comparable.
    """

    def __init__(self) -> None:
        self._keys: dict[tuple[str, int], int] = {}
        self._digests: dict[Path, str] = {}

    def digest(self, path: Path) -> str:
        if path not in self._digests:
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(block)
            self._digests[path] = hasher.hexdigest()
        return self._digests[path]

    def key(self, digest: str, offset: int) -> int:
        return self._keys.setdefault((digest, offset), -1 - len(self._keys))


def cache_keys(
    report: Any, messages: Sequence[Any], media: MediaKeys
) -> tuple[int, ...] | None:
    """The prompt as a prefix cache keys it, or ``None`` without token IDs."""
    keys = list(report.token_ids)
    if not keys or len(keys) != report.total_tokens:
        return None
    starts: dict[tuple[int, int], int] = {}
    for span in report.spans:
        if span.kind not in MEDIA_KINDS or span.message_index is None:
            continue
        item = messages[span.message_index].content[span.content_index]
        digest = media.digest(Path(item.path))
        first = starts.setdefault((span.message_index, span.content_index), span.start)
        for position in range(span.start, span.end):
            keys[position] = media.key(digest, position - first)
    return tuple(keys)


def shared_prefixes(
    sequences: Sequence[Sequence[int] | None], *, block_size: int = 1
) -> list[int | None]:
    """For each sequence, its longest common prefix with any earlier one.

    ``None`` entries (no keys) stay ``None`` and are not compared. With
    ``block_size`` above 1 the prefix is rounded down to whole blocks, as
    servers that cache in blocks reuse them (vLLM: 16 tokens by default).
    Among sorted sequences, the longest common prefix with any of them is the
    one with a neighbour of the insertion point.
    """
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    seen: list[tuple[int, ...]] = []
    shared: list[int | None] = []
    for sequence in sequences:
        if sequence is None:
            shared.append(None)
            continue
        current = tuple(sequence)
        index = bisect.bisect_left(seen, current)
        best = 0
        for neighbour in seen[max(0, index - 1) : index + 1]:
            best = max(best, _common(neighbour, current))
        seen.insert(index, current)
        shared.append(best - best % block_size)
    return shared


def common_prefix(sequences: Sequence[Sequence[int]]) -> int:
    """Length of the prefix all ``sequences`` share."""
    if not sequences:
        return 0
    ordered = sorted(tuple(s) for s in sequences)
    return _common(ordered[0], ordered[-1])


def _common(left: Sequence[int], right: Sequence[int]) -> int:
    length = min(len(left), len(right))
    for index in range(length):
        if left[index] != right[index]:
            return index
    return length
