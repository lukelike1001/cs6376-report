"""
pipeline.resolve_pipeline_paths — peak-memory (RSS) helpers.

self_rss_kb() / children_rss_kb() are used by any pipeline stage that tracks memory.
"""

from __future__ import annotations

import resource


def self_rss_kb() -> int:
    """Peak RSS of this process so far (KB). Monotonically increasing on Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def children_rss_kb() -> int:
    """Peak RSS of all waited child processes (KB)."""
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
