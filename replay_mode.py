#!/usr/bin/env python3
"""
Replay Mode - Simplified interface for replay-only cache operations.

This module provides a focused API for deterministic replay testing
without any tool execution. It builds on the core ReplayCache.
"""
from __future__ import annotations
import sys
from pathlib import Path

from main import ReplayCache, load_bundle, save_report, ToolCallBundle, CacheKeyGenerator, FileCache, CachedResult


def replay_only(cache_dir: Path, bundle_path: Path, output_path: Path | None = None) -> int:
    """
    Execute a pure replay operation - never executes tools.

    Args:
        cache_dir: Directory containing the cache
        bundle_path: Path to the tool call bundle JSON
        output_path: Optional path for output report

    Returns:
        0 on success, 1 on failure (cache miss or error)
    """
    if not bundle_path.exists():
        print(f"Error: Bundle not found: {bundle_path}", file=sys.stderr)
        return 1

    try:
        bundle = load_bundle(bundle_path)
    except Exception as e:
        print(f"Error loading bundle: {e}", file=sys.stderr)
        return 1

    # Force replay mode - this is the key characteristic
    replay_cache = ReplayCache(cache_dir, mode="replay")
    report = replay_cache.process_bundle(bundle)

    if not report.cache_hit and report.error:
        print(f"Replay failed: {report.error}", file=sys.stderr)
        return 1

    save_report(report, output_path)
    return 0


def is_replay_available(cache_dir: Path, bundle: ToolCallBundle) -> bool:
    """
    Check if a cached result exists for the given bundle.

    Args:
        cache_dir: Cache directory
        bundle: The tool call bundle to check

    Returns:
        True if cached result exists, False otherwise
    """
    from main import CacheKeyGenerator, FileCache

    cache_key = CacheKeyGenerator.generate(bundle)
    file_cache = FileCache(cache_dir)
    return file_cache.get(cache_key) is not None


def get_replay_report(cache_dir: Path, bundle: ToolCallBundle) -> tuple[bool, dict]:
    """
    Get replay report without creating a ReplayCache instance.

    Args:
        cache_dir: Cache directory
        bundle: The tool call bundle to replay

    Returns:
        (success, report_dict) - success is False if cache miss
    """
    from main import ReplayReport

    file_cache = FileCache(cache_dir)
    cache_key = CacheKeyGenerator.generate(bundle)
    cached = file_cache.get(cache_key)

    if cached is None:
        return False, {"error": "Cache miss", "cache_key": cache_key}

    report = ReplayReport(
        cache_hit=True,
        was_replayed=True,
        cache_key=cache_key,
        output=cached.output,
        error=cached.error,
        duration_ms=cached.duration_ms,
    )

    return True, report.to_dict()


if __name__ == "__main__":
    parser = __import__("argparse").ArgumentParser(
        description="Replay-only mode for agent call cache (never executes tools)"
    )
    parser.add_argument("bundle", type=Path, help="Path to tool call bundle JSON")
    parser.add_argument("--cache-dir", default=".cache", help="Cache directory (default: .cache)")
    parser.add_argument("--output", "-o", type=str, help="Output report JSON path")
    args = parser.parse_args()

    sys.exit(replay_only(Path(args.cache_dir), Path(args.bundle), Path(args.output) if args.output else None))
