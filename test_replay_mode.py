#!/usr/bin/env python3
"""Simple tests for replay_mode module."""
import tempfile
import json
import shutil
from pathlib import Path

from replay_mode import replay_only, is_replay_available, get_replay_report
from main import ToolCallBundle, CacheKeyGenerator, FileCache


def test_help():
    """Test that help works."""
    import subprocess
    result = subprocess.run(
        ["python3", "replay_mode.py", "--help"],
        capture_output=True,
        text=True
    )
    assert result.returncode == 0
    assert "Replay-only mode" in result.stdout
    print("✓ Help test passed")


def test_replay_only_cache_miss():
    """Test replay_only fails on cache miss."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        cache_dir = temp_dir / "cache"
        bundle_path = temp_dir / "bundle.json"

        # Create a dummy bundle
        bundle = ToolCallBundle(
            tool_name="nonexistent",
            tool_spec_version="v1",
            input_kwargs={}
        )
        with open(bundle_path, "w") as f:
            json.dump(bundle.to_dict(), f)

        result = replay_only(cache_dir, bundle_path)
        assert result == 1  # Failure on cache miss
        print("✓ Replay cache miss test passed")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_replay_only_cache_hit():
    """Test replay_only succeeds on cache hit."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        cache_dir = temp_dir / "cache"
        cache_dir.mkdir(parents=True)
        bundle_path = temp_dir / "bundle.json"

        # Create and cache a result first
        bundle = ToolCallBundle(
            tool_name="echo",
            tool_spec_version="v1.0.0",
            input_kwargs={"text": "hello"}
        )
        with open(bundle_path, "w") as f:
            json.dump(bundle.to_dict(), f)

        # Manually cache a result
        file_cache = FileCache(cache_dir)
        key = CacheKeyGenerator.generate(bundle)
        from main import CachedResult
        result = CachedResult(
            bundle=bundle,
            output={"result": "hello"},
            duration_ms=10
        )
        result.cache_key = key
        file_cache.put(result)

        # Now replay should succeed
        result_code = replay_only(cache_dir, bundle_path)
        assert result_code == 0
        print("✓ Replay cache hit test passed")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_is_replay_available():
    """Test is_replay_available function."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        cache_dir = temp_dir / "cache"
        cache_dir.mkdir(parents=True)

        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1",
            input_kwargs={}
        )

        # Initially not available
        assert not is_replay_available(cache_dir, bundle)

        # Cache a result
        file_cache = FileCache(cache_dir)
        key = CacheKeyGenerator.generate(bundle)
        from main import CachedResult
        result = CachedResult(bundle=bundle, output={"ok": True}, duration_ms=1)
        result.cache_key = key
        file_cache.put(result)

        # Now available
        assert is_replay_available(cache_dir, bundle)
        print("✓ is_replay_available test passed")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_get_replay_report():
    """Test get_replay_report function."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        cache_dir = temp_dir / "cache"
        cache_dir.mkdir(parents=True)

        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1",
            input_kwargs={"x": 1}
        )

        # Cache a result
        file_cache = FileCache(cache_dir)
        key = CacheKeyGenerator.generate(bundle)
        from main import CachedResult
        result = CachedResult(
            bundle=bundle,
            output={"value": 42},
            duration_ms=100
        )
        result.cache_key = key
        file_cache.put(result)

        # Get replay report
        success, report = get_replay_report(cache_dir, bundle)
        assert success
        assert report["cache_hit"] is True
        assert report["was_replayed"] is True
        assert report["output"] == {"value": 42}
        assert report["duration_ms"] == 100
        print("✓ get_replay_report test passed")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_help()
    test_replay_only_cache_miss()
    test_replay_only_cache_hit()
    test_is_replay_available()
    test_get_replay_report()
    print("\nAll replay_mode tests passed!")
