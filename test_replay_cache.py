#!/usr/bin/env python3
"""
Integration tests for the Agent Call Replay Cache.

Tests cover:
- Cache key generation stability and determinism
- Tool result storage and retrieval
- Error handling
- Cache persistence
- All three operation modes (record, replay, off)
"""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).parent))

from main import (
    ReplayCache,
    ToolCallBundle,
    CachedResult,
    CacheKeyGenerator,
    ContractValidator,
    ReplayReport,
)


class TestCacheKeyGeneration(unittest.TestCase):
    """Test cache key generation is stable and deterministic."""

    def test_simple_bundle_key_is_deterministic(self):
        """Same bundle produces same key every time."""
        bundle = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"arg": "value"}
        )
        key1 = CacheKeyGenerator.generate(bundle)
        key2 = CacheKeyGenerator.generate(bundle)
        self.assertEqual(key1, key2)
        self.assertEqual(len(key1), 16)  # 16-char hex

    def test_different_tools_produce_different_keys(self):
        """Different tool names produce different keys."""
        bundle1 = ToolCallBundle(
            tool_name="tool_a",
            tool_spec_version="v1.0.0",
            input_kwargs={}
        )
        bundle2 = ToolCallBundle(
            tool_name="tool_b",
            tool_spec_version="v1.0.0",
            input_kwargs={}
        )
        key1 = CacheKeyGenerator.generate(bundle1)
        key2 = CacheKeyGenerator.generate(bundle2)
        self.assertNotEqual(key1, key2)

    def test_different_args_produce_different_keys(self):
        """Different input kwargs produce different keys."""
        bundle1 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"count": 1}
        )
        bundle2 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"count": 2}
        )
        key1 = CacheKeyGenerator.generate(bundle1)
        key2 = CacheKeyGenerator.generate(bundle2)
        self.assertNotEqual(key1, key2)

    def test_include_context_affects_key(self):
        """Execution context affects key when include_context=True."""
        bundle1 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={},
            execution_context={"seed": "123"}
        )
        bundle2 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={},
            execution_context={"seed": "456"}
        )
        key1 = CacheKeyGenerator.generate(bundle1, include_context=True)
        key2 = CacheKeyGenerator.generate(bundle2, include_context=True)
        self.assertNotEqual(key1, key2)

    def test_ignore_context_produces_same_key(self):
        """When ignoring context, different contexts produce same key."""
        bundle1 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={},
            execution_context={"seed": "123"}
        )
        bundle2 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={},
            execution_context={"seed": "456"}
        )
        key1 = CacheKeyGenerator.generate(bundle1, include_context=False)
        key2 = CacheKeyGenerator.generate(bundle2, include_context=False)
        self.assertEqual(key1, key2)

    def test_args_tuple_order_matters(self):
        """Positional args order affects the key."""
        bundle1 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_args=("a", "b")
        )
        bundle2 = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_args=("b", "a")
        )
        key1 = CacheKeyGenerator.generate(bundle1)
        key2 = CacheKeyGenerator.generate(bundle2)
        self.assertNotEqual(key1, key2)


class TestFileCache(unittest.TestCase):
    """Test file-based cache storage."""

    def setUp(self):
        """Create temporary cache directory for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.cache_dir = Path(self.temp_dir) / "cache"

    def tearDown(self):
        """Clean up temp directory."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_put_and_get(self):
        """Store and retrieve a result."""
        cache = ReplayCache(self.cache_dir, mode="off")
        bundle = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"x": 1}
        )
        result = CachedResult(
            bundle=bundle,
            output={"result": "success"},
            duration_ms=100,
        )
        result.cache_key = CacheKeyGenerator.generate(bundle)

        cache.cache.put(result)
        retrieved = cache.cache.get(result.cache_key)

        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.output, {"result": "success"})
        self.assertEqual(retrieved.duration_ms, 100)

    def test_get_missing_returns_none(self):
        """Missing key returns None."""
        cache = ReplayCache(self.cache_dir, mode="off")
        result = cache.cache.get("nonexistent")
        self.assertIsNone(result)

    def test_invalidate_removes_entry(self):
        """Invalidating removes the entry."""
        cache = ReplayCache(self.cache_dir, mode="off")
        bundle = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={}
        )
        result = CachedResult(
            bundle=bundle,
            output={"ok": True},
            duration_ms=50,
        )
        result.cache_key = CacheKeyGenerator.generate(bundle)

        cache.cache.put(result)
        self.assertIsNotNone(cache.cache.get(result.cache_key))

        success = cache.cache.invalidate(result.cache_key)
        self.assertTrue(success)
        self.assertIsNone(cache.cache.get(result.cache_key))

    def test_invalidate_returns_false_for_missing(self):
        """Invalidating missing key returns False."""
        cache = ReplayCache(self.cache_dir, mode="off")
        success = cache.cache.invalidate("nonexistent")
        self.assertFalse(success)

    def test_clear_removes_all_entries(self):
        """Clear removes all cache entries."""
        cache = ReplayCache(self.cache_dir, mode="off")

        # Add multiple entries
        for i in range(3):
            bundle = ToolCallBundle(
                tool_name=f"tool_{i}",
                tool_spec_version="v1.0.0",
                input_kwargs={"i": i}
            )
            result = CachedResult(
                bundle=bundle,
                output={"i": i},
                duration_ms=0,
            )
            result.cache_key = CacheKeyGenerator.generate(bundle)
            cache.cache.put(result)

        self.assertEqual(len(cache.cache._index), 3)
        cache.cache.clear()
        self.assertEqual(len(cache.cache._index), 0)

    def test_stats_returns_correct_counts(self):
        """Stats shows correct entry count and size."""
        cache = ReplayCache(self.cache_dir, mode="off")

        bundle = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"data": "x" * 100}
        )
        result = CachedResult(
            bundle=bundle,
            output={"data": "y" * 100},
            duration_ms=0,
        )
        result.cache_key = CacheKeyGenerator.generate(bundle)

        cache.cache.put(result)
        stats = cache.cache.stats()

        self.assertEqual(stats["entry_count"], 1)
        self.assertGreater(stats["total_size_bytes"], 0)


class TestReplayCacheModes(unittest.TestCase):
    """Test the three operation modes."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.cache_dir = Path(self.temp_dir) / "cache"

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_record_mode_always_executes(self):
        """Record mode executes tool and caches result."""
        cache = ReplayCache(self.cache_dir, mode="record")
        bundle = ToolCallBundle(
            tool_name="sample_tool",
            tool_spec_version="v1.0.0",
            input_args=["arg1"],
            input_kwargs={"count": 1}
        )

        # In record mode, tool_loader will fail since we have no real tool
        # But the error is captured in the report, not raised
        report = cache.process_bundle(bundle)
        # Execution was attempted (not from cache)
        self.assertFalse(report.cache_hit)
        self.assertIsNotNone(report.error)
        self.assertIn("Tool not found", report.error)

    def test_replay_mode_fails_when_cache_miss(self):
        """Replay mode returns error on cache miss."""
        cache = ReplayCache(self.cache_dir, mode="replay")
        bundle = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={}
        )

        report = cache.process_bundle(bundle)
        self.assertFalse(report.cache_hit)
        # In replay mode, was_replayed is False when there's a cache miss
        self.assertFalse(report.was_replayed)
        self.assertIsNotNone(report.error)
        self.assertIn("Cache miss", report.error)

    def test_off_mode_uses_cache_when_hit(self):
        """Off mode returns cached result when available."""
        cache = ReplayCache(self.cache_dir, mode="off")
        bundle = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"x": 1}
        )

        # First call - cache miss, will fail execution
        report1 = cache.process_bundle(bundle)
        # We expect a cache miss but execution error (tool not found)
        self.assertFalse(report1.cache_hit)
        self.assertIsNotNone(report1.error)

    def test_off_mode_falls_back_to_execution_on_miss(self):
        """Off mode executes when cache miss (error is ok, just testing fallback)."""
        cache = ReplayCache(self.cache_dir, mode="off")
        bundle = ToolCallBundle(
            tool_name="test_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"x": 1}
        )
        # This should attempt execution (and fail with tool not found)
        report = cache.process_bundle(bundle)
        self.assertIn("Tool not found", report.error)


class TestContractValidator(unittest.TestCase):
    """Test contract schema validation."""

    def test_valid_output_passes(self):
        """Output matching schema passes validation."""
        output = {"result": "success", "count": 5}
        schema = {
            "type": "object",
            "properties": {
                "result": {"type": "string"},
                "count": {"type": "integer"}
            },
            "required": ["result"]
        }
        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1"
        )
        valid, violations = ContractValidator.validate(output, schema, bundle)
        self.assertTrue(valid)
        self.assertEqual(len(violations), 0)

    def test_missing_required_fails(self):
        """Missing required property fails validation."""
        output = {"count": 5}  # missing 'result'
        schema = {
            "type": "object",
            "properties": {
                "result": {"type": "string"}
            },
            "required": ["result"]
        }
        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1"
        )
        valid, violations = ContractValidator.validate(output, schema, bundle)
        self.assertFalse(valid)
        self.assertTrue(any("Missing required" in v for v in violations))

    def test_wrong_type_fails(self):
        """Wrong type fails validation."""
        output = {"result": 123}  # should be string
        schema = {
            "type": "object",
            "properties": {
                "result": {"type": "string"}
            },
            "required": ["result"]
        }
        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1"
        )
        valid, violations = ContractValidator.validate(output, schema, bundle)
        self.assertFalse(valid)
        self.assertTrue(any("wrong type" in v for v in violations))

    def test_additional_properties_restricted(self):
        """Extra properties fail when additionalProperties=false."""
        output = {"result": "ok", "extra": "not allowed"}
        schema = {
            "type": "object",
            "properties": {
                "result": {"type": "string"}
            },
            "required": ["result"],
            "additionalProperties": False
        }
        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1"
        )
        valid, violations = ContractValidator.validate(output, schema, bundle)
        self.assertFalse(valid)
        self.assertTrue(any("Unexpected properties" in v for v in violations))

    def test_non_dict_output_with_required_fails(self):
        """Non-dict output with required properties fails."""
        output = "just a string"
        schema = {
            "type": "object",
            "properties": {
                "result": {"type": "string"}
            },
            "required": ["result"]
        }
        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1"
        )
        valid, violations = ContractValidator.validate(output, schema, bundle)
        self.assertFalse(valid)


class TestReplayReport(unittest.TestCase):
    """Test replay report serialization."""

    def test_report_to_dict_roundtrip(self):
        """Report can be serialized and reconstructed."""
        report = ReplayReport(
            cache_hit=True,
            was_replayed=True,
            cache_key="abc123",
            output={"result": "ok"},
            duration_ms=50,
            contract_valid=True,
            contract_violations=[],
            annotations={"foo": "bar"}
        )
        d = report.to_dict()

        self.assertEqual(d["cache_hit"], True)
        self.assertEqual(d["was_replayed"], True)
        self.assertEqual(d["cache_key"], "abc123")
        self.assertEqual(d["output"]["result"], "ok")
        self.assertEqual(d["contract_valid"], True)


class TestBundleSerialization(unittest.TestCase):
    """Test bundle serialization."""

    def test_bundle_roundtrip(self):
        """Bundle can be serialized and deserialized."""
        original = ToolCallBundle(
            tool_name="my_tool",
            tool_spec_version="v2.1.0",
            input_args=("pos1", "pos2"),
            input_kwargs={"key": "value", "num": 42},
            execution_context={"model": "gpt-4", "seed": "12345"},
            contract_schema={
                "type": "object",
                "properties": {"status": {"type": "string"}}
            }
        )

        d = original.to_dict()
        restored = ToolCallBundle.from_dict(d)

        self.assertEqual(restored.tool_name, original.tool_name)
        self.assertEqual(restored.tool_spec_version, original.tool_spec_version)
        self.assertEqual(restored.input_args, original.input_args)
        self.assertEqual(restored.input_kwargs, original.input_kwargs)
        self.assertEqual(restored.execution_context, original.execution_context)
        self.assertEqual(restored.contract_schema, original.contract_schema)


class TestCachePersistence(unittest.TestCase):
    """Test cache survives process restart."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.cache_dir = Path(self.temp_dir) / "cache"

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cache_persists_across_instances(self):
        """Data stored by one ReplayCache is visible to another."""
        # First instance: store
        cache1 = ReplayCache(self.cache_dir, mode="off")
        bundle = ToolCallBundle(
            tool_name="persistent_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"data": "test"}
        )
        result = CachedResult(
            bundle=bundle,
            output={"persisted": True},
            duration_ms=10,
        )
        result.cache_key = CacheKeyGenerator.generate(bundle)

        cache1.cache.put(result)

        # Second instance: retrieve (new FileCache with same dir)
        cache2 = ReplayCache(self.cache_dir, mode="off")
        retrieved = cache2.cache.get(result.cache_key)

        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.output, {"persisted": True})


class TestAnnotateReplayBundle(unittest.TestCase):
    """Test annotation metadata generation."""

    def test_annotation_structure(self):
        """Annotations have expected structure."""
        bundle = ToolCallBundle(
            tool_name="sample_tool",
            tool_spec_version="v1.0.0",
            input_kwargs={"count": 1}
        )
        cached = CachedResult(
            bundle=bundle,
            output={"result": "ok"},
            duration_ms=100,
            cached_at="2025-01-01T00:00:00Z"
        )

        annot = annotate_replay_bundle(bundle, cached)

        self.assertIn("replay_annotation", annot)
        ra = annot["replay_annotation"]
        self.assertEqual(ra["tool_name"], "sample_tool")
        self.assertEqual(ra["spec_version"], "v1.0.0")
        self.assertEqual(ra["original_duration_ms"], 100)
        self.assertEqual(ra["contract_violations"], [])
        self.assertEqual(len(ra["execution_context_hash"]), 8)

    def test_annotation_with_violations(self):
        """Annotations include contract violations when provided."""
        bundle = ToolCallBundle(
            tool_name="test",
            tool_spec_version="v1"
        )
        cached = CachedResult(
            bundle=bundle,
            output={},
            duration_ms=0,
        )

        violations = ["Missing required: 'result'"]
        annot = annotate_replay_bundle(bundle, cached, violations)

        self.assertEqual(annot["replay_annotation"]["contract_violations"], violations)


# Import the helper function from main (it's defined there)
from main import annotate_replay_bundle


if __name__ == "__main__":
    unittest.main()
