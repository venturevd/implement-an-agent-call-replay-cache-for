#!/usr/bin/env python3
"""
Agent Call Replay Cache

A memoization layer for agent tool calls that provides deterministic testing
by caching tool execution results based on tool spec version and execution context.

Usage:
    # Record mode - execute tools and cache results
    python3 main.py record --cache-dir .cache tool_call_bundle.json

    # Replay mode - return cached results without executing
    python3 main.py replay tool_call_bundle.json

    # Off mode - use cache if available, execute if missing
    python3 main.py off --cache-dir .cache tool_call_bundle.json

    # Generate a cache key for a given input
    python3 main.py key tool_call_bundle.json

    # Clear all cache entries
    python3 main.py clear --cache-dir .cache

    # Create a mock bundle for testing
    python3 main.py mock <tool_name> [args_json] [kwargs_json] --output bundle.json
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# Core Data Structures
# ============================================================

@dataclass
class ToolCallBundle:
    """Bundle containing a tool call request with context for caching."""
    tool_name: str
    tool_spec_version: str  # From agent-tool-spec
    input_args: tuple[Any, ...] = ()
    input_kwargs: dict[str, Any] = field(default_factory=dict)
    execution_context: dict[str, str] = field(default_factory=dict)  # env vars, model id, seed
    contract_schema: dict[str, Any] | None = None  # Optional input/output schema

    def to_dict(self) -> dict[str, Any]:
        result = {
            "tool_name": self.tool_name,
            "tool_spec_version": self.tool_spec_version,
            "input_args": list(self.input_args),
            "input_kwargs": self.input_kwargs,
            "execution_context": self.execution_context,
        }
        if self.contract_schema:
            result["contract_schema"] = self.contract_schema
        return result

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolCallBundle":
        return cls(
            tool_name=d["tool_name"],
            tool_spec_version=d["tool_spec_version"],
            input_args=tuple(d.get("input_args", [])),
            input_kwargs=d.get("input_kwargs", {}),
            execution_context=d.get("execution_context", {}),
            contract_schema=d.get("contract_schema"),
        )


@dataclass
class CachedResult:
    """Stored result of a tool execution."""
    bundle: ToolCallBundle
    output: Any
    error: str | None = None
    stderr: str = ""
    stdout: str = ""
    duration_ms: int = 0
    cached_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cache_key: str = ""
    annotations: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "cache_key": self.cache_key,
            "bundle": self.bundle.to_dict(),
            "output": self.output,
            "duration_ms": self.duration_ms,
            "cached_at": self.cached_at,
            "annotations": self.annotations,
        }
        if self.error:
            result["error"] = self.error
        if self.stderr:
            result["stderr"] = self.stderr
        if self.stdout:
            result["stdout"] = self.stdout
        return result

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CachedResult":
        return cls(
            bundle=ToolCallBundle.from_dict(d["bundle"]),
            output=d["output"],
            error=d.get("error"),
            stderr=d.get("stderr", ""),
            stdout=d.get("stdout", ""),
            duration_ms=d.get("duration_ms", 0),
            cached_at=d.get("cached_at", ""),
            cache_key=d["cache_key"],
            annotations=d.get("annotations", {}),
        )


@dataclass
class ReplayReport:
    """Report from a replay operation."""
    cache_hit: bool
    cache_key: str
    output: Any
    error: str | None = None
    was_replayed: bool = False
    duration_ms: int = 0
    contract_valid: bool | None = None
    contract_violations: list[str] = field(default_factory=list)
    annotations: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "cache_hit": self.cache_hit,
            "was_replayed": self.was_replayed,
            "cache_key": self.cache_key,
            "duration_ms": self.duration_ms,
            "contract_valid": self.contract_valid,
            "contract_violations": list(self.contract_violations),
            "annotations": self.annotations,
        }
        if self.error:
            result["error"] = self.error
        if self.output is not None:
            result["output"] = self.output
        return result


# ============================================================
# Cache Key Generation
# ============================================================

class CacheKeyGenerator:
    """Generates stable cache keys from tool call bundles."""

    @staticmethod
    def generate(bundle: ToolCallBundle, include_context: bool = True) -> str:
        """
        Generate a deterministic SHA256 cache key.

        Args:
            bundle: The tool call bundle
            include_context: If True, includes execution context in the hash

        Returns:
            16-character hex cache key
        """
        canonical = {
            "tool": bundle.tool_name,
            "version": bundle.tool_spec_version,
            "args": bundle.input_args,
            "kwargs": _sort_dict(bundle.input_kwargs),
        }

        if include_context and bundle.execution_context:
            canonical["context"] = _sort_dict(bundle.execution_context)

        canonical_json = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        full_hash = hashlib.sha256(canonical_json.encode()).hexdigest()
        return full_hash[:16]

    @staticmethod
    def generate_from_bundle_path(path: Path) -> str:
        """Generate cache key directly from a bundle file."""
        with open(path) as f:
            data = json.load(f)
        bundle = ToolCallBundle.from_dict(data)
        return CacheKeyGenerator.generate(bundle)


# ============================================================
# File-Based Cache Storage
# ============================================================

class FileCache:
    """Simple file-based cache with atomic operations."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = cache_dir / "index.json"
        self._index: dict[str, dict[str, Any]] = {}
        self._load_index()

    def _load_index(self) -> None:
        """Load cache index from disk."""
        if self._index_path.exists():
            try:
                with open(self._index_path) as f:
                    self._index = json.load(f)
            except (json.JSONDecodeError, KeyError):
                self._index = {}

    def _save_index(self) -> None:
        """Save cache index to disk atomically."""
        temp_path = self._index_path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(self._index, f, indent=2)
        temp_path.replace(self._index_path)

    def _entry_path(self, cache_key: str) -> Path:
        """Get path to cache entry file."""
        subdir = self.cache_dir / cache_key[:2]
        subdir.mkdir(exist_ok=True)
        return subdir / f"{cache_key}.json"

    def get(self, cache_key: str) -> CachedResult | None:
        """Retrieve a cached result by key."""
        if cache_key not in self._index:
            return None

        entry_path = self._entry_path(cache_key)
        if not entry_path.exists():
            # Orphaned entry in index, clean up
            del self._index[cache_key]
            self._save_index()
            return None

        try:
            with open(entry_path) as f:
                data = json.load(f)
            return CachedResult.from_dict(data)
        except (json.JSONDecodeError, KeyError):
            # Corrupted entry, remove from index
            del self._index[cache_key]
            self._save_index()
            return None

    def put(self, result: CachedResult) -> None:
        """Store a result in the cache."""
        cache_key = result.cache_key
        entry_path = self._entry_path(cache_key)

        # Write entry file atomically
        temp_path = entry_path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        temp_path.replace(entry_path)

        # Update index
        self._index[cache_key] = {
            "tool_name": result.bundle.tool_name,
            "cached_at": result.cached_at,
            "duration_ms": result.duration_ms,
        }
        self._save_index()

    def invalidate(self, cache_key: str) -> bool:
        """Remove a specific cache entry."""
        if cache_key not in self._index:
            return False

        entry_path = self._entry_path(cache_key)
        if entry_path.exists():
            entry_path.unlink(missing_ok=True)

        del self._index[cache_key]
        self._save_index()
        return True

    def clear(self) -> int:
        """
        Clear all cache entries.

        Returns:
            Number of entries removed (from index)
        """
        count = len(self._index)

        # Remove all entry files tracked in the index
        for key in list(self._index.keys()):
            entry_path = self._entry_path(key)
            entry_path.unlink(missing_ok=True)

        # Remove any orphaned entry files in shard directories
        # (files that exist but are not tracked in the index)
        for subdir in self.cache_dir.iterdir():
            if subdir.is_dir():
                for entry_file in subdir.glob("*.json"):
                    entry_file.unlink(missing_ok=True)

        # Remove shard subdirectories if empty
        for subdir in self.cache_dir.iterdir():
            if subdir.is_dir() and not any(subdir.iterdir()):
                try:
                    subdir.rmdir()
                except OSError:
                    pass

        # Remove the index file and clear in-memory index
        self._index_path.unlink(missing_ok=True)
        self._index.clear()
        return count

    def stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        entries = list(self._index.values())
        total_size = self._index_path.stat().st_size if self._index_path.exists() else 0
        entry_files_size = 0
        for key in self._index.keys():
            entry_path = self._entry_path(key)
            if entry_path.exists():
                entry_files_size += entry_path.stat().st_size

        return {
            "entry_count": len(self._index),
            "index_size_bytes": total_size,
            "entries_size_bytes": entry_files_size,
            "total_size_bytes": total_size + entry_files_size,
            "cache_dir": str(self.cache_dir),
        }


# ============================================================
# Tool Loader
# ============================================================

class ToolLoader:
    """Loads tool functions for execution."""

    def __init__(self, tool_path: Path | None = None, mock_mode: bool = False):
        self.tool_path = tool_path
        self.mock_mode = mock_mode
        self._cache: dict[str, tuple[Any, str]] = {}

    def load(self, tool_name: str) -> tuple[Any, str] | None:
        """
        Load a tool by name.

        Returns:
            (callable, version_hash) or None if not found
        """
        if tool_name in self._cache:
            return self._cache[tool_name]

        result = None

        if self.mock_mode:
            # Mock mode: return a simulated tool
            def mock_tool(*args, **kwargs):
                return {
                    "mock_result": True,
                    "tool_name": tool_name,
                    "args": list(args),
                    "kwargs": kwargs,
                }
            result = (mock_tool, "mock-v1.0")
        else:
            # Strategy 1: Load from specified path
            if self.tool_path and self.tool_path.exists():
                result = self._load_from_path(tool_name, self.tool_path)

            # Strategy 2: Try standard import
            if result is None:
                result = self._load_from_import(tool_name)

            # Strategy 3: Try local file
            if result is None and self.tool_path is None and "." not in tool_name:
                local_path = Path(f"{tool_name}.py")
                if local_path.exists():
                    result = self._load_from_path(tool_name, local_path)

        if result:
            self._cache[tool_name] = result

        return result

    def _load_from_path(self, tool_name: str, path: Path) -> tuple[Any, str] | None:
        """Load tool from a Python file."""
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("_tool_module", path)
            if not spec or not spec.loader:
                return None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Try exact name first
            if hasattr(module, tool_name):
                fn = getattr(module, tool_name)
                if callable(fn):
                    version = self._compute_version(path)
                    return (fn, version)

            # Try common patterns
            common_names = ["main", "run", "execute", "tool", "handler"]
            for name in common_names:
                if hasattr(module, name):
                    fn = getattr(module, name)
                    if callable(fn):
                        version = self._compute_version(path)
                        return (fn, version)

            return None
        except Exception as e:
            return None

    def _load_from_import(self, tool_name: str) -> tuple[Any, str] | None:
        """Load via Python import."""
        try:
            import_name = tool_name.lstrip("tools.")
            parts = import_name.split(".")
            if len(parts) == 1:
                module_name = f"tools.{import_name}"
                fn_name = import_name
            else:
                module_name = import_name
                fn_name = parts[-1]

            mod = __import__(module_name, fromlist=[fn_name])
            fn = getattr(mod, fn_name)
            if callable(fn):
                if hasattr(mod, "__file__") and mod.__file__:
                    version = self._compute_version(Path(mod.__file__))
                else:
                    version = "imported"
                return (fn, version)
        except Exception:
            return None

    def _compute_version(self, path: Path) -> str:
        """Compute version hash from file contents."""
        try:
            content = path.read_bytes()
            return hashlib.sha256(content).hexdigest()[:16]
        except Exception:
            return "unknown"


# ============================================================
# Contract Validator
# ============================================================

class ContractValidator:
    """Validates output against contract schema."""

    @staticmethod
    def validate(
        output: Any,
        schema: dict[str, Any],
        bundle: ToolCallBundle
    ) -> tuple[bool, list[str]]:
        """
        Validate output against contract schema.

        Args:
            output: The tool output to validate
            schema: JSON schema for output
            bundle: Original tool call bundle

        Returns:
            (is_valid, violation_messages)
        """
        violations = []

        if not isinstance(schema, dict):
            violations.append("Schema must be a dictionary")
            return False, violations

        # Check required properties
        required = schema.get("required", [])
        if isinstance(output, dict):
            for prop in required:
                if prop not in output:
                    violations.append(f"Missing required property: '{prop}'")
        elif required:
            violations.append(f"Output must be dict, missing required: {required}")

        # Check property types
        properties = schema.get("properties", {})
        if isinstance(output, dict) and properties:
            for key, value in output.items():
                if key in properties:
                    prop_schema = properties[key]
                    expected_type = prop_schema.get("type")
                    if expected_type:
                        if not ContractValidator._check_type(value, expected_type):
                            violations.append(
                                f"Property '{key}' has wrong type: "
                                f"expected {expected_type}, got {type(value).__name__}"
                            )

        # AdditionalProperties check
        if isinstance(output, dict):
            additional = schema.get("additionalProperties", True)
            if not additional:
                extra = set(output.keys()) - set(properties.keys())
                if extra:
                    violations.append(f"Unexpected properties: {sorted(extra)}")

        return len(violations) == 0, violations

    @staticmethod
    def _check_type(value: Any, expected_type: str | list[str]) -> bool:
        """Check if value matches expected JSON schema type."""
        type_map = {
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "object": dict,
            "array": list,
            "null": type(None),
        }

        if isinstance(expected_type, list):
            return any(ContractValidator._check_type(value, t) for t in expected_type)

        py_type = type_map.get(expected_type)
        if py_type is None:
            return True  # Unknown type, assume valid
        return isinstance(value, py_type)


# ============================================================
# Replay Cache Engine
# ============================================================

class ReplayCache:
    """
    Main cache engine that mediates between tool calls and execution.

    Modes:
        - record: Always execute, cache results
        - replay: Only use cache, fail if miss (with optional auto-record)
        - off: Use cache if available, execute if missing
    """

    def __init__(self, cache_dir: Path, mode: str = "off"):
        self.cache = FileCache(cache_dir)
        self.mode = mode
        self.tool_loader = ToolLoader()
        self._stats = {
            "cache_hits": 0,
            "cache_misses": 0,
            "executions": 0,
            "contract_violations": 0,
        }

    def process_bundle(self, bundle: ToolCallBundle) -> ReplayReport:
        """
        Process a tool call bundle according to current mode.

        Args:
            bundle: The tool call request

        Returns:
            ReplayReport with results and metadata
        """
        cache_key = CacheKeyGenerator.generate(bundle)
        cached = self.cache.get(cache_key)

        if self.mode == "replay":
            if cached is None:
                return ReplayReport(
                    cache_hit=False,
                    was_replayed=False,
                    cache_key=cache_key,
                    output=None,
                    error="Cache miss in replay mode (no stored result). "
                          "Run 'record' mode first to cache this tool call.",
                )
            return self._build_report_from_cached(cached, cache_key, hit=True)

        if self.mode == "record":
            # Always execute
            result = self._execute_tool(bundle)
            result.cache_key = cache_key
            self.cache.put(result)
            self._stats["executions"] += 1
            return self._build_report_from_cached(result, cache_key, hit=False)

        # Mode == "off" - use cache if available, else execute
        if cached is not None:
            self._stats["cache_hits"] += 1
            return self._build_report_from_cached(cached, cache_key, hit=True)
        else:
            self._stats["cache_misses"] += 1
            result = self._execute_tool(bundle)
            result.cache_key = cache_key
            self.cache.put(result)
            self._stats["executions"] += 1
            return self._build_report_from_cached(result, cache_key, hit=False)

    def _execute_tool(self, bundle: ToolCallBundle) -> CachedResult:
        """Execute a tool and capture its result."""
        import time
        import io
        import contextlib

        load_result = self.tool_loader.load(bundle.tool_name)
        if load_result is None:
            available_tools = self._discover_available_tools()
            tools_list = "\n  - ".join(available_tools) if available_tools else "none found"
            return CachedResult(
                bundle=bundle,
                output=None,
                error=f"Tool not found: '{bundle.tool_name}'\n\n"
                      f"Available tools in current environment:\n  - {tools_list}\n\n"
                      f"To fix this issue:\n"
                      f"  1. Ensure the tool module exists and is importable\n"
                      f"  2. Use --tool-path to specify the location of your tool modules\n"
                      f"  3. Check that the tool has a callable 'main', 'run', or '{bundle.tool_name}' function",
                cache_key="",
            )

        tool_fn, tool_version = load_result

        # Capture stdout/stderr
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                start = time.time()
                output = tool_fn(*bundle.input_args, **bundle.input_kwargs)
                duration = int((time.time() - start) * 1000)

            return CachedResult(
                bundle=bundle,
                output=output,
                stderr=stderr_buf.getvalue(),
                stdout=stdout_buf.getvalue(),
                duration_ms=duration,
                cache_key="",
            )
        except Exception as e:
            import traceback
            return CachedResult(
                bundle=bundle,
                output=None,
                error=f"{type(e).__name__}: {e}",
                stderr=stderr_buf.getvalue(),
                stdout=stdout_buf.getvalue(),
                duration_ms=0,
                cache_key="",
            )

    def _discover_available_tools(self) -> list[str]:
        """Discover available tools in the current environment."""
        tools = []

        # Check current directory for .py files with callable main/run
        for py_file in Path(".").glob("*.py"):
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("_check_tool", py_file)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    for attr in ["main", "run", "execute", "tool", "handler"]:
                        if hasattr(module, attr) and callable(getattr(module, attr)):
                            tools.append(py_file.stem)
                            break
            except Exception:
                pass

        return tools

    def _build_report_from_cached(
        self,
        cached: CachedResult,
        cache_key: str,
        hit: bool
    ) -> ReplayReport:
        """Build a replay report from a cached result."""
        report = ReplayReport(
            cache_hit=hit,
            was_replayed=hit,
            cache_key=cache_key,
            output=cached.output,
            error=cached.error,
            duration_ms=cached.duration_ms,
            annotations=dict(cached.annotations) if hit else {},
        )

        # Validate contract if schema present
        if cached.bundle.contract_schema and cached.output is not None:
            valid, violations = ContractValidator.validate(
                cached.output, cached.bundle.contract_schema, cached.bundle
            )
            report.contract_valid = valid
            report.contract_violations = violations
            if not valid:
                self._stats["contract_violations"] += 1

        # Add annotations from cached result if fresh execution
        if not hit:
            report.annotations = dict(cached.annotations)

        return report

    def get_stats(self) -> dict[str, int]:
        """Get cache statistics."""
        return dict(self._stats)


# ============================================================
# Helper Functions
# ============================================================

def _sort_dict(d: dict) -> dict:
    """Sort dictionary keys recursively for canonical JSON representation."""
    return {k: _sort_dict(v) if isinstance(v, dict) else v for k, v in sorted(d.items())}


def load_bundle(path: Path) -> ToolCallBundle:
    """Load a tool call bundle from JSON file."""
    with open(path) as f:
        data = json.load(f)
    return ToolCallBundle.from_dict(data)


def save_report(report: ReplayReport, path: Path | None = None) -> None:
    """Save replay report to file or stdout."""
    report_dict = report.to_dict()

    if path:
        with open(path, "w") as f:
            json.dump(report_dict, f, indent=2)
    else:
        print(json.dumps(report_dict, indent=2))


def get_env_fingerprint() -> dict[str, str]:
    """Generate a fingerprint of the current execution environment."""
    import os
    import platform
    import sys

    fp = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "model": os.environ.get("BIOMIMICRY_LLM_MODEL", ""),
        "backend": os.environ.get("BIOMIMICRY_LLM_BACKEND", ""),
    }

    for var in ["OPENAI_API_KEY", "OPENROUTER_API_KEY"]:
        val = os.environ.get(var, "")
        if val:
            fp[var] = "***REDACTED***"

    return fp


def annotate_replay_bundle(
    bundle: ToolCallBundle,
    cached_result: CachedResult,
    contract_violations: list[str] | None = None
) -> dict[str, Any]:
    """
    Create annotation metadata for replay bundles (for integration with other tools).

    Args:
        bundle: The original tool call bundle
        cached_result: The cached execution result
        contract_violations: Any contract violations found

    Returns:
        Dictionary of annotation metadata
    """
    return {
        "replay_annotation": {
            "tool_name": bundle.tool_name,
            "spec_version": bundle.tool_spec_version,
            "cached_at": cached_result.cached_at,
            "original_duration_ms": cached_result.duration_ms,
            "contract_violations": contract_violations or [],
            "execution_context_hash": hashlib.sha256(
                json.dumps(bundle.execution_context, sort_keys=True).encode()
            ).hexdigest()[:8],
        }
    }


# ============================================================
# CLI Commands
# ============================================================

def cmd_record(args: argparse.Namespace) -> int:
    """Record mode: Execute tools and cache results."""
    bundle_path = Path(args.bundle)
    if not bundle_path.exists():
        print(f"Error: Bundle not found: {bundle_path}", file=sys.stderr)
        return 1

    try:
        bundle = load_bundle(bundle_path)
    except Exception as e:
        print(f"Error loading bundle: {e}", file=sys.stderr)
        return 1

    cache_dir = Path(args.cache_dir)
    tool_path = Path(args.tool_path) if args.tool_path else None
    replay_cache = ReplayCache(cache_dir, mode="record")
    replay_cache.tool_loader = ToolLoader(tool_path, mock_mode=args.mock)

    # Add fresh context if requested
    if args.add_context:
        bundle.execution_context.update(get_env_fingerprint())

    report = replay_cache.process_bundle(bundle)

    # Add annotations if requested
    if args.annotate:
        report.annotations.update(
            annotate_replay_bundle(
                bundle,
                CachedResult(
                    bundle=bundle,
                    output=report.output,
                    error=report.error,
                    duration_ms=report.duration_ms,
                    cached_at=datetime.now(timezone.utc).isoformat(),
                    cache_key=report.cache_key,
                ),
                report.contract_violations if report.contract_valid is False else None
            )
        )

    save_report(report, Path(args.output) if args.output else None)

    if report.error:
        print(f"Error during execution: {report.error}", file=sys.stderr)
        return 1
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """Replay mode: Use cached results only (fail on cache miss)."""
    bundle_path = Path(args.bundle)
    if not bundle_path.exists():
        print(f"Error: Bundle not found: {bundle_path}", file=sys.stderr)
        return 1

    try:
        bundle = load_bundle(bundle_path)
    except Exception as e:
        print(f"Error loading bundle: {e}", file=sys.stderr)
        return 1

    cache_dir = Path(args.cache_dir)
    replay_cache = ReplayCache(cache_dir, mode="replay")

    report = replay_cache.process_bundle(bundle)

    if not report.cache_hit and report.error:
        print(f"Replay failed: {report.error}", file=sys.stderr)
        return 1

    save_report(report, Path(args.output) if args.output else None)
    return 0


def cmd_off(args: argparse.Namespace) -> int:
    """Off mode: Use cache if available, execute if missing."""
    bundle_path = Path(args.bundle)
    if not bundle_path.exists():
        print(f"Error: Bundle not found: {bundle_path}", file=sys.stderr)
        return 1

    try:
        bundle = load_bundle(bundle_path)
    except Exception as e:
        print(f"Error loading bundle: {e}", file=sys.stderr)
        return 1

    cache_dir = Path(args.cache_dir)
    tool_path = Path(args.tool_path) if args.tool_path else None
    replay_cache = ReplayCache(cache_dir, mode="off")
    replay_cache.tool_loader = ToolLoader(tool_path, mock_mode=args.mock)

    # Add context if requested
    if args.add_context:
        bundle.execution_context.update(get_env_fingerprint())

    report = replay_cache.process_bundle(bundle)
    save_report(report, Path(args.output) if args.output else None)

    if report.cache_hit:
        print(f"Cache hit - replayed result", file=sys.stderr)
    else:
        print(f"Cache miss - executed tool", file=sys.stderr)
    return 0


def cmd_key(args: argparse.Namespace) -> int:
    """Generate cache key for a bundle."""
    bundle_path = Path(args.bundle)
    if not bundle_path.exists():
        print(f"Error: Bundle not found: {bundle_path}", file=sys.stderr)
        return 1

    try:
        bundle = load_bundle(bundle_path)
    except Exception as e:
        print(f"Error loading bundle: {e}", file=sys.stderr)
        return 1

    cache_key = CacheKeyGenerator.generate(bundle, include_context=not args.ignore_context)
    print(cache_key)
    return 0


def cmd_invalidate(args: argparse.Namespace) -> int:
    """Invalidate a cache entry by key."""
    cache_dir = Path(args.cache_dir)
    replay_cache = ReplayCache(cache_dir, mode="off")

    if replay_cache.cache.invalidate(args.cache_key):
        print(f"Invalidated cache entry: {args.cache_key}")
        return 0
    else:
        print(f"Cache key not found: {args.cache_key}", file=sys.stderr)
        return 1


def cmd_stats(args: argparse.Namespace) -> int:
    """Show cache statistics."""
    cache_dir = Path(args.cache_dir)
    replay_cache = ReplayCache(cache_dir, mode="off")

    stats = replay_cache.cache.stats()
    engine_stats = replay_cache.get_stats()

    print(json.dumps({
        **stats,
        **engine_stats,
        "mode": args.mode or "off",
    }, indent=2))
    return 0


def cmd_clear(args: argparse.Namespace) -> int:
    """Clear all cache entries."""
    cache_dir = Path(args.cache_dir)
    replay_cache = ReplayCache(cache_dir, mode="off")

    count = replay_cache.cache.clear()

    # Also remove empty shard directories
    for subdir in cache_dir.iterdir():
        if subdir.is_dir() and subdir.name != "index.json" and not any(subdir.iterdir()):
            try:
                subdir.rmdir()
            except OSError:
                pass

    print(f"Cleared {count} cache entries from {cache_dir}")
    return 0


def cmd_mock(args: argparse.Namespace) -> int:
    """Create a mock tool call bundle for testing."""
    import argparse

    tool_name = args.tool_name
    spec_version = args.spec_version or "v1.0"

    # Parse optional args and kwargs
    input_args = []
    input_kwargs = {}
    if args.args:
        try:
            input_args = json.loads(args.args)
            if not isinstance(input_args, list):
                print("Error: --args must be a JSON array", file=sys.stderr)
                return 1
        except json.JSONDecodeError as e:
            print(f"Error parsing --args: {e}", file=sys.stderr)
            return 1

    if args.kwargs:
        try:
            input_kwargs = json.loads(args.kwargs)
            if not isinstance(input_kwargs, dict):
                print("Error: --kwargs must be a JSON object", file=sys.stderr)
                return 1
        except json.JSONDecodeError as e:
            print(f"Error parsing --kwargs: {e}", file=sys.stderr)
            return 1

    bundle = ToolCallBundle(
        tool_name=tool_name,
        tool_spec_version=spec_version,
        input_args=tuple(input_args),
        input_kwargs=input_kwargs,
        execution_context={},
    )

    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(bundle.to_dict(), f, indent=2)

    cache_key = CacheKeyGenerator.generate(bundle)
    print(f"Created mock bundle: {output_path}")
    print(f"Cache key: {cache_key}")
    print(f"\nTo record with mock tool: python3 main.py record --cache-dir .cache --mock {output_path}")
    print(f"To replay: python3 main.py replay --cache-dir .cache {output_path}")
    return 0


# ============================================================
# Main Entry Point
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Agent Call Replay Cache for deterministic testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Record: execute tool and cache result
  python3 main.py record --cache-dir .cache call_bundle.json

  # Replay: use cached result only (fails if not cached)
  python3 main.py replay --cache-dir .cache call_bundle.json

  # Off: use cache if available, execute if missing
  python3 main.py off --cache-dir .cache call_bundle.json

  # Generate cache key for a bundle
  python3 main.py key call_bundle.json

  # Show cache statistics
  python3 main.py stats --cache-dir .cache

  # Invalidate a specific cache entry
  python3 main.py invalidate --cache-dir .cache abc123def456

  # Clear all cache entries
  python3 main.py clear --cache-dir .cache

  # Create a mock bundle for testing without real tools
  python3 main.py mock my_tool --output bundle.json

  # Record with mock tool (no actual tool needed)
  python3 main.py record --cache-dir .cache --mock bundle.json
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Record command
    record_parser = subparsers.add_parser(
        "record",
        help="Execute tools and cache results",
        description="Always execute tools, storing results in cache"
    )
    record_parser.add_argument("bundle", type=Path, help="Path to tool call bundle JSON")
    record_parser.add_argument("--cache-dir", default=".cache", help="Cache directory (default: .cache)")
    record_parser.add_argument("--output", "-o", type=str, help="Output report JSON path")
    record_parser.add_argument("--add-context", action="store_true",
                               help="Add environment fingerprint to bundle before execution")
    record_parser.add_argument("--annotate", action="store_true",
                               help="Annotate replay bundle for integration with other tools")
    record_parser.add_argument("--tool-path", type=str,
                               help="Path to tool implementation module for version hash")
    record_parser.add_argument("--mock", action="store_true",
                               help="Use mock tool mode (simulates tool execution)")
    record_parser.set_defaults(func=cmd_record)

    # Replay command
    replay_parser = subparsers.add_parser(
        "replay",
        help="Use cached results only",
        description="Return cached results, fail if not in cache"
    )
    replay_parser.add_argument("bundle", type=Path, help="Path to tool call bundle JSON")
    replay_parser.add_argument("--cache-dir", default=".cache", help="Cache directory (default: .cache)")
    replay_parser.add_argument("--output", "-o", type=str, help="Output report JSON path")
    replay_parser.set_defaults(func=cmd_replay)

    # Off command
    off_parser = subparsers.add_parser(
        "off",
        help="Use cache if available, execute if missing",
        description="Intelligent mode: cache-first with fallback to execution"
    )
    off_parser.add_argument("bundle", type=Path, help="Path to tool call bundle JSON")
    off_parser.add_argument("--cache-dir", default=".cache", help="Cache directory (default: .cache)")
    off_parser.add_argument("--output", "-o", type=str, help="Output report JSON path")
    off_parser.add_argument("--add-context", action="store_true",
                            help="Add environment fingerprint to bundle before execution")
    off_parser.add_argument("--tool-path", type=str,
                            help="Path to tool implementation module for version hash")
    off_parser.add_argument("--mock", action="store_true",
                            help="Use mock tool mode (simulates tool execution)")
    off_parser.set_defaults(func=cmd_off)

    # Key command
    key_parser = subparsers.add_parser(
        "key",
        help="Generate cache key for a bundle"
    )
    key_parser.add_argument("bundle", type=Path, help="Path to tool call bundle JSON")
    key_parser.add_argument("--ignore-context", action="store_true",
                            help="Ignore execution context in key generation")
    key_parser.set_defaults(func=cmd_key)

    # Invalidate command
    invalidate_parser = subparsers.add_parser(
        "invalidate",
        help="Invalidate a cache entry"
    )
    invalidate_parser.add_argument("cache_key", help="Cache key to invalidate")
    invalidate_parser.add_argument("--cache-dir", default=".cache", help="Cache directory (default: .cache)")
    invalidate_parser.set_defaults(func=cmd_invalidate)

    # Stats command
    stats_parser = subparsers.add_parser(
        "stats",
        help="Show cache statistics"
    )
    stats_parser.add_argument("--cache-dir", default=".cache", help="Cache directory (default: .cache)")
    stats_parser.add_argument("--mode", choices=["record", "replay", "off"],
                              help="Mode to show stats for")
    stats_parser.set_defaults(func=cmd_stats)

    # Clear command
    clear_parser = subparsers.add_parser(
        "clear",
        help="Clear all cache entries"
    )
    clear_parser.add_argument("--cache-dir", default=".cache", help="Cache directory (default: .cache)")
    clear_parser.set_defaults(func=cmd_clear)

    # Mock command
    mock_parser = subparsers.add_parser(
        "mock",
        help="Create a mock bundle for testing without real tools"
    )
    mock_parser.add_argument("tool_name", help="Name of the tool to mock")
    mock_parser.add_argument("--args", type=str, default="[]",
                             help="JSON array of positional arguments (default: [])")
    mock_parser.add_argument("--kwargs", type=str, default="{}",
                             help="JSON object of keyword arguments (default: {})")
    mock_parser.add_argument("--spec-version", type=str,
                             help="Tool spec version (default: v1.0)")
    mock_parser.add_argument("--output", "-o", default="mock_bundle.json",
                             help="Output bundle file path (default: mock_bundle.json)")
    mock_parser.set_defaults(func=cmd_mock)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
