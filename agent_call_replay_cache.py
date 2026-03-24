import hashlib
import json
import os
from typing import Any, Dict, Optional, Union

class AgentCallReplayCache:
    def __init__(self, cache_dir: str = ".agent_replay_cache"):
        """Initialize the replay cache with a cache directory."""
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.replay_only = False

    @staticmethod
    def generate_context_hash(env_vars: Optional[Dict[str, str]] = None,
                           model_id: Optional[str] = None,
                           random_seed: Optional[int] = None) -> str:
        """
        Generate a stable context hash from environment variables and other context.

        Args:
            env_vars: Dictionary of environment variables to include
            model_id: LLM model ID to include
            random_seed: Random seed to include

        Returns:
            A stable SHA-256 hash representing the context
        """
        # Start with a stable base
        context_components = []

        # Add environment variables (sorted for stability)
        if env_vars:
            env_str = json.dumps(env_vars, sort_keys=True)
            context_components.append(f"env:{env_str}")

        # Add model ID if provided
        if model_id:
            context_components.append(f"model:{model_id}")

        # Add random seed if provided
        if random_seed is not None:
            context_components.append(f"seed:{random_seed}")

        # Generate hash of all components
        context_str = "_".join(context_components)
        return hashlib.sha256(context_str.encode()).hexdigest()

    def clear_cache(self) -> None:
        """Clear all cached executions."""
        for file in os.listdir(self.cache_dir):
            file_path = os.path.join(self.cache_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)

    @staticmethod
    def list_cache_entries(cache_dir: str = ".agent_replay_cache") -> list:
        """List all cache entries in the cache directory."""
        return [f for f in os.listdir(cache_dir) if f.endswith('.json')]

    @staticmethod
    def cache_entry_exists(cache_key: str, cache_dir: str = ".agent_replay_cache") -> bool:
        """Check if a specific cache entry exists."""
        cache_path = os.path.join(cache_dir, f"{cache_key}.json")
        return os.path.exists(cache_path)

    def generate_cache_key(
        self,
        tool_call: Dict[str, Any],
        spec_version: str,
        context_hash: str
    ) -> str:
        """
        Generate a stable cache key from tool call, spec version, and context hash.

        Args:
            tool_call: The tool call dictionary
            spec_version: Tool spec version identifier
            context_hash: Context hash from environment/model/seed

        Returns:
            A stable cache key string
        """
        # Create a stable representation of the tool call
        tool_call_str = json.dumps(tool_call, sort_keys=True)

        # Combine all components and hash them
        combined = f"{tool_call_str}|{spec_version}|{context_hash}"
        return hashlib.sha256(combined.encode()).hexdigest()

    def store_result(
        self,
        cache_key: str,
        result: Any,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Store execution result and metadata in the cache.

        Args:
            cache_key: Cache key from generate_cache_key
            result: The execution result to store
            metadata: Optional metadata (tool spec version, context hash, etc.)
        """
        # Ensure metadata includes tool spec version and context hash if available
        metadata = metadata or {}

        # Extract spec version and context hash from cache key if not in metadata
        # This provides backward compatibility with older cache entries
        if "spec_version" not in metadata and "_" in cache_key:
            # Try to extract from cache key format if it was encoded
            try:
                # Cache key format: sha256(tool_name + input + context_hash + _spec_version)
                # We can't easily extract the spec version from the hash,
                # but we can ensure it's in the metadata for new entries
                pass
            except Exception:
                # If extraction fails, just store what we have
                pass

        cache_item = {
            "result": result,
            "metadata": metadata
        }

        cache_path = os.path.join(self.cache_dir, f"{cache_key}.json")
        with open(cache_path, "w") as f:
            json.dump(cache_item, f, indent=2)

    def get_result(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve stored result from cache.

        Args:
            cache_key: Cache key to look up

        Returns:
            The cached result and metadata, or None if not found
        """
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.json")
        if not os.path.exists(cache_path):
            return None

        with open(cache_path, "r") as f:
            return json.load(f)

    def create_replay_bundle(self, cache_key: str) -> Dict[str, Any]:
        """
        Create a comprehensive replay bundle for integration with testing artifacts.

        This includes the original tool call, result, metadata, and any additional
        information needed for deterministic testing and debugging.

        Args:
            cache_key: Cache key to look up

        Returns:
            A comprehensive replay bundle dictionary
        """
        cached = self.get_result(cache_key)
        if cached is None:
            raise ValueError(f"No cache entry found for key: {cache_key}")

        # Extract metadata
        metadata = cached.get("metadata", {})
        spec_version = metadata.get("spec_version")
        context_hash = metadata.get("context_hash")

        # Create comprehensive bundle
        bundle = {
            "cache_key": cache_key,
            "tool_call": cached.get("tool_call", {}),
            "result": cached.get("result", {}),
            "metadata": {
                "spec_version": spec_version,
                "context_hash": context_hash,
                "timestamp": metadata.get("timestamp", None),
                "execution_env": metadata.get("execution_env", {})
            }
        }

        return bundle

    def replay_only_mode(self, enabled: bool = True) -> None:
        """
        Toggle replay-only mode.

        In replay-only mode, the cache will raise an error if a tool call
        is not found in the cache, preventing any live tool execution.
        """
        self.replay_only = enabled

    def execute_with_replay(
        self,
        tool_call: Dict[str, Any],
        spec_version: str,
        context_hash: str,
        execute_fn: callable,
        **execute_kwargs
    ) -> Any:
        """
        Execute a tool call with replay cache support.

        Args:
            tool_call: The tool call dictionary
            spec_version: Tool spec version identifier
            context_hash: Context hash from environment/model/seed
            execute_fn: Function to execute the actual tool (if not in replay-only mode)
            **execute_kwargs: Additional arguments for execute_fn

        Returns:
            The execution result (from cache or live execution)
        """
        cache_key = self.generate_cache_key(tool_call, spec_version, context_hash)
        cached = self.get_result(cache_key)

        if cached is not None:
            print(f"Replaying cached result for {cache_key}")
            return cached["result"]

        if self.replay_only:
            raise RuntimeError(f"Replay-only mode enabled, but no cache entry found for {cache_key}")

        # Execute the tool and store the result
        result = execute_fn(**execute_kwargs)
        metadata = {
            "spec_version": spec_version,
            "context_hash": context_hash
        }
        self.store_result(cache_key, result, metadata)

        return result