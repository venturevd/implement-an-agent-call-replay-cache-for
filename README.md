# Agent Call Replay Cache for Deterministic Testing

A memoization layer for agent tool calls that provides deterministic, repeatable testing by caching tool execution results based on tool spec version and execution context.

## Quick Start

```bash
# Create a mock bundle for testing (no real tool needed)
python3 main.py mock my_tool --output bundle.json

# Record: execute and cache
python3 main.py record --cache-dir .cache --mock bundle.json

# Replay: use cached result (deterministic verification)
python3 main.py replay --cache-dir .cache bundle.json

# Clear cache
python3 main.py clear --cache-dir .cache
```

## Features

- **Three operation modes**:
  - `record`: Always execute tools and cache results
  - `replay`: Use cached results only (fails on cache miss)
  - `off`: Use cache if available, execute if missing (fallback)

- **Stable cache keys**: Deterministic SHA256 hashes based on tool name, spec version, arguments, and execution context

- **File-based persistence**: Simple directory-based cache with sharding and atomic writes

- **Contract validation**: Optional JSON schema validation of tool outputs

- **Replay annotations**: Metadata for integration with other testing tools

- **Statistics**: Cache hit/miss tracking and size monitoring

## Installation

No external dependencies - uses Python 3 standard library only.

```bash
# No installation needed - just run directly
python3 main.py --help
```

## Usage

### Basic Commands

```bash
# Show help
python3 main.py --help

# Record mode: execute and cache
python3 main.py record --cache-dir .cache call_bundle.json

# Replay mode: use cached result only (fails if not cached)
python3 main.py replay --cache-dir .cache call_bundle.json

# Off mode: cache-first with fallback to execution
python3 main.py off --cache-dir .cache call_bundle.json

# Generate cache key for a bundle
python3 main.py key call_bundle.json

# Show cache statistics
python3 main.py stats --cache-dir .cache

# Invalidate a specific cache entry
python3 main.py invalidate --cache-dir .cache abc123def456

# Clear all cache entries
python3 main.py clear --cache-dir .cache
```

### Bundle Format

The tool accepts JSON files in this format:

```json
{
  "tool_name": "my_tool",
  "tool_spec_version": "v1.0.0",
  "input_args": ["arg1", "arg2"],
  "input_kwargs": {
    "param1": "value1",
    "param2": 42
  },
  "execution_context": {
    "model": "gpt-4",
    "seed": "12345",
    "env": "test"
  },
  "contract_schema": {
    "type": "object",
    "properties": {
      "result": {"type": "string"},
      "status": {"type": "string"}
    },
    "required": ["result", "status"]
  }
}
```

### Output Report Format

```json
{
  "cache_hit": true,
  "was_replayed": true,
  "cache_key": "abc123def456789ab",
  "duration_ms": 125,
  "output": {
    "result": "success",
    "status": "complete"
  },
  "contract_valid": true,
  "contract_violations": [],
  "annotations": {
    "replay_annotation": {
      "tool_name": "my_tool",
      "spec_version": "v1.0.0",
      "cached_at": "2025-03-24T10:30:00Z",
      "execution_context_hash": "a1b2c3d4"
    }
  }
}
```

## Integration with Other Tools

### With `create-a-tool-execution-replay-different`

The `--annotate` flag adds replay bundle metadata that can be used for cross-tool integration:

```bash
python3 main.py record --cache-dir .cache --annotate bundle.json -o annotated_replay.json
```

The `annotations.replay_annotation` field contains:
- `tool_name`: Name of the tool that was executed
- `spec_version`: Tool spec version identifier
- `cached_at`: When the result was cached
- `original_duration_ms`: Execution time of cached result
- `contract_violations`: List of any contract violations (if contract_schema provided)
- `execution_context_hash`: Hash of the execution context for traceability

### With `implement-a-tool-call-contract-linter`

Pass a `contract_schema` in the bundle to enable automatic output validation. The replay report will include `contract_valid` and `contract_violations` fields.

## Examples

### Testing Without Real Tools (Mock Mode)

The mock mode lets you test the entire cache workflow without implementing actual tools:

```bash
# Create a mock bundle for testing
python3 main.py mock test_tool \
  --args '["input1", "input2"]' \
  --kwargs '{"param": "value"}' \
  --output test_bundle.json

# Record with mock: executes simulated tool and caches result
python3 main.py record --cache-dir .cache --mock test_bundle.json

# Replay: uses cached mock result (no execution)
python3 main.py replay --cache-dir .cache test_bundle.json

# Off mode with mock: uses cache if available
python3 main.py off --cache-dir .cache --mock test_bundle.json
```

The mock tool returns predictable output:
```json
{
  "mock_result": true,
  "tool_name": "test_tool",
  "args": ["input1", "input2"],
  "kwargs": {"param": "value"}
}
```

### Example 1: Record and Replay a Tool Execution

```bash
# Create a sample bundle for a weather tool
cat > weather_bundle.json << 'EOF'
{
  "tool_name": "get_weather",
  "tool_spec_version": "v1.0.0",
  "input_args": [],
  "input_kwargs": {"city": "San Francisco"},
  "execution_context": {"model": "gpt-4"}
}
EOF

# Record: execute and cache
python3 main.py record --cache-dir .cache weather_bundle.json -o record_report.json

# Replay: use cached result
python3 main.py replay --cache-dir .cache weather_bundle.json -o replay_report.json
EOF
```

### Example 2: Testing with Deterministic Results

```bash
# In your test, create a bundle with specific context
python3 main.py off --cache-dir .cache --add-context test_bundle.json -o result.json

# Check if cache was hit (for test assertions)
python3 -c "import json; r=json.load(open('result.json')); assert r['cache_hit'] == True"
```

### Example 3: Cache Key Generation for CI/CD

```bash
# Generate stable key for a given bundle
CACHE_KEY=$(python3 main.py key build_bundle.json)

# Use in CI to decide cache restoration
if [ -f ".cache/${CACHE_KEY:0:2}/${CACHE_KEY}.json" ]; then
    echo "Cache hit - restoring..."
else
    echo "Cache miss - rebuilding..."
fi
```

## Data Structures

### `ReplayCache`

Main engine class. Can be used as a library:

```python
from replay_cache import ReplayCache, ToolCallBundle

cache = ReplayCache(Path(".cache"), mode="off")
bundle = ToolCallBundle.from_dict({
    "tool_name": "my_tool",
    "tool_spec_version": "v1.0.0",
    "input_kwargs": {"query": "test"}
})
report = cache.process_bundle(bundle)
print(f"Cache hit: {report.cache_hit}")
print(f"Output: {report.output}")
```

### `CacheKeyGenerator`

Standalone cache key generation:

```python
from replay_cache import CacheKeyGenerator, ToolCallBundle

bundle = ToolCallBundle(tool_name="my_tool", tool_spec_version="v1")
key = CacheKeyGenerator.generate(bundle)  # 16-char hex
```

### `ContractValidator`

Standalone schema validation:

```python
from replay_cache import ContractValidator

schema = {
    "type": "object",
    "properties": {"result": {"type": "string"}},
    "required": ["result"]
}
valid, violations = ContractValidator.validate({"result": "ok"}, schema, bundle)
```

## Cache Structure

```
.cache/
├── index.json          # Cache index (metadata)
├── ab/                 # Shard directory (first 2 chars of key)
│   ├── abc123...json  # Cache entry file
│   └── def456...json
├── 12/
│   └── 123abc...json
└── ...
```

## Testing Determinism

To ensure deterministic cache keys:

1. **Tool spec version** should be a stable identifier (git hash, semantic version)
2. **Execution context** should include seed values and model identifiers
3. **Arguments** should be serializable to JSON consistently
4. **No side effects** in tools producing the same output given same inputs

## Limitations

- Cache entries don't expire automatically (use `invalidate` or `clear`)
- Large outputs are stored as-is - monitor disk usage
- Cache key generation assumes arguments are JSON-serializable
- No locking for concurrent access (single-process use)
