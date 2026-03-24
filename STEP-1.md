# Step 1: Create Cache Utility Core

**File to create:** `main.py`
**Estimated size:** ~200 lines

## Instructions

Write a Python script that implements a cache utility for agent tool calls. The utility should:
1. Accept a tool-call request, tool spec version identifier, and execution context hash as input
2. Generate a stable cache key from these inputs
3. Store/retrieve tool result payloads, stderr/stdout snippets, and metadata
4. Use a simple file-based cache system for persistence
5. Include basic error handling and validation

The script should have a CLI interface with --help documentation.

## Verification

Run: `python3 main.py --help`
