#!/bin/bash
set -euo pipefail

# Build, sign and replace /Applications/Visualize Disk.app.
ROOT="$(CDPATH= cd -- "$(dirname "$0")" && pwd)"
exec "$ROOT/scripts/package-macos.sh" "$@"
