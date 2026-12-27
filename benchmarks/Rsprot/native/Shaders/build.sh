#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for name in players npcs; do
    glslc --target-env=vulkan1.3 -O "$name.comp" -o "$name.spv"
    spirv-val --target-env vulkan1.3 "$name.spv"
done
