#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
glslc --target-env=vulkan1.3 -O Segments.comp -o Segments.spv
spirv-val --target-env vulkan1.3 Segments.spv
glslc --target-env=vulkan1.3 -O -DISPC_FULL32 Segments.comp -o Segments32.spv
spirv-val --target-env vulkan1.3 Segments32.spv
