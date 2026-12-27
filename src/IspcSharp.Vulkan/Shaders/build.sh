#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
glslc --target-env=vulkan1.3 -O Segments.comp -o Segments.spv
spirv-val --target-env vulkan1.3 Segments.spv
