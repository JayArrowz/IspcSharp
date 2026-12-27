#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for name in players npcs; do
    glslc --target-env=vulkan1.3 -O "$name.comp" -o "$name.spv"
    spirv-val --target-env vulkan1.3 "$name.spv"
done
compile() {
    local module="$1" src="$2"
    shift 2
    glslc --target-env=vulkan1.3 -O -I../../../../src/IspcSharp.Vulkan/Shaders "$@" "$src.comp" -o "$module.spv"
    spirv-val --target-env vulkan1.3 "$module.spv"
}
compile clear clear
compile player_changes changes -DPLAYER=1
compile npc_changes changes
compile zones zones
compile resident_players players -DRESIDENT=1
compile resident_npcs npcs -DRESIDENT=1
compile warp_players players -DRESIDENT=1 -DISPC_FULL32 -DISPC_GROUP_SIZE=256 -DINTERLEAVE -DSKIP_EMPTY
compile warp_npcs npcs -DRESIDENT=1 -DISPC_FULL32
