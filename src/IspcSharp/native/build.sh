#!/usr/bin/env bash
# Pass the directory containing the managed application or test assembly.
set -euo pipefail
out=${1:?expected output directory}
mkdir -p "$out"
src="$(dirname "$0")/kernels.c"
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) flags=(-shared); cc=${CC:-gcc}; ext=so ;;
    Linux-aarch64) flags=(-shared -march=armv8.2-a+fp16); cc=${CC:-cc}; ext=so ;;
    Darwin-arm64) flags=(-dynamiclib -march=armv8.2-a+fp16); cc=${CC:-clang}; ext=dylib ;;
    *) echo "Native kernels require Linux x64/arm64 or macOS arm64" >&2; exit 1 ;;
esac
"$cc" -std=gnu11 -O3 -Wall -Wextra -Werror -fPIC "${flags[@]}" "$src" -o "$out/libispcsharp_cpu.$ext"
