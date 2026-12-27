#!/usr/bin/env bash
# Use the same release path for CI validation and publication.
set -euo pipefail
version=${1:?Pass the NuGet version without the v prefix}
out=${2:-artifacts/nuget}
mkdir -p "$out"
out=$(realpath "$out")
for id in IspcSharp IspcSharp.Generators IspcSharp.Vulkan; do
    dotnet pack "src/$id/$id.csproj" -c Release -p:IspcSharpNative=false \
        -p:MinVerVersionOverride="$version" -o "$out"
    package="$out/$id.$version.nupkg"
    test -s "$package"
    # Keep Source Link pinned to the commit without publishing a local branch.
    manifest=$(unzip -p "$package" '*.nuspec')
    if [[ "$manifest" == *' branch="'* || "$manifest" != *"commit=\"$(git rev-parse HEAD)\""* ]]; then
        echo "Unexpected repository metadata in $package" >&2
        exit 1
    fi
done

# Keep the consumer outside the repo and use a fresh package cache so a local
# build or an already installed version cannot mask a missing analyzer or DLL.
demo=$(mktemp -d)
cat > "$demo/Demo.csproj" <<EOF
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net10.0</TargetFramework>
    <LangVersion>14.0</LangVersion>
    <TreatWarningsAsErrors>true</TreatWarningsAsErrors>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="IspcSharp" Version="[$version]" />
    <PackageReference Include="IspcSharp.Generators" Version="[$version]"
                      OutputItemType="Analyzer" ReferenceOutputAssembly="false" PrivateAssets="all" />
    <PackageReference Include="IspcSharp.Vulkan" Version="[$version]" />
  </ItemGroup>
</Project>
EOF
cat > "$demo/Program.cs" <<'EOF'
using System;
using IspcSharp;
using IspcSharp.Vulkan;

float[] input = [-2, 0, 1, 3, 5, 8, 13, 21, 34];
var expected = new float[input.Length];
var actual = new float[input.Length];
Kernels.Scale_Simd(input, expected, 2f, input.Length);
Kernels.Scale_ParallelSimd(input, actual, 2f, input.Length);
if (!expected.AsSpan().SequenceEqual(actual)) throw new Exception("CPU mismatch");

using var gpu = GpuDevice.Create();
using var src = gpu.Upload(input);
using var dst = gpu.Allocate<float>(input.Length);
Kernels.Scale_Gpu(gpu, src, dst, 2f, input.Length);
Array.Clear(actual);
dst.Download(actual);
if (!expected.AsSpan().SequenceEqual(actual)) throw new Exception("Vulkan mismatch");
Console.WriteLine($"{gpu.Name} — {string.Join(", ", actual)}");

public static partial class Kernels
{
    [Spmd(GenerateGpu = true)]
    public static void Scale(float[] src, float[] dst, float gain, int count)
    {
        foreach (int i in Spmd.Range(count))
            dst[i] = src[i] * gain;
    }
}
EOF
cd "$demo"
export NUGET_PACKAGES="$demo/packages"
cat > NuGet.Config <<EOF
<configuration>
  <packageSources>
    <clear />
    <add key="local" value="$out" />
    <add key="nuget" value="https://api.nuget.org/v3/index.json" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="local"><package pattern="IspcSharp" /><package pattern="IspcSharp.*" /></packageSource>
    <packageSource key="nuget"><package pattern="*" /></packageSource>
  </packageSourceMapping>
</configuration>
EOF
dotnet run -c Release
