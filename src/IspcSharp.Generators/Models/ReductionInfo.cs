namespace IspcSharp.Generators.Models;

internal sealed record ReductionInfo
{
    public string Name { get; init; } = "";
    public Kind LaneKind { get; init; }
    public ReduceOp Op { get; init; }
}
