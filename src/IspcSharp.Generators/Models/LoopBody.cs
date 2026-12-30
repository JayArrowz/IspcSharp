namespace IspcSharp.Generators.Models;

/// <summary>The checked gang body and any specialization available for this loop.</summary>
internal sealed record LoopBody(string Checked, ContiguousLoop? Contiguous = null,
    string? Fast = null, string? ByteSum = null, string? Profile = null,
    PackedFilter? Sparse = null, string? Predicate = null, string? Bulk = null, string? WholeRange = null,
    bool UnrollStores = false, string? ThresholdArguments = null, string? Extremum = null, string? Paired = null,
    string? Wide = null);
