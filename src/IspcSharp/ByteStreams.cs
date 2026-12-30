using System;

namespace IspcSharp;

/// <summary>Ordered stream operations. Use constant byte settings in a Spmd kernel
/// to specialize the SIMD and GPU entry points.</summary>
public static class ByteStreams
{
    /// <summary>Remove any of four bytes outside quoted regions. An odd run of
    /// escapes suppresses the next quote. Delimiters are retained. The output
    /// must hold the input and may start at the same address. Set exact to
    /// false to let the generated SIMD kernel use the output suffix as scratch.</summary>
    public static int FilterQuoted(ReadOnlySpan<byte> input, Span<byte> output, byte quote, byte escape,
        byte a, byte b, byte c, byte d, bool exact = true)
    {
        _ = exact; // The scalar reference always uses exact stores.
        if (quote == escape || a == quote || b == quote || c == quote || d == quote ||
            a == escape || b == escape || c == escape || d == escape)
        {
            throw new ArgumentException("Use distinct delimiters outside the removal set.");
        }

        if (output.Length < input.Length || (input.Overlaps(output, out int offset) && offset != 0))
            throw new ArgumentException("Use a separate full-size buffer or filter in place.");
        bool inside = false, escaped = false;
        int written = 0;
        foreach (byte value in input)
        {
            if (!escaped && value == quote)
                inside = !inside;
            escaped = !escaped && value == escape;
            if (inside || (value != a && value != b && value != c && value != d))
                output[written++] = value;
        }

        return written;
    }

    /// <summary>Copy the longest ASCII prefix at or above minimum, stopping before
    /// either excluded byte or any non-ASCII code unit. Return the bytes copied.</summary>
    public static int CopyAscii(ReadOnlySpan<short> input, Span<byte> output, byte minimum, byte exceptA, byte exceptB)
    {
        if (output.Length < input.Length)
            throw new ArgumentException("Use a full-size buffer.");
        int i = 0;
        for (; i < input.Length; i++)
        {
            short value = input[i];
            if (value < minimum || value >= 128 || value == exceptA || value == exceptB)
                break;
            output[i] = (byte)value;
        }

        return i;
    }
}
