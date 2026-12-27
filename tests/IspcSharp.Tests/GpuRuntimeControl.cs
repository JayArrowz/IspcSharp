using System;
using Microsoft.CodeAnalysis;

namespace IspcSharp.Tests;

internal sealed partial class RuntimeExample
{
    public bool IsCompact => IsGrid && Name.EndsWith("Compact", StringComparison.Ordinal);
    public bool IsScatter => Name == "Scatter";
    public bool IsGrid => Owner == "Spmd" && Name.Contains("2D", StringComparison.Ordinal);
    public bool IsRange => Owner == "Spmd" && Name.StartsWith("Range", StringComparison.Ordinal);
    public bool WidthIndependent => IsRange || IsGrid || Owner == "SpmdContext" ||
        (Owner == "Spmd" && Name is "Foreach" or "ParallelForeach");

    private string Driver(string signature)
    {
        if (IsRange)
        {
            if (IsGrid)
            {
                return signature + "(int[] b0, int n, int h) { foreach (var (x,y) in Spmd." + Name +
                    "(n,h)) { int i = (y * n) + x; b0[i] = (i * 7) + 3; } }\n";
            }

            string bounds = ((IMethodSymbol)member).Parameters.Length == 2 ? "3, n" : "n";
            return signature + "(int[] b0, int n) { foreach (int i in Spmd.Range(" + bounds + ")) b0[i] = (i * 7) + 3; }\n";
        }

        if (IsGrid)
        {
            string body = Name == "Foreach2DCompact"
                ? "(x,y,m) => { Memory.Scatter(b0, (y * n) + x, (x * 7) + y, m); }"
                : "(in c,y) => { ((c.Index * 7) + y).StoreMasked(b0, (y * n) + c.Base, c.Active); }";
            return signature + "(int[] b0, int n, int h) => Spmd." + Name + "(n,h," + body + ");\n";
        }

        string args = "";
        for (int i = 0; i < Buffers.Count; i++)
            args += $"{Buffers[i].Element}[] b{i}, ";
        string call = Owner == "Spmd" && Name == "Foreach" ? "Foreach" : "ParallelForeach";
        string chunk = call == "Foreach" ? "" : ", 1";
        return $"{signature}({args}int n) => Spmd.{call}(n, (in c) => {{ {_body} }}{chunk});\n";
    }

    private void Control()
    {
        if (IsGrid || IsRange)
        {
            _ = Bind("int", "VInt");
            return;
        }

        if (Owner == "SoaFloat3")
        {
            _body = $"var x = {Input("VFloat", 0)}; var z = SoaFloat3.Dot((x, x, VFloat.One), (x, VFloat.One, x));";
            Store("VFloat", "z");
        }
        else if (Owner == "SpmdContext" || Name is "Foreach" or "ParallelForeach")
        {
            _body = "var local = new SpmdContext(c.Base, c.Active, c.IsFullGang); " +
                "(local.Index + (local.IsFullGang ? 3 : 5)).StoreMasked(" + Bind("int", "VInt") + ", c.Base, local.Active);";
        }
        else if (Owner == "LoopState" || Name == "While")
        {
            _body = """
                var y = VInt.Zero;
                _ = Spmd.While(c.Active, running => running & (y < 3), (ref s) =>
                {
                    y = y.Blend(s.Active, y + 1);
                    s.Continue(y < 2);
                    s.Return(VInt.Eq(VInt.ProgramIndex & 1, 0));
                    s.Break(y > 2);
                    y = y.Blend(s.Returned, 7);
                    y = y.Blend(s.Exited & !s.Returned, 9);
                }, 6);
                """;
            Store("VInt", "y");
        }
        else if (Name == "If")
        {
            _body = "var y = VInt.Zero; Spmd.If(c.Active, VInt.Eq(c.Index & 1, 0), m => y = y.Blend(m, 7), m => y = y.Blend(m, 3));";
            Store("VInt", "y");
        }
        else if (Owner is "UniqueKeys" or "ActiveLanes" || Name is "ForeachUnique" or "ForeachActive")
        {
            string collection = Owner switch
            {
                "UniqueKeys" => "new UniqueKeys(c.Index & 1, c.Active)",
                "ActiveLanes" => "new ActiveLanes(0x8000000000000005UL)",
                _ when Name == "ForeachActive" => $"Spmd.ForeachActive({((IMethodSymbol)member).Parameters[0].Type.Name}.FirstN(2))",
                _ when ((IMethodSymbol)member).Parameters.Length == 1 => "Spmd.ForeachUnique(c.Index & 1)",
                _ => "Spmd.ForeachUnique(c.Index & 1, c.Active)"
            };
            _body = "int total = 3;";
            _body += Owner == "UniqueKeys" || Name == "ForeachUnique"
                ? $"foreach (var (key, mask) in {collection}) total += mask.Any() ? key + 5 : -1;"
                : $"foreach (int i in {collection}) total += i + 1;";
            Scalar("int", "total");
        }
        else if (member is IPropertySymbol property)
        {
            Save(property.Type, "Spmd." + Name);
        }
        else
        {
            Expression();
        }
    }
}
