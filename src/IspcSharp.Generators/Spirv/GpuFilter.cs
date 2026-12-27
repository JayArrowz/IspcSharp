using System;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed record GpuFilter(int Output, int Offset, IOperation Predicate, IOperation Value)
{
    public static GpuFilter? Match(KernelIr ir, SemanticModel model, IMethodSymbol method, IParameterSymbol[] buffers)
    {
        if (ir.Is2D || method.ReturnType.SpecialType != SpecialType.System_Int32 ||
            ir.Prologue.Count != 1 || ir.Prologue[0].Declaration.Variables.Count != 1 ||
            ir.Prologue[0].Declaration.Variables[0].Initializer?.Value is not LiteralExpressionSyntax { Token.Value: int offset } || offset < 0 ||
            ir.Epilogue.Count != 1 || ir.Epilogue[0] is not ReturnStatementSyntax { Expression: IdentifierNameSyntax result })
        {
            return null;
        }

        if (ir.Filter is not { } packed ||
            packed.Cursor != result.Identifier.Text || model.GetOperation(packed.Condition) is not { } predicate ||
            model.GetOperation(packed.Value.Parent!) is not ISimpleAssignmentOperation store)
        {
            return null;
        }

        int index = Array.FindIndex(buffers, p => p.Name == packed.Output);
        return index < 0 ? null : new(index, offset, predicate, store.Value);
    }
}
