using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using IspcSharp.Generators.Contexts;
using IspcSharp.Generators.Exceptions;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>
/// Walks the scalar loop body and emits equivalent masked-vector code, tracking whether
/// each expression is float-lane (VFloat) or int-lane (VInt).
///
/// Core lowering rules:
///   float/int local       -> VFloat / VInt
///   buf[i]                -> VFloat.Load / VInt.Load  (contiguous gang access)
///   buf[i] = e            -> Store, or masked read-modify-write inside divergent flow
///   if (c) A else B       -> mask m = c; writes in A blended by m, in B by !m
///   while (c) { A }       -> VMask loop = c &amp; outer; while (loop.Any()) { A@loop; loop &amp;= c; }
///   acc += e (reduction)  -> __red_acc += Select(mask, e, 0)
///   (float)x / (int)x     -> lane conversions
/// </summary>
internal sealed class VectorBodyEmitter
{
    private readonly string _loopVar;
    private readonly string? _profile;
    private readonly bool _compact;
    private readonly string? _packedCursor;

    private string GatherMask => _profile == null ? _exprMask ?? MTAll : $"{_profile}.Gather({_exprMask ?? MTAll})";
    private string ScatterMask(string? mask) => _profile == null ? mask ?? MTAll : $"{_profile}.Scatter({mask ?? MTAll})";
    private readonly Dictionary<string, ParamInfo> _params;
    private readonly HashSet<string> _uniformPreLocals;
    private readonly Dictionary<string, Kind> _preLocalKinds;
    private readonly Dictionary<string, Kind> _locals = [];

    /// <summary>
    /// Int lane locals that are affine functions of the loop variable with unit stride:
    /// 'int even = i + k;' → at lane l, even = (i + __i) + l. Maps name → the uniform base
    /// offset ("i", "i + half", "0", …). Indexing such a local (real[even]) lowers to a
    /// contiguous Load/Store at __i + offset instead of a gather/scatter.
    /// </summary>
    private readonly Dictionary<string, string> _affineOffset = [];

    /// <summary>
    /// Lane locals declared with a narrow C# type (byte/sbyte/short/ushort). They live in int
    /// lanes, so every implicit narrowing C# performs on them (compound assignment, ++/--) has
    /// to be re-applied explicitly. Maps name → declared type.
    /// </summary>
    private readonly Dictionary<string, string> _narrowLocals = [];

    /// <summary>
    /// The first buffer written with a non-temporal store at the gang base, or null. The loop
    /// driver peels scalar iterations until this buffer is vector-aligned, since non-temporal
    /// stores only take effect on an aligned destination.
    /// </summary>
    public string? StreamingTarget { get; private set; }

    private readonly Dictionary<string, ReductionInfo> _reductions;
    private readonly bool _d;                       // double-lane kernel (VDouble/VMaskD gangs)
    private readonly bool _l;                       // long-lane kernel (VLong/VMaskD gangs)
    private readonly ContiguousLoop? _contiguous;
    private readonly string? _countdown;
    private readonly bool _fullLanePrefix;
    private readonly bool _streaming;               // emit non-temporal stores ([Spmd(Streaming=true)])
    private bool Wide => _d || _l;                  // 64-bit gang (double or long)

    /// <summary>
    /// Blittable structs (by name) and [SpmdFunction] helpers (by name), plus the struct-typed
    /// locals/params in scope (local name → struct type name).
    /// </summary>
    private readonly IReadOnlyDictionary<string, StructInfo> _structs;
    private readonly IReadOnlyDictionary<string, FunctionInfo> _functions;

    /// <summary>
    /// The <c>const</c> / <c>static readonly</c> scalars this body reads, keyed by both the name
    /// as written and its fully qualified form (the generator rewrites the method to the latter
    /// before emission; the analyzer runs on the unrewritten syntax). Each one is uniform, so a
    /// use inside a vector expression is a broadcast.
    /// </summary>
    private readonly IReadOnlyDictionary<string, ConstInfo> _consts;
    private readonly Dictionary<string, string> _structLocals = [];
    private Kind _retKind;
    private string? _retStruct;
    private int _maskCounter;
    private readonly Stack<LoopContext> _loopStack = new();

    /// <summary>
    /// The execution mask governing the expression currently being lowered. Integer
    /// division uses it to substitute 1 into inactive lanes' divisors so masked-off
    /// lanes can't raise DivideByZeroException (both branch sides always execute).
    /// </summary>
    private string? _exprMask;

    /// <summary>
    /// A <c>(byte)</c>/<c>(short)</c> cast that is the whole right-hand side of a store into a
    /// buffer of that same type. The narrowing store truncates each lane anyway, so wrapping the
    /// value first (a mask, or two shifts) would be done twice; this cast is lowered as <c>(int)</c>.
    /// </summary>
    private CastExpressionSyntax? _redundantNarrowCast;
    public List<Diagnostic> Diagnostics { get; } = [];
    private void Warn(DiagnosticDescriptor d, SyntaxNode at, string arg)
        => Diagnostics.Add(Diagnostic.Create(d, at.GetLocation(), arg));

    /// <summary>
    /// Mask type names, 64-bit (double/long) kernels use the 64-bit-lane mask.
    /// </summary>
    private string MT => Wide ? "VMaskD" : "VMask";
    private string MTAll => Wide ? "VMaskD.All" : "VMask.All";
    private string MTNone => Wide ? "VMaskD.None" : "VMask.None";
    private Kind LaneFloatKind => _l ? Kind.L : _d ? Kind.D : Kind.F;
    private string IntT => _l ? "VLong" : "VInt";
    private string VType(Kind k) => SpmdGenerator.VType(k, _d, _l);
    private string SelectOf(Kind k) => SpmdGenerator.VType(k, _d, _l) + ".Select";

    public VectorBodyEmitter(
        string loopVar,
        List<ParamInfo> parameters,
        HashSet<string> uniformPreLocals,
        Dictionary<string, Kind> preLocalKinds,
        List<ReductionInfo> reductions,
        bool doubleMode,
        bool longMode,
        IReadOnlyDictionary<string, StructInfo> structs,
        IReadOnlyDictionary<string, FunctionInfo> functions,
        IReadOnlyDictionary<string, ConstInfo> consts,
        bool streaming = false,
        ContiguousLoop? contiguous = null,
        string? profile = null, string? compactRow = null, string? packedCursor = null, bool fullLanePrefix = false, string? countdown = null)
    {
        _profile = profile;
        _packedCursor = packedCursor;
        _compact = compactRow != null;
        _countdown = countdown;
        _fullLanePrefix = _compact || fullLanePrefix;
        if (compactRow != null)
        {
            _locals[loopVar] = Kind.I;
            _locals[compactRow] = Kind.I;
        }

        _contiguous = contiguous;
        _loopVar = loopVar;
        _consts = consts;
        _params = parameters.ToDictionary(p => p.Name, p => p);
        _uniformPreLocals = uniformPreLocals;
        _preLocalKinds = preLocalKinds;
        _reductions = reductions.ToDictionary(r => r.Name);
        _d = doubleMode;
        _l = longMode;
        _streaming = streaming;
        _structs = structs;
        _functions = functions;
        foreach (var p in parameters)
        {
            if (p.IsStructBuffer)
                _structBuffers[p.Name] = p.StructType!;
        }
    }

    /// <summary>
    /// Function mode: lower a pure [SpmdFunction] body (float/int gang, no loop, unmasked).
    /// </summary>
    public VectorBodyEmitter(
        IReadOnlyDictionary<string, StructInfo> structs,
        IReadOnlyDictionary<string, FunctionInfo> functions,
        Dictionary<string, Kind> paramLocals,
        Dictionary<string, string> paramStructs,
        IReadOnlyDictionary<string, ConstInfo> consts)
    {
        _loopVar = "";
        _params = [];
        _uniformPreLocals = [];
        _preLocalKinds = [];
        _reductions = [];
        _structs = structs;
        _functions = functions;
        _consts = consts;
        foreach (var kv in paramLocals)
            _locals[kv.Key] = kv.Value;
        foreach (var kv in paramStructs)
            _structLocals[kv.Key] = kv.Value;
    }

    /// <summary>
    /// Lower a [SpmdFunction] body to <c>return</c> the varying result.
    /// </summary>
    public string EmitFunctionBody(MethodDeclarationSyntax method, string indent)
    {
        string ret = method.ReturnType.ToString().Trim();
        if (_structs.TryGetValue(ret, out var rs))
            _retStruct = rs.Name;
        else
            _retKind = SpmdGenerator.KindOfScalar(ret, method.GetLocation());

        var sb = new StringBuilder();
        if (method.ExpressionBody is { } arrow)
        {
            _ = sb.AppendLine($"{indent}return {CoerceResult(arrow.Expression)};");
            return sb.ToString();
        }

        foreach (var st in method.Body!.Statements)
            EmitFunctionStatement(st, indent, sb);
        return sb.ToString();
    }

    private void EmitFunctionStatement(StatementSyntax st, string indent, StringBuilder sb)
    {
        switch (st)
        {
            case LocalDeclarationStatementSyntax decl:
                EmitLocalDecl(decl, null, indent, sb);
                return;
            case ReturnStatementSyntax { Expression: { } rexpr }:
                _ = sb.AppendLine($"{indent}return {CoerceResult(rexpr)};");
                return;
            case ExpressionStatementSyntax es when es.Expression is AssignmentExpressionSyntax asg:
                EmitAssignment(asg, null, indent, sb);
                return;
            case BlockSyntax block:
                foreach (var inner in block.Statements)
                    EmitFunctionStatement(inner, indent, sb);
                return;
            default:
                throw new UnsupportedConstructException(
                    $"statement '{Trunc(st)}' in a [SpmdFunction] (use locals, assignments, and a final 'return expr')", st.GetLocation());
        }
    }

    /// <summary>
    /// Coerce an expression to the function's return type (primitive or struct).
    /// </summary>
    private string CoerceResult(ExpressionSyntax e)
        => _retStruct != null ? VecStruct(e).Code : Coerce(Vec(e), _retKind, e);

    public string EmitStatements(SyntaxList<StatementSyntax> statements, string? maskExpr, string indent)
    {
        var sb = new StringBuilder();

        _topLevel = statements;
        // Fast path: no per-lane 'break'/'continue'/'return' targets this foreach, so every lane
        // runs the whole body. Emit statements with the incoming mask unchanged (null at the top
        // level), no foreach continue/break masks, so top-level stores/reductions skip the
        // redundant Select-with-reload entirely.
        if (!BodyTargetsForeachExit(statements))
        {
            for (int i = 0; i < statements.Count; i++)
            {
                _exprMask = maskExpr;
                if (i + 1 < statements.Count && TrySinCosLocals(statements[i], statements[i + 1], indent, sb))
                    i++;
                else
                    EmitStatement(statements[i], maskExpr, indent, sb);
            }

            return sb.ToString();
        }

        // A per-lane 'continue'/'break'/'return' can retire a lane mid-body, so the foreach is a
        // "loop" context with continue/break masks that later statements must respect.
        string foreachContMask = $"__fcnt{_maskCounter++}";
        string foreachBrkMask = $"__fbrk{_maskCounter++}";
        _ = sb.AppendLine($"{indent}{MT} {foreachContMask} = {MTNone};");
        _ = sb.AppendLine($"{indent}{MT} {foreachBrkMask} = {MTNone};");
        _loopStack.Push(new LoopContext(foreachBrkMask, foreachContMask, maskExpr ?? MTAll));

        EmitSequence(statements, maskExpr, indent, sb);
        _ = _loopStack.Pop();
        return sb.ToString();
    }

    /// <summary>
    /// True if a per-lane <c>return</c>, or a <c>break</c>/<c>continue</c> that targets the
    /// foreach itself (not a nested for/while), appears in the body, i.e. a lane can retire mid-body
    /// and the foreach-level continue/break masks are actually needed.
    /// </summary>
    private static bool BodyTargetsForeachExit(SyntaxList<StatementSyntax> statements)
    {
        var bodyBlock = statements.Count > 0 ? statements[0].Parent : null;
        foreach (var st in statements)
        {
            foreach (var node in st.DescendantNodesAndSelf())
            {
                if (node is ReturnStatementSyntax)
                    return true;
                if (node is BreakStatementSyntax or ContinueStatementSyntax)
                {
                    bool nested = false;
                    for (var a = node.Parent; a != null && a != bodyBlock; a = a.Parent)
                    {
                        if (a is ForStatementSyntax or WhileStatementSyntax or DoStatementSyntax or CommonForEachStatementSyntax)
                        {
                            nested = true;
                            break;
                        }
                    }

                    if (!nested)
                        return true;
                }
            }
        }

        return false;
    }

    private void EmitStatement(StatementSyntax st, string? mask, string indent, StringBuilder sb)
    {
        _exprMask = mask;
        switch (st)
        {
            case LocalDeclarationStatementSyntax decl:
                EmitLocalDecl(decl, mask, indent, sb);
                break;

            case ExpressionStatementSyntax { Expression: InvocationExpressionSyntax call }
                when !Wide && call.Expression is MemberAccessExpressionSyntax member &&
                     member.Expression.ToString() is "Atomic" or "IspcSharp.Atomic" &&
                     member.Name.Identifier.Text is "Add" or "Min" or "Max" or "CompareExchange":
                var args = call.ArgumentList.Arguments;
                if (args.Count != (member.Name.Identifier.Text == "CompareExchange" ? 4 : 3) ||
                    !_params.TryGetValue(args[0].Expression.ToString(), out var target) || target.PKind != ParamKind.IntArray)
                {
                    throw new UnsupportedConstructException("atomic update requires an int[] target", call.GetLocation());
                }

                string values = string.Join(", ", args.Skip(1).Select(a => Coerce(Vec(a.Expression), Kind.I, a.Expression)));
                _ = sb.AppendLine($"{indent}Atomic.{member.Name}({target.Name}, {values}, {mask ?? MTAll});");
                break;

            case ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax asg }:
                EmitAssignment(asg, mask, indent, sb);
                break;

            case ExpressionStatementSyntax { Expression: PostfixUnaryExpressionSyntax post }
                when post.OperatorToken.Text is "++" or "--":
                EmitIncDec(post.Operand, post.OperatorToken.Text, mask, indent, sb, post.GetLocation());
                break;

            case ExpressionStatementSyntax { Expression: PrefixUnaryExpressionSyntax pre }
                when pre.OperatorToken.Text is "++" or "--":
                EmitIncDec(pre.Operand, pre.OperatorToken.Text, mask, indent, sb, pre.GetLocation());
                break;

            case IfStatementSyntax ifs:
                EmitIf(ifs, mask, indent, sb);
                break;

            case WhileStatementSyntax whs:
                EmitWhile(whs, mask, indent, sb);
                break;

            case BlockSyntax block:
                EmitBlock(block, mask, indent, sb);
                break;

            case ForStatementSyntax fors:
                EmitFor(fors, mask, indent, sb);
                break;

            case BreakStatementSyntax bs:
                EmitBreak(mask, indent, sb, bs.GetLocation());
                break;

            case ContinueStatementSyntax cs:
                EmitContinue(mask, indent, sb, cs.GetLocation());
                break;

            case ReturnStatementSyntax rs:
                EmitReturn(rs, mask, indent, sb);
                break;

            case EmptyStatementSyntax:
                break;

            default:
                throw new UnsupportedConstructException(
                    $"statement '{Trunc(st)}' ({st.Kind()})", st.GetLocation());
        }
    }

    private void EmitBlock(BlockSyntax block, string? mask, string indent, StringBuilder sb)
        => EmitSequence(block.Statements, mask, indent, sb);

    // Reuse the same expression after an exit. It reads the current masks at each use,
    // including inside a declaration's initializer (which may divide or gather).
    private void EmitSequence(SyntaxList<StatementSyntax> statements, string? mask, string indent, StringBuilder sb)
    {
        string? active = mask;
        foreach (var st in statements)
        {
            EmitStatement(st, active, indent, sb);
            if (active == mask && _loopStack.Count > 0 && !_loopStack.Peek().IsUniform &&
                st.DescendantNodesAndSelf().Any(n => n is ContinueStatementSyntax or BreakStatementSyntax or ReturnStatementSyntax))
            {
                var ctx = _loopStack.Peek();
                active = $"{mask ?? MTAll} & !{ctx.ContinueMask} & !{ctx.BreakMask}";
            }
        }
    }

    private void EmitLocalDecl(LocalDeclarationStatementSyntax decl, string? mask, string indent, StringBuilder sb)
    {
        string t = decl.Declaration.Type.ToString();

        // A newly declared struct has no previous value to preserve.
        if (_structs.TryGetValue(t, out var si))
        {
            foreach (var v in decl.Declaration.Variables)
            {
                _structLocals[v.Identifier.Text] = t;
                var value = v.Initializer?.Value;
                string init = value == null || IsDefaultExpr(value) ? "default" : VecStruct(value).Code;
                _ = sb.AppendLine($"{indent}{si.VName} {v.Identifier.Text} = {init};");
            }

            return;
        }

        var kind = t switch
        {
            "float" => Kind.F,
            "int" => Kind.I,
            "double" => Kind.D,
            "long" => Kind.L,
            "byte" or "sbyte" or "short" or "ushort" => Kind.I,
            "var" => throw new UnsupportedConstructException(
                "'var' local (declare as float, int, double, long, byte, short, or a [SpmdStruct] type)", decl.GetLocation()),
            _ => throw new UnsupportedConstructException(
                $"local of type '{t}' (only float/int/double/long/byte/short and [SpmdStruct] locals)", decl.GetLocation()),
        };
        if (_l && kind != Kind.L)
        {
            throw new UnsupportedConstructException(
                $"'{t}' lane local in a long kernel (64-bit integer gang; declare it as long)",
                decl.GetLocation());
        }

        if (_d && kind != Kind.D)
        {
            throw new UnsupportedConstructException(
                $"'{t}' lane local in a double kernel (double gangs have a different lane count; declare it as double)",
                decl.GetLocation());
        }
        // double/long locals in float/int kernels are fine: they become VDouble2 / VLong2 pairs
        // (64-bit precision at full float/int-gang width, the cross-gang-width bridge).
        string vtype = VType(kind);
        foreach (var v in decl.Declaration.Variables)
        {
            _locals[v.Identifier.Text] = kind;
            if (t is "byte" or "sbyte" or "short" or "ushort")
                _narrowLocals[v.Identifier.Text] = t;
            else
                _ = _narrowLocals.Remove(v.Identifier.Text);
            // Only unmasked declarations guarantee valid contiguous indices in every lane.
            // A masked index may be out of bounds in inactive lanes, so keep its gather mask.
            if (kind is Kind.I or Kind.L && mask == null &&
                v.Initializer != null && TryClassifyAffine(v.Initializer.Value, out string? aoff))
            {
                _affineOffset[v.Identifier.Text] = aoff;
            }
            else
            {
                _ = _affineOffset.Remove(v.Identifier.Text);
            }

            // An affine int/long local used only as a contiguous buffer index never needs a vector
            //, every use lowers to the affine offset directly, so its declaration would be dead.
            // Track it (for the affine offset) but skip emitting the VInt/VLong.
            if (_affineOffset.ContainsKey(v.Identifier.Text) &&
                AllOccurrencesAreContiguousIndices(v.Identifier.Text, decl))
            {
                continue;
            }

            string init = v.Initializer != null
                ? Coerce(Vec(v.Initializer.Value), kind, v.Initializer.Value)
                : $"{vtype}.Zero";
            // A new local has no previous value to preserve. Its uses are confined to
            // this scope, and Vec still guards faulting operations with _exprMask.
            _ = sb.AppendLine($"{indent}{vtype} {v.Identifier.Text} = {init};");
        }
    }

    /// <summary>
    /// True if every occurrence of an affine local is a contiguous 1-D buffer index
    /// (so the local never needs to be materialized as a vector). Conservative: any other use
    ///, arithmetic, a store value, a gather/2-D index, another local's initializer, returns false.</summary>
    private bool AllOccurrencesAreContiguousIndices(string name, LocalDeclarationStatementSyntax decl)
    {
        if (decl.Parent is not { } scope)
            return false;
        foreach (var id in scope.DescendantNodes().OfType<IdentifierNameSyntax>())
        {
            if (id.Identifier.Text != name)
                continue;
            if (!IsContiguousIndexOccurrence(id))
                return false;
        }

        return true;   // all occurrences (or none) are contiguous indices → the VInt is dead
    }

    private bool IsContiguousIndexOccurrence(IdentifierNameSyntax id)
    {
        for (var a = id.Parent; a != null; a = a.Parent)
        {
            if (a is ElementAccessExpressionSyntax ea)
            {
                if (ea.Expression.Span.Contains(id.Span))
                    return false;   // it's the buffer name, not the index
                return ea.ArgumentList.Arguments.Count == 1 &&
                       TryGetContiguousIndex(ea, out string? buf, out _) &&
                       _params.TryGetValue(buf, out var p) && p.IsBuffer;
            }

            if (a is StatementSyntax)
                return false;   // hit a statement with no enclosing index → a value use
        }

        return false;
    }

    private void EmitAssignment(AssignmentExpressionSyntax asg, string? mask, string indent, StringBuilder sb)
    {
        _exprMask = mask;
        string op = asg.OperatorToken.Text;

        // Whole-struct assignment: 'v = <struct expr>;'
        if (asg.Left is IdentifierNameSyntax sid && _structLocals.TryGetValue(sid.Identifier.Text, out string? sst))
        {
            if (op != "=")
                throw new UnsupportedConstructException($"compound '{op}' on struct '{sid.Identifier.Text}'", asg.GetLocation());
            string rhs = VecStruct(asg.Right).Code;
            _ = sb.AppendLine(mask == null
                ? $"{indent}{sid.Identifier.Text} = {rhs};"
                : $"{indent}{sid.Identifier.Text} = {VName(sst)}.Select({mask}, {rhs}, {sid.Identifier.Text});");
            return;
        }

        // Struct field assignment: 'v.field = e;' (struct local) or 'buf[i].field = e;' (struct buffer).
        if (asg.Left is MemberAccessExpressionSyntax fma)
        {
            if (fma.Expression is IdentifierNameSyntax fid && _structLocals.TryGetValue(fid.Identifier.Text, out string? fst))
            {
                var k = FieldKind(fst, fma.Name.Identifier.Text, fma);
                string target = $"{fid.Identifier.Text}.{fma.Name.Identifier.Text}";
                string rhs = CombineCompoundOnExpr(op, target, asg, k);
                _ = sb.AppendLine(mask == null
                    ? $"{indent}{target} = {rhs};"
                    : $"{indent}{target} = {SelectOf(k)}({mask}, {rhs}, {target});");
                return;
            }

            if (fma.Expression is ElementAccessExpressionSyntax fea && TryStructBufferField(fea, out string? bn, out string? bs, out string? bidx))
            {
                EmitStructFieldStore(bn, bs, fma.Name.Identifier.Text, bidx, asg, op, mask, indent, sb);
                return;
            }
        }

        // Struct array-member element assignment: 's.field[k] = e;' (constant k) → the backing gang.
        if (asg.Left is ElementAccessExpressionSyntax saea && TryStructArrayElement(saea, out string? sagang, out var sakind))
        {
            string rhs = CombineCompoundOnExpr(op, sagang, asg, sakind);
            _ = sb.AppendLine(mask == null
                ? $"{indent}{sagang} = {rhs};"
                : $"{indent}{sagang} = {SelectOf(sakind)}({mask}, {rhs}, {sagang});");
            return;
        }

        // Whole-struct store to a buffer element: 'buf[i] = <struct expr>;'
        if (asg.Left is ElementAccessExpressionSyntax sea && TryStructBufferField(sea, out string? sbuf, out string? sbs, out string? sbidx))
        {
            if (op != "=")
                throw new UnsupportedConstructException($"compound '{op}' on struct-buffer element '{sbuf}[...]'", asg.GetLocation());
            if (_structs[sbs].Fields.Count > 1)
                Warn(Descriptors.ScatterPerf, sea, sea.ToString());
            string tmp = $"__sv{_maskCounter++}";
            _ = sb.AppendLine($"{indent}var {tmp} = {VecStruct(asg.Right).Code};");
            foreach (var f in _structs[sbs].Fields)
                EmitStructFieldStoreRaw(sbuf, sbs, f.Name, sbidx, $"{tmp}.{f.Name}", mask, indent, sb);
            return;
        }

        if (asg.Left is IdentifierNameSyntax rid && _reductions.TryGetValue(rid.Identifier.Text, out var rinfo))
        {
            string rname = rid.Identifier.Text;
            var rkind = rinfo.LaneKind;
            string sel = SelectOf(rkind);

            if (rinfo.Op == ReduceOp.Add)
            {
                if (op != "+=")
                {
                    throw new UnsupportedConstructException(
                        $"reduction '{rname}' with operator '{op}' (this accumulator uses '+=')", asg.GetLocation());
                }
                // 'acc += x * y' on float/double lanes fuses into one FMA (matmul / dot product /
                // sum of squares): higher throughput and a single rounding. Only when no operand
                // needs a precision-changing coercion, so it still tracks the scalar reference.
                if (mask == null && TryFmaFactors(asg.Right, rkind, out string? fa, out string? fb))
                {
                    _ = sb.AppendLine($"{indent}__red_{rname} = {VType(rkind)}.MulAdd({fa}, {fb}, __red_{rname});");
                    return;
                }

                string rhs = Coerce(Vec(asg.Right), rkind, asg.Right);
                string zero = $"{VType(rkind)}.Zero";
                _ = sb.AppendLine(mask == null
                    ? $"{indent}__red_{rname} += {rhs};"
                    : $"{indent}__red_{rname} += {sel}({mask}, {rhs}, {zero});");
                return;
            }

            // Min/Max: FindReductions guarantees the shape 'acc = Math.Min(acc, expr)'
            // (or Max, or with the args swapped); vectorize the non-accumulator argument.
            if (op != "=" ||
                asg.Right is not InvocationExpressionSyntax minMaxCall ||
                !SpmdGenerator.IsMinMaxSelfCall(minMaxCall, rname, out var callOp) ||
                callOp != rinfo.Op)
            {
                throw new UnsupportedConstructException(
                    $"reduction '{rname}' accumulation (this accumulator uses '{rname} = Math.{rinfo.Op}({rname}, ...)')", asg.GetLocation());
            }

            var otherArg = minMaxCall.ArgumentList.Arguments
                .First(a => a.Expression is not IdentifierNameSyntax id || id.Identifier.Text != rname)
                .Expression;
            string val = Coerce(Vec(otherArg), rkind, otherArg);
            string fn = rinfo.Op == ReduceOp.Min ? "Min" : "Max";
            string identity = SpmdGenerator.VectorIdentity(rinfo, _d, _l);
            _ = sb.AppendLine(mask == null
                ? $"{indent}__red_{rname} = VectorMath.{fn}(__red_{rname}, {val});"
                : $"{indent}__red_{rname} = VectorMath.{fn}(__red_{rname}, {sel}({mask}, {val}, {identity}));");
            return;
        }

        // Local variable
        if (asg.Left is IdentifierNameSyntax id && _locals.TryGetValue(id.Identifier.Text, out var lkind))
        {
            string name = id.Identifier.Text;
            // Reassignment can change (or destroy) the affine-in-lane property.
            if (lkind == Kind.I && op == "=" && mask == null &&
                TryClassifyAffine(asg.Right, out string? aoff))
            {
                _affineOffset[name] = aoff;
            }
            else
            {
                _ = _affineOffset.Remove(name);
            }

            string rhs = CombineCompound(op, name, asg, lkind);
            // C# narrows a compound assignment on a byte/short local back to its declared type
            // ('b += 100' is 'b = (byte)(b + 100)'); the int lane has to wrap the same way.
            if (op != "=")
                rhs = NarrowWrap(name, rhs);
            _ = sb.AppendLine(mask == null || _deadOnExit.Contains(asg.Left)
                ? $"{indent}{name} = {rhs};"
                : $"{indent}{name} = {SelectOf(lkind)}({mask}, {rhs}, {name});");
            return;
        }

        // 2-D array store: a[i, j] = ... on a float[,]/int[,]/double[,] param.
        if (asg.Left is ElementAccessExpressionSyntax ea2d && ea2d.ArgumentList.Arguments.Count == 2 &&
            ea2d.Expression is IdentifierNameSyntax a2d &&
            _params.TryGetValue(a2d.Identifier.Text, out var p2d) && p2d.Is2D)
        {
            Emit2DStore(ea2d, p2d, asg, op, mask, indent, sb);
            return;
        }

        // Buffer store: buf[i] / buf[uniform + i] = ... (contiguous gang store)
        if (asg.Left is ElementAccessExpressionSyntax ea && TryGetContiguousIndex(ea, out string? bufName, out string? storeIdx))
        {
            if (!_params.TryGetValue(bufName, out var p) || !p.IsBuffer)
                throw new UnsupportedConstructException($"store to unknown buffer '{bufName}'", asg.GetLocation());
            if (p.IsReadOnly)
                throw new UnsupportedConstructException($"store to ReadOnlySpan '{bufName}'", asg.GetLocation());

            var ek = p.ElemKind;
            if (p.IsHalf)
            {
                string suffix = mask == null ? "" : ", " + mask;
                _ = sb.AppendLine($"{indent}HalfIO.Store({bufName}, {storeIdx}, {HalfValue(asg)}{suffix});");
                return;
            }

            bool narrowStore = ek is Kind.B or Kind.S;
            var laneKind = narrowStore ? Kind.I : ek;
            string vtype = VType(laneKind);
            string load = LoadBuffer(p, bufName, storeIdx).Item1;
            if (narrowStore && op == "=" && Unparen(asg.Right) is CastExpressionSyntax narrowCast &&
                narrowCast.Type.ToString() == (ek == Kind.B ? "byte" : "short"))
            {
                _redundantNarrowCast = narrowCast;
            }

            string rhs = CombineCompoundOnExpr(op, load, asg, laneKind);
            _redundantNarrowCast = null;
            if (_contiguous != null)
            {
                string value = mask == null ? rhs : $"{vtype}.Select({mask}, {rhs}, {load})";
                _ = sb.AppendLine(indent + _contiguous.Store(p, value));
                return;
            }

            // Streaming: a full-gang, non-compound contiguous write to a float/double buffer can use a
            // non-temporal store (cache-bypassing). Masked/compound/other paths keep the ordinary store.
            string store = narrowStore
                ? "StoreNarrow"
                : _streaming && op == "=" && ek is Kind.F or Kind.D
                ? "StoreNonTemporal" : "Store";
            string maskedStore = narrowStore ? "StoreNarrow" : "Store";
            // Only a store at the gang base ('buf[i]') can steer the alignment peel: an offset
            // may name loop-local uniforms that are not in scope where the peel is emitted.
            if (mask == null && store == "StoreNonTemporal" && storeIdx == "__i")
                StreamingTarget ??= bufName;
            _ = mask == null
                ? sb.AppendLine($"{indent}({rhs}).{store}({bufName}, {storeIdx});")
                : sb.AppendLine($"{indent}{vtype}.Select({mask}, {rhs}, {load}).{maskedStore}({bufName}, {storeIdx});");
            return;
        }

        // Scatter: buf[non-loop-index] = ... (indexed store)
        if (asg.Left is ElementAccessExpressionSyntax eaScatter &&
            eaScatter.Expression is IdentifierNameSyntax scatterId &&
            _params.TryGetValue(scatterId.Identifier.Text, out var scatterParam) && scatterParam.IsBuffer)
        {
            if (scatterParam.IsReadOnly)
            {
                throw new UnsupportedConstructException(
                    $"scatter to ReadOnlySpan '{scatterId.Identifier.Text}'", asg.GetLocation());
            }

            if (op != "=")
            {
                throw new UnsupportedConstructException(
                    $"compound scatter '{op}' on '{scatterId.Identifier.Text}' (only '=' supported for indexed stores)", asg.GetLocation());
            }

            if (_packedCursor != null && eaScatter.ArgumentList.Arguments[0].Expression is PostfixUnaryExpressionSyntax)
            {
                string packed = Coerce(Vec(asg.Right), scatterParam.ElemKind, asg.Right);
                // A range-checked direct load is safe even for an empty mask.
                // PackedStoreActive already skips the store in that case.
                if (mask != null && !(_contiguous != null && asg.Right is ElementAccessExpressionSyntax))
                    _ = sb.AppendLine($"{indent}if (({mask}).Any())");
                _ = sb.AppendLine($"{indent}    {_packedCursor} += Memory.PackedStoreActive({scatterParam.Name}, {_packedCursor}, {packed}, {mask ?? MTAll});");
                return;
            }

            Warn(Descriptors.ScatterPerf, eaScatter, eaScatter.ToString());

            // Byte/short buffers: a truncating scatter — values are int lanes and each
            // active lane stores its low 8/16 bits, exactly C#'s narrowing store.
            if (scatterParam.ElemKind is Kind.B or Kind.S)
            {
                var nIdxExpr = eaScatter.ArgumentList.Arguments[0].Expression;
                string nVal = Coerce(Vec(asg.Right), Kind.I, asg.Right);
                string nIdx = Coerce(Vec(nIdxExpr), Kind.I, nIdxExpr);
                _ = sb.AppendLine($"{indent}Memory.Scatter({scatterId.Identifier.Text}, {nIdx}, {nVal}, {ScatterMask(mask)});");
                return;
            }

            // Lower: Memory.Scatter(buf, indices, values, mask).
            // Long kernels index with VLong directly; double kernels truncate to VLong.
            var ek = scatterParam.ElemKind;
            var idxExpr = eaScatter.ArgumentList.Arguments[0].Expression;
            string val = scatterParam.IsHalf ? HalfValue(asg) : Coerce(Vec(asg.Right), ek, asg.Right);
            string idx = _l
                ? Coerce(Vec(idxExpr), Kind.L, idxExpr)
                : _d
                ? $"VLong.FromDoubleTruncate({Coerce(Vec(idxExpr), Kind.D, idxExpr)})"
                : Coerce(Vec(idxExpr), Kind.I, idxExpr);
            string maskArg = ScatterMask(mask);
            string io = scatterParam.IsHalf ? "HalfIO" : "Memory";
            _ = sb.AppendLine($"{indent}{io}.Scatter({scatterId.Identifier.Text}, {idx}, {val}, {maskArg});");
            return;
        }

        throw new UnsupportedConstructException($"assignment target '{Trunc(asg.Left)}'", asg.GetLocation());
    }

    /// <summary>
    /// Per-lane 'return', ISPC semantics: the lane retires for its current element,
    /// exiting every enclosing varying loop and skipping the rest of the foreach body;
    /// other elements keep processing. (Scalar C# 'return' would stop ALL later elements —
    /// that global semantic is not vectorizable, so kernels using 'return' diverge from
    /// their scalar reference once a return fires; use 'continue' for exact parity.)
    /// Lowered by OR-ing the lane set into every enclosing varying loop's break mask,
    /// including the foreach-level mask, so existing mask threading does the rest.
    /// </summary>
    private void EmitReturn(ReturnStatementSyntax rs, string? mask, string indent, StringBuilder sb)
    {
        if (rs.Expression != null)
        {
            throw new UnsupportedConstructException(
                "'return <value>' inside the loop (value returns belong after the loop; use a bare 'return;' to retire the lane)",
                rs.GetLocation());
        }

        if (_loopStack.Any(ctx => ctx.IsUniform))
        {
            throw new UnsupportedConstructException(
                "'return' inside a uniform for loop (per-lane returns can't exit a shared scalar loop; use a varying loop or restructure)",
                rs.GetLocation());
        }

        string activeMask = mask ?? MTAll;
        foreach (var ctx in _loopStack)
            _ = sb.AppendLine($"{indent}{ctx.BreakMask} |= {activeMask};");
    }

    /// <summary>
    /// Lower 'x++' / '--x' statements on lane locals to masked 'x = x ± 1'.
    /// </summary>
    private void EmitIncDec(ExpressionSyntax operand, string op, string? mask, string indent, StringBuilder sb, Location loc)
    {
        if (operand is not IdentifierNameSyntax id || !_locals.TryGetValue(id.Identifier.Text, out var kind))
        {
            throw new UnsupportedConstructException(
                $"'{op}' on '{Trunc(operand)}' (only lane locals support ++/-- inside the loop body)", loc);
        }

        string name = id.Identifier.Text;
        _ = _affineOffset.Remove(name);   // ++/-- keeps affine-ness but conservatively drop it
        string one = kind switch
        {
            Kind.F => "new VFloat(1f)",
            Kind.D => $"new {VType(Kind.D)}(1d)",
            Kind.L => $"new {VType(Kind.L)}(1)",
            _ => "new VInt(1)",
        };
        string rhs = NarrowWrap(name, $"({name} {(op == "++" ? "+" : "-")} {one})");
        _ = sb.AppendLine(mask == null || _deadOnExit.Contains(operand)
            ? $"{indent}{name} = {rhs};"
            : $"{indent}{name} = {SelectOf(kind)}({mask}, {rhs}, {name});");
    }

    private string CombineCompound(string op, string currentName, AssignmentExpressionSyntax asg, Kind kind)
        => CombineCompoundOnExpr(op, currentName, asg, kind);

    /// <summary>
    /// Re-apply the implicit narrowing C# performs when a byte/sbyte/short/ushort local is
    /// updated in place (compound assignment, ++/--). Other locals pass through unchanged.
    /// </summary>
    private string NarrowWrap(string localName, string code)
        => _narrowLocals.TryGetValue(localName, out string? nt)
            ? nt switch
            {
                "byte" => $"(({code}) & new VInt(0xFF))",
                "ushort" => $"(({code}) & new VInt(0xFFFF))",
                "sbyte" => $"((({code}) << 24) >> 24)",
                _ => $"((({code}) << 16) >> 16)",
            }
            : code;

    /// <summary>
    /// Drop the affine-in-lane property of every lane local assigned anywhere inside
    /// <paramref name="scope"/>. Affine tracking follows emission order, which is only the
    /// execution order for straight-line code: a loop body runs again after its own later
    /// assignments (the back edge), and a uniform <c>if</c> may not run at all. Calling this
    /// before and after such a region keeps 'a[j]' from lowering to a contiguous load at a
    /// stale offset.
    /// </summary>
    private void InvalidateAffineAssignedIn(SyntaxNode? scope)
    {
        if (scope == null || _affineOffset.Count == 0)
            return;
        foreach (var node in scope.DescendantNodesAndSelf())
        {
            var target = node switch
            {
                AssignmentExpressionSyntax a => a.Left,
                PostfixUnaryExpressionSyntax { OperatorToken.Text: "++" or "--" } post => post.Operand,
                PrefixUnaryExpressionSyntax { OperatorToken.Text: "++" or "--" } pre => pre.Operand,
                _ => null,
            };
            if (target is IdentifierNameSyntax id)
                _ = _affineOffset.Remove(id.Identifier.Text);
        }
    }

    private string CombineCompoundOnExpr(string op, string current, AssignmentExpressionSyntax asg, Kind kind)
    {
        string rhs = Coerce(Vec(asg.Right), kind, asg.Right);
        bool isInt = kind is Kind.I or Kind.L;
        return op switch
        {
            "=" => rhs,
            "+=" => $"({current} + {rhs})",
            "-=" => $"({current} - {rhs})",
            "*=" => $"({current} * {rhs})",
            "/=" when !isInt => $"({current} / {rhs})",
            "/=" => $"{VType(kind)}.Divide({current}, {GuardedDivisor(rhs, kind)})",
            "&=" when isInt => $"({current} & {rhs})",
            "|=" when isInt => $"({current} | {rhs})",
            "^=" when isInt => $"({current} ^ {rhs})",
            _ => throw new UnsupportedConstructException(
                $"assignment operator '{op}' on {kind} lanes", asg.GetLocation()),
        };
    }

    private void EmitIf(IfStatementSyntax ifs, string? mask, string indent, StringBuilder sb)
    {
        if (ifs.Condition is InvocationExpressionSyntax { ArgumentList.Arguments.Count: 0 } marker &&
            marker.Expression.ToString() is "Spmd.Unmasked" or "IspcSharp.Spmd.Unmasked")
        {
            if (_compact || ifs.Else != null || _topLevel.Any(st => st.DescendantNodesAndSelf()
                .Any(n => n is BreakStatementSyntax or ContinueStatementSyntax or ReturnStatementSyntax)))
            {
                throw new UnsupportedConstructException(
                    "unmasked requires a full-width range, no early exits and no else on the marker", ifs.GetLocation());
            }

            // The outer branch can have zero active lanes. Never resurrect an empty gang.
            InvalidateAffineAssignedIn(ifs);
            if (mask != null)
                _ = sb.AppendLine($"{indent}if (({mask}).Any())");
            _ = sb.AppendLine($"{indent}{{");
            EmitStatement(ifs.Statement, null, indent + "    ", sb);
            _ = sb.AppendLine($"{indent}}}");
            _exprMask = mask;
            InvalidateAffineAssignedIn(ifs);
            return;
        }

        if (mask == null && _profile == null && !Wide &&
            ContiguousLoop.TryClamp(ifs, out string local, out string lower, out string upper) &&
            _locals.TryGetValue(local, out var kind) && kind == Kind.F)
        {
            InvalidateAffineAssignedIn(ifs);
            if (_contiguous != null)
            {
                lower = _contiguous.Broadcast("VFloat", lower);
                upper = _contiguous.Broadcast("VFloat", upper);
            }

            _ = sb.AppendLine($"{indent}{local} = VectorMath.ClampOrdered({local}, {lower}, {upper});");
            return;
        }

        // Coherent if, ISPC's 'cif'. Full gangs can take an unmasked arm.
        bool coherent = TryUnwrapCoherent(ifs.Condition, out var condition);

        // A uniform condition (no lane variables) is the same for every lane, so it is a plain
        // C# if/else around the vectorized branches: only the taken branch runs, instead of
        // both being computed and blended. Inside a uniform loop this is also what gives
        // break/continue their C# semantics.
        if (IsUniformExpression(condition))
        {
            // Which branch runs is not known here, so a lane local assigned in either one
            // is no longer affine afterwards (see InvalidateAffineAssignedIn).
            InvalidateAffineAssignedIn(ifs);
            string condExpr = condition.ToString();
            _ = sb.AppendLine($"{indent}if ({condExpr})");
            _ = sb.AppendLine($"{indent}{{");
            EmitStatement(ifs.Statement, mask, indent + "    ", sb);
            _ = sb.AppendLine($"{indent}}}");
            InvalidateAffineAssignedIn(ifs);
            if (ifs.Else != null)
            {
                _ = sb.AppendLine($"{indent}else");
                _ = sb.AppendLine($"{indent}{{");
                EmitStatement(ifs.Else.Statement, mask, indent + "    ", sb);
                _ = sb.AppendLine($"{indent}}}");
                InvalidateAffineAssignedIn(ifs);
            }

            return;
        }

        string m = $"__m{_maskCounter++}";
        string cond = Mask(condition);
        _ = sb.AppendLine(mask == null
            ? $"{indent}{MT} {m} = {cond};"
            : $"{indent}{MT} {m} = ({cond}) & {mask};");

        if (_profile != null)
        {
            string hasElse = ifs.Else == null ? "false" : "true";
            string skipEmpty = coherent || _packedCursor != null ? "true" : "false";
            _ = sb.AppendLine($"{indent}{_profile}.Branch({m}.ToBitmask(), ({mask ?? MTAll}).ToBitmask(), {MT}.LaneCount, {hasElse}, {skipEmpty});");
        }

        // Only a full incoming gang may discard its mask. Keep the mixed path
        // predicated, including the masks for integer division and indirect loads.
        if (coherent && mask == null && !ifs.DescendantNodes().Any(n =>
            n is BreakStatementSyntax or ContinueStatementSyntax or ReturnStatementSyntax))
        {
            InvalidateAffineAssignedIn(ifs);
            string bits = $"__bits{_maskCounter++}";
            if (TryCoherentStore(ifs, m, bits, indent, sb))
                return;

            _ = sb.AppendLine($"{indent}ulong {bits} = {m}.ToBitmask();");
            _ = sb.AppendLine($"{indent}if ({bits} == (1UL << {MT}.LaneCount) - 1)");
            _ = sb.AppendLine($"{indent}{{");
            EmitStatement(ifs.Statement, null, indent + "    ", sb);
            _ = sb.AppendLine($"{indent}}}");
            InvalidateAffineAssignedIn(ifs);
            if (ifs.Else != null)
            {
                _ = sb.AppendLine($"{indent}else if ({bits} == 0)");
                _ = sb.AppendLine($"{indent}{{");
                EmitStatement(ifs.Else.Statement, null, indent + "    ", sb);
                _ = sb.AppendLine($"{indent}}}");
                InvalidateAffineAssignedIn(ifs);
            }

            _ = sb.AppendLine(ifs.Else == null ? $"{indent}else if ({bits} != 0)" : $"{indent}else");
            _ = sb.AppendLine($"{indent}{{");
            EmitStatement(ifs.Statement, m, indent + "    ", sb);
            if (ifs.Else != null)
                EmitStatement(ifs.Else.Statement, "!" + m, indent + "    ", sb);
            _ = sb.AppendLine($"{indent}}}");
            InvalidateAffineAssignedIn(ifs);
            return;
        }

        // Every statement in the branch is blended by the branch mask, so skipping the
        // whole branch when no lane is active is a pure optimization, never a semantic change.
        if (coherent)
        {
            _ = sb.AppendLine($"{indent}if ({m}.Any())");
            _ = sb.AppendLine($"{indent}{{");
            EmitStatement(ifs.Statement, m, indent + "    ", sb);
            _ = sb.AppendLine($"{indent}}}");
        }
        else
        {
            EmitStatement(ifs.Statement, m, indent, sb);
        }

        if (ifs.Else != null)
        {
            string me = $"__m{_maskCounter++}";
            _ = sb.AppendLine(mask == null
                ? $"{indent}{MT} {me} = !{m};"
                : $"{indent}{MT} {me} = (!{m}) & {mask};");
            if (coherent)
            {
                _ = sb.AppendLine($"{indent}if ({me}.Any())");
                _ = sb.AppendLine($"{indent}{{");
                EmitStatement(ifs.Else.Statement, me, indent + "    ", sb);
                _ = sb.AppendLine($"{indent}}}");
            }
            else
            {
                EmitStatement(ifs.Else.Statement, me, indent, sb);
            }
        }
    }

    // If both arms assign the same contiguous output, every lane gets a new
    // value. Even mixed gangs need just one store and no destination reload.
    private bool TryCoherentStore(IfStatementSyntax branch, string mask, string bits, string indent, StringBuilder sb)
    {
        if (_streaming ||
            branch.Statement is not ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax
                { OperatorToken.Text: "=", Left: ElementAccessExpressionSyntax access } a
            } ||
            branch.Else?.Statement is not ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax
                { OperatorToken.Text: "=" } b
            } ||
            !SyntaxFactory.AreEquivalent(access, b.Left) ||
            !TryGetContiguousIndex(access, out string? buffer, out string? index) ||
            !_params.TryGetValue(buffer, out var p) || !p.IsBuffer || p.IsHalf || p.IsReadOnly ||
            p.ElemKind is Kind.B or Kind.S)
        {
            return false;
        }

        var kind = p.ElemKind;
        string yes = Coerce(Vec(a.Right), kind, a.Right);
        string no = Coerce(Vec(b.Right), kind, b.Right);
        // For a few register-only operations a blend costs less than testing
        // for both full and empty masks. Never speculate loads or division.
        static bool Cheap(ExpressionSyntax e, int depth = 2) => e switch
        {
            IdentifierNameSyntax or LiteralExpressionSyntax => true,
            ParenthesizedExpressionSyntax parens => Cheap(parens.Expression, depth),
            PrefixUnaryExpressionSyntax { OperatorToken.Text: "-" } neg when depth > 0 => Cheap(neg.Operand, depth - 1),
            BinaryExpressionSyntax { OperatorToken.Text: "+" or "-" or "*" } op when depth > 0 =>
                Cheap(op.Left, depth - 1) && Cheap(op.Right, depth - 1),
            _ => false
        };

        if (_profile == null && Cheap(a.Right) && Cheap(b.Right))
        {
            string blend = $"{SelectOf(kind)}({mask}, {yes}, {no})";
            _ = sb.AppendLine(indent + (_contiguous?.Store(p, blend) ?? $"{blend}.Store({buffer}, {index});"));
            return true;
        }

        _ = sb.AppendLine($"{indent}ulong {bits} = {mask}.ToBitmask();");
        _exprMask = mask;
        string mixedYes = Coerce(Vec(a.Right), kind, a.Right);
        _exprMask = "!" + mask;
        string mixedNo = Coerce(Vec(b.Right), kind, b.Right);
        _exprMask = null;
        string value = $"({bits} == (1UL << {MT}.LaneCount) - 1 ? {yes} : {bits} == 0 ? {no} : " +
            $"{SelectOf(kind)}({mask}, {mixedYes}, {mixedNo}))";
        _ = sb.AppendLine(indent + (_contiguous?.Store(p, value) ?? $"{value}.Store({buffer}, {index});"));
        return true;
    }

    /// <summary>
    /// Recognize 'Spmd.Coherent(cond)' and unwrap to the inner condition.
    /// </summary>
    internal static bool TryUnwrapCoherent(ExpressionSyntax e, out ExpressionSyntax condition)
    {
        if (e is InvocationExpressionSyntax inv &&
            inv.ArgumentList.Arguments.Count == 1 &&
            inv.Expression.ToString().Replace(" ", "") is "Spmd.Coherent" or "IspcSharp.Spmd.Coherent")
        {
            condition = inv.ArgumentList.Arguments[0].Expression;
            return true;
        }

        condition = e;
        return false;
    }

    private SyntaxList<StatementSyntax> _topLevel;
    private readonly HashSet<ExpressionSyntax> _deadOnExit = [];

    // For a straight-line loop directly inside the gang body, active lanes only shrink.
    // Scratch locals unused after the loop can keep evolving in retired lanes. Never
    // apply this to conditional writes, loop exits, or a nested loop that may re-enter.
    internal void FindDeadIterationWrites(SyntaxList<StatementSyntax> statements, StatementSyntax loop, StatementSyntax body)
    {
        int position = statements.IndexOf(loop);
        if (position < 0 || body is not BlockSyntax block ||
            block.Statements.Any(st => st is not (LocalDeclarationStatementSyntax or ExpressionStatementSyntax)))
        {
            return;
        }

        var live = new HashSet<string>(statements.Skip(position + 1)
            .SelectMany(st => st.DescendantNodesAndSelf().OfType<IdentifierNameSyntax>())
            .Select(id => id.Identifier.ValueText));
        foreach (var st in block.Statements)
        {
            if (st is not ExpressionStatementSyntax expression)
                continue;

            var target = expression.Expression switch
            {
                AssignmentExpressionSyntax a => a.Left,
                PostfixUnaryExpressionSyntax post => post.Operand,
                PrefixUnaryExpressionSyntax pre => pre.Operand,
                _ => null
            };
            if (target is IdentifierNameSyntax id && _locals.ContainsKey(id.Identifier.Text) && !live.Contains(id.Identifier.ValueText))
                _ = _deadOnExit.Add(target);
        }
    }

    private void EmitCountdown(WhileStatementSyntax whs, BlockSyntax body, string counter, string m,
        string indent, StringBuilder sb)
    {
        // The shortest positive common prefix needs no blends. For the
        // rest, one scalar bound replaces a horizontal mask test on
        // every iteration. Never reactivate a retired lane on wraparound.
        _ = sb.AppendLine($"{indent}for (int __common = Reduce.Min({counter}); __common > 0; --__common)");
        _ = sb.AppendLine($"{indent}{{");
        EmitBlock(body, null, indent + "    ", sb);
        _exprMask = null;
        _ = sb.AppendLine($"{indent}}}");

        // Keep the blend off the recurrence's critical path. The next
        // iteration reads the live accumulator while a separate vector
        // remembers each lane's last active value. EmitBlock still masks
        // operations that can fault, including division by retired lanes.
        string? accumulator = null;
        if (body.Statements.Count == 2 && body.Statements[0] is ExpressionStatementSyntax
            { Expression: AssignmentExpressionSyntax { Left: IdentifierNameSyntax id } } &&
            _locals[id.Identifier.Text] == Kind.I && _deadOnExit.Add(id))
        {
            accumulator = id.Identifier.Text;
            _ = sb.AppendLine($"{indent}VInt __result = {accumulator};");
        }

        _ = sb.AppendLine($"{indent}VMask {m} = {Mask(whs.Condition)};");
        _ = sb.AppendLine($"{indent}for (int __left = Reduce.Max({counter}); __left > 0; --__left)");
        _ = sb.AppendLine($"{indent}{{");
        EmitBlock(body, m, indent + "    ", sb);
        if (accumulator != null)
            _ = sb.AppendLine($"{indent}    __result = VInt.Select({m}, {accumulator}, __result);");
        _exprMask = m;
        _ = sb.AppendLine($"{indent}    {m} &= {Mask(whs.Condition)};");
        _ = sb.AppendLine($"{indent}}}");
        if (accumulator != null)
            _ = sb.AppendLine($"{indent}{accumulator} = __result;");
    }

    /// <summary>
    /// Divergent while: iterate until no lane's condition holds. Writes inside the body are
    /// blended by the shrinking loop mask, so exited lanes keep their values frozen.
    /// break/continue are supported via mask manipulation.
    /// </summary>
    private void EmitWhile(WhileStatementSyntax whs, string? mask, string indent, StringBuilder sb)
    {
        InvalidateAffineAssignedIn(whs);
        FindDeadIterationWrites(_topLevel, whs, whs.Statement);
        string m = $"__loop{_maskCounter++}";
        if (_countdown != null && whs.Statement is BlockSyntax countdownBody)
        {
            EmitCountdown(whs, countdownBody, _countdown, m, indent, sb);
            InvalidateAffineAssignedIn(whs);
            return;
        }

        bool coherent = TryUnwrapCoherent(whs.Condition, out var condition);
        string cond = Mask(condition);
        _ = sb.AppendLine(mask == null
            ? $"{indent}{MT} {m} = {cond};"
            : $"{indent}{MT} {m} = ({cond}) & {mask};");

        // Compact tiles group nearby work. While every lane is still running,
        // local updates need no blends. Stop at the first partial mask and
        // continue below with the current state, without re-running any step.
        if (coherent)
        {
            EmitCoherentPrefix(whs.Statement, condition, m, indent, sb);
        }
        else if (_fullLanePrefix && whs.Statement is BlockSyntax { Statements.Count: > 0 and <= 6 } block &&
            block.Statements.All(st => st is ExpressionStatementSyntax expression &&
                expression.Expression switch
                {
                    AssignmentExpressionSyntax { Left: IdentifierNameSyntax id } => _locals.ContainsKey(id.Identifier.Text),
                    PostfixUnaryExpressionSyntax { Operand: IdentifierNameSyntax id } => _locals.ContainsKey(id.Identifier.Text),
                    PrefixUnaryExpressionSyntax { Operand: IdentifierNameSyntax id } => _locals.ContainsKey(id.Identifier.Text),
                    _ => false
                }))
        {
            _ = sb.AppendLine($"{indent}while ({m}.ToBitmask() == (1UL << {MT}.LaneCount) - 1)");
            _ = sb.AppendLine($"{indent}{{");
            if (_profile != null)
                _ = sb.AppendLine($"{indent}    {_profile}.Loop({m}.ToBitmask(), {MT}.LaneCount);");
            EmitBlock(block, null, indent + "    ", sb);
            _exprMask = null;
            _ = sb.AppendLine($"{indent}    {m} = {Mask(condition)};");
            _ = sb.AppendLine($"{indent}}}");
        }

        // Set up break/continue context for this loop.
        string breakMask = $"__brk{_maskCounter}";
        string contMask = $"__cnt{_maskCounter}";
        _maskCounter++;
        _ = sb.AppendLine($"{indent}{MT} {breakMask} = {MTNone};");
        _ = sb.AppendLine($"{indent}{MT} {contMask} = {MTNone};");
        _loopStack.Push(new LoopContext(breakMask, contMask, m));

        _ = sb.AppendLine($"{indent}while ({m}.Any())");
        _ = sb.AppendLine($"{indent}{{");
        if (_profile != null)
            _ = sb.AppendLine($"{indent}    {_profile}.Loop({m}.ToBitmask(), {MT}.LaneCount);");
        _ = sb.AppendLine($"{indent}    {contMask} = {MTNone};");
        // Emit the body through EmitBlock so break/continue masks are threaded.
        if (whs.Statement is BlockSyntax whileBlock)
            EmitBlock(whileBlock, m, indent + "    ", sb);
        else
            EmitStatement(whs.Statement, m, indent + "    ", sb);
        // Continue mask: lanes that 'continue'd rejoin for next iteration.
        // Break mask: lanes that 'break'd are removed from the loop mask.
        _exprMask = $"{m} & !{breakMask}";   // broken lanes must not evaluate the condition
        _ = sb.AppendLine($"{indent}    {m} = ({m} & ({Mask(condition)})) & !{breakMask};");
        _ = sb.AppendLine($"{indent}}}");

        _ = _loopStack.Pop();
        InvalidateAffineAssignedIn(whs);
    }

    // For a counted coherent loop with invariant limits the common prefix
    // ends at the smallest limit. Compute it once, then resume masked execution.
    private bool TryCountedPrefix(ForStatementSyntax loop, ExpressionSyntax condition, string indent, StringBuilder sb)
    {
        if (Wide || _profile != null || loop.Declaration is not { Variables.Count: 1 } decl ||
            loop.Incrementors.Count != 1 || loop.Incrementors[0] is not PostfixUnaryExpressionSyntax { OperatorToken.Text: "++" } inc ||
            condition is not BinaryExpressionSyntax
            {
                OperatorToken.Text: "<", Left: IdentifierNameSyntax k, Right: ElementAccessExpressionSyntax limit
            } ||
            decl.Variables[0].Identifier.Text != k.Identifier.Text || inc.Operand.ToString() != k.Identifier.Text ||
            !TryGetContiguousIndex(limit, out string name, out string index) || index != "__i" ||
            !_params.TryGetValue(name, out var p) || p.ElemKind != Kind.I ||
            loop.Statement is not ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax { Left: IdentifierNameSyntax dest } assign
            } || !_locals.ContainsKey(dest.Identifier.Text) ||
            assign.Right.DescendantNodesAndSelf().Any(node => node is InvocationExpressionSyntax or
                AssignmentExpressionSyntax or PostfixUnaryExpressionSyntax or ElementAccessExpressionSyntax))
        {
            return false;
        }

        string end = $"__limit{_maskCounter++}";
        _ = sb.AppendLine($"{indent}int {end} = Reduce.Min({Vec(limit).Code});");
        _ = sb.AppendLine($"{indent}for (; {k} < {end}; {inc})");
        _ = sb.AppendLine($"{indent}{{");
        EmitStatement(loop.Statement, null, indent + "    ", sb);
        _ = sb.AppendLine($"{indent}}}");
        InvalidateAffineAssignedIn(loop.Statement);
        return true;
    }

    // A divergent loop never regains lanes once they have exited. Run the
    // all-active prefix without blends, then hand its state to the masked loop.
    private void EmitCoherentPrefix(StatementSyntax body, ExpressionSyntax condition, string m,
        string indent, StringBuilder sb, ForStatementSyntax? loop = null)
    {
        if (body.DescendantNodesAndSelf().Any(n => n is BreakStatementSyntax or
            ContinueStatementSyntax or ReturnStatementSyntax or ForStatementSyntax or WhileStatementSyntax))
        {
            return;
        }

        _ = sb.AppendLine($"{indent}while ({m}.AllActive())");
        _ = sb.AppendLine($"{indent}{{");
        if (_profile != null)
            _ = sb.AppendLine($"{indent}    {_profile}.Loop({m}.ToBitmask(), {MT}.LaneCount);");
        EmitStatement(body, null, indent + "    ", sb);
        if (loop != null)
        {
            foreach (var inc in loop.Incrementors)
            {
                if (IsUniformExpression(inc))
                    _ = sb.AppendLine($"{indent}    {inc};");
                else
                    EmitStatement(SyntaxFactory.ExpressionStatement(inc), null, indent + "    ", sb);
            }
        }

        InvalidateAffineAssignedIn(body);
        _exprMask = null;
        _ = sb.AppendLine($"{indent}    {m} = {Mask(condition)};");
        _ = sb.AppendLine($"{indent}}}");
    }

    /// <summary>
    /// Uniform for loop: the loop variable is a plain int (not a lane), so this emits
    /// a normal C# for loop around the vectorized body. break/continue inside map to
    /// C# break/continue (they affect the uniform loop, not per-lane masks).
    ///
    /// If the for loop has a varying condition (depends on lane variables), it is lowered
    /// as a divergent while loop instead.
    /// </summary>
    private void EmitFor(ForStatementSyntax fors, string? mask, string indent, StringBuilder sb)
    {
        // Register for-loop variables as uniform ints so Vec() broadcasts them.
        if (fors.Declaration != null)
        {
            string varType = fors.Declaration.Type.ToString();
            if (varType != "int")
            {
                throw new UnsupportedConstructException(
                    $"for-loop variable of type '{varType}' (only 'int' uniform loop variables supported)",
                    fors.Declaration.GetLocation());
            }

            foreach (var v in fors.Declaration.Variables)
            {
                _ = _uniformPreLocals.Add(v.Identifier.Text);
                if (!_preLocalKinds.ContainsKey(v.Identifier.Text))
                    _preLocalKinds[v.Identifier.Text] = Kind.I;
            }
        }

        // A lane local assigned anywhere in the loop is not affine across the back edge.
        InvalidateAffineAssignedIn(fors);

        // Check if the condition is uniform (no lane variables).
        bool isUniform = fors.Condition == null || IsUniformExpression(fors.Condition);

        // Initializers/incrementors that touch lane locals ('for (k = 0; ...; j += 2)') need the
        // masked lowering below; emitted verbatim they would also update inactive lanes.
        if (isUniform && (fors.Initializers.Any(e => !IsUniformExpression(e)) ||
                          fors.Incrementors.Any(e => !IsUniformExpression(e))))
        {
            isUniform = false;
        }

        // Even if the loop condition is uniform, if break/continue inside the body
        // are guarded by varying conditions (references to lane variables), we must
        // lower as a divergent loop, C# break/continue can't be per-lane.
        if (isUniform && HasVaryingBreakContinue(fors))
            isUniform = false;

        if (isUniform)
        {
            // Uniform for loop: emit as a plain C# for loop so that
            // break/continue map to C# keywords (continue jumps to the
            // incrementor, which is the correct for-loop semantics).
            string condExpr = fors.Condition?.ToString() ?? "true";
            string inits = fors.Declaration != null
                ? fors.Declaration.ToString()
                : string.Join(", ", fors.Initializers);
            string incs = string.Join(", ", fors.Incrementors);
            _ = sb.AppendLine($"{indent}for ({inits}; {condExpr}; {incs})");
            _ = sb.AppendLine($"{indent}{{");

            // Push a uniform loop context (break/continue use C# keywords).
            _loopStack.Push(LoopContext.Uniform());

            var body = fors.Statement is BlockSyntax b ? b.Statements : SyntaxFactory.SingletonList(fors.Statement);
            foreach (var st in body)
                EmitStatement(st, mask, indent + "    ", sb);

            _ = _loopStack.Pop();
            _ = sb.AppendLine($"{indent}}}");
        }
        else
        {
            // Varying for loop: lower as a divergent while loop.
            // The condition depends on lane variables, so we need mask iteration.
            if (fors.Condition == null)
            {
                throw new UnsupportedConstructException(
                    "'for' loop without a condition whose body or header is lane-varying (add a loop condition)",
                    fors.GetLocation());
            }

            // The loop variable is declared in its own block, exactly like the C# 'for' scope,
            // so two sibling loops can reuse the same variable name.
            string outerIndent = indent;
            if (fors.Declaration != null)
            {
                _ = sb.AppendLine($"{outerIndent}{{");
                indent += "    ";
            }

            // Emit the initializer before the while loop.
            if (fors.Declaration != null)
            {
                foreach (var v in fors.Declaration.Variables)
                {
                    string init = v.Initializer != null ? v.Initializer.Value.ToString() : "0";
                    _ = sb.AppendLine($"{indent}int {v.Identifier.Text} = {init};");
                }
            }
            else if (fors.Initializers.Count > 0)
            {
                // Lane-local initializers run under the enclosing mask ('k = 0' must not reset
                // lanes that never enter the loop); uniform ones emit verbatim.
                foreach (var init in fors.Initializers)
                {
                    if (init is AssignmentExpressionSyntax iasg &&
                        iasg.Left is IdentifierNameSyntax iid && _locals.ContainsKey(iid.Identifier.Text))
                    {
                        EmitAssignment(iasg, mask, indent, sb);
                    }
                    else
                    {
                        if (!IsUniformExpression(init))
                        {
                            throw new UnsupportedConstructException(
                                $"for-loop initializer '{Trunc(init)}' (use an assignment to a lane local or a uniform expression)",
                                init.GetLocation());
                        }

                        _ = sb.AppendLine($"{indent}{init};");
                    }
                }

                _exprMask = mask;
            }

            FindDeadIterationWrites(_topLevel, fors, fors.Statement);
            string m = $"__loop{_maskCounter++}";
            bool coherent = TryUnwrapCoherent(fors.Condition, out var condition);
            bool counted = coherent && mask == null && TryCountedPrefix(fors, condition, indent, sb);
            string cond = Mask(condition);
            _ = sb.AppendLine(mask == null
                ? $"{indent}{MT} {m} = {cond};"
                : $"{indent}{MT} {m} = ({cond}) & {mask};");

            if (coherent && !counted)
                EmitCoherentPrefix(fors.Statement, condition, m, indent, sb, fors);

            string breakMask = $"__brk{_maskCounter}";
            string contMask = $"__cnt{_maskCounter}";
            _maskCounter++;
            _ = sb.AppendLine($"{indent}{MT} {breakMask} = {MTNone};");
            _ = sb.AppendLine($"{indent}{MT} {contMask} = {MTNone};");
            _loopStack.Push(new LoopContext(breakMask, contMask, m));

            _ = sb.AppendLine($"{indent}while ({m}.Any())");
            _ = sb.AppendLine($"{indent}{{");
            if (_profile != null)
                _ = sb.AppendLine($"{indent}    {_profile}.Loop({m}.ToBitmask(), {MT}.LaneCount);");
            _ = sb.AppendLine($"{indent}    {contMask} = {MTNone};");

            // Emit the body through EmitBlock so break/continue masks are threaded.
            if (fors.Statement is BlockSyntax forBlock)
                EmitBlock(forBlock, m, indent + "    ", sb);
            else
                EmitStatement(fors.Statement, m, indent + "    ", sb);

            // Emit incrementors (they run at the end of each iteration).
            // Lane-local ++/-- gets masked lowering; scalar (uniform) incrementors emit verbatim.
            // A lane that hit 'break' (or 'return') this iteration leaves without running the
            // incrementor, exactly as in C#; a lane that hit 'continue' still runs it.
            string incMask = $"{m} & !{breakMask}";
            foreach (var inc in fors.Incrementors)
            {
                if (inc is AssignmentExpressionSyntax asg &&
                    !(asg.Left is IdentifierNameSyntax aid && IsUniformExpression(aid)))
                {
                    EmitAssignment(asg, incMask, indent + "    ", sb);
                }
                else if (inc is PostfixUnaryExpressionSyntax { Operand: IdentifierNameSyntax pid } post &&
                         post.OperatorToken.Text is "++" or "--" && _locals.ContainsKey(pid.Identifier.Text))
                {
                    EmitIncDec(post.Operand, post.OperatorToken.Text, incMask, indent + "    ", sb, post.GetLocation());
                }
                else if (inc is PrefixUnaryExpressionSyntax { Operand: IdentifierNameSyntax nid } pre &&
                         pre.OperatorToken.Text is "++" or "--" && _locals.ContainsKey(nid.Identifier.Text))
                {
                    EmitIncDec(pre.Operand, pre.OperatorToken.Text, incMask, indent + "    ", sb, pre.GetLocation());
                }
                else
                {
                    _ = sb.AppendLine($"{indent}    {inc};");
                }
            }

            _exprMask = $"{m} & !{breakMask}";   // broken lanes must not evaluate the condition
            _ = sb.AppendLine($"{indent}    {m} = ({m} & ({Mask(condition)})) & !{breakMask};");
            _ = sb.AppendLine($"{indent}}}");

            _ = _loopStack.Pop();
            if (fors.Declaration != null)
                _ = sb.AppendLine($"{outerIndent}}}");
        }

        InvalidateAffineAssignedIn(fors);
    }

    private void EmitBreak(string? mask, string indent, StringBuilder sb, Location loc)
    {
        if (_loopStack.Count == 0)
        {
            throw new UnsupportedConstructException(
                "'break' outside of a loop", loc);
        }

        var ctx = _loopStack.Peek();
        if (ctx.IsUniform)
        {
            _ = sb.AppendLine($"{indent}break;");
        }
        else
        {
            // Set the break mask for active lanes in the current mask.
            string activeMask = mask ?? MTAll;
            _ = sb.AppendLine($"{indent}{ctx.BreakMask} |= {activeMask};");
        }
    }

    private void EmitContinue(string? mask, string indent, StringBuilder sb, Location loc)
    {
        if (_loopStack.Count == 0)
        {
            throw new UnsupportedConstructException(
                "'continue' outside of a loop", loc);
        }

        var ctx = _loopStack.Peek();
        if (ctx.IsUniform)
        {
            _ = sb.AppendLine($"{indent}continue;");
        }
        else
        {
            // Set the continue mask and deactivate lanes for the rest of this iteration.
            string activeMask = mask ?? MTAll;
            _ = sb.AppendLine($"{indent}{ctx.ContinueMask} |= {activeMask};");
        }
    }

    /// <summary>
    /// Check if an expression only references uniform variables (parameters, pre-locals,
    /// and uniform for-loop variables), not lane locals or the loop variable.
    /// </summary>
    private bool IsUniformExpression(ExpressionSyntax e)
    {
        foreach (var id in e.DescendantNodesAndSelf().OfType<IdentifierNameSyntax>())
        {
            string name = id.Identifier.Text;
            // Lane local → varying.
            if (_locals.ContainsKey(name))
                return false;
            // The foreach loop variable → varying.
            if (name == _loopVar)
                return false;
            // A const / static readonly scalar is uniform by definition.
            if (_consts.ContainsKey(name))
                continue;
            // If it's not a known uniform, assume varying.
            if (!_uniformPreLocals.Contains(name) &&
                !_params.ContainsKey(name) &&
                !_preLocalKinds.ContainsKey(name))
            {
                // Could be a type or namespace name (MathF, the 'Ns.Type' of a qualified
                // constant, the 'global::' alias), check whether it's part of a larger name.
                if (id.Parent is MemberAccessExpressionSyntax or AliasQualifiedNameSyntax)
                    continue;
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Check if a for-loop body contains break/continue inside a varying if-condition.
    /// If so, the loop must be lowered as divergent (per-lane break/continue).
    /// </summary>
    private bool HasVaryingBreakContinue(ForStatementSyntax fors)
    {
        // Walk the body and find every break/continue, then check if any enclosing
        // if-statement has a varying condition.
        var body = fors.Statement;
        foreach (var node in body.DescendantNodesAndSelf())
        {
            if (node is not (BreakStatementSyntax or ContinueStatementSyntax))
                continue;

            // Walk up the tree to find enclosing if-statements.
            for (var parent = node.Parent; parent != null; parent = parent.Parent)
            {
                if (parent is IfStatementSyntax ifs && !IsUniformExpression(ifs.Condition))
                    return true;
                // Stop at the for-loop itself, we only care about ifs inside it.
                if (parent == fors)
                    break;
            }
        }

        return false;
    }

    private (string Code, Kind Kind) Vec(ExpressionSyntax e) => e switch
    {
        ParenthesizedExpressionSyntax p => WrapParen(Vec(p.Expression)),

        LiteralExpressionSyntax lit => LitExpr(lit),

        CastExpressionSyntax cast => CastExpr(cast),

        PrefixUnaryExpressionSyntax { OperatorToken.Text: "-" } neg
            => Neg(Vec(neg.Operand)),

        PrefixUnaryExpressionSyntax { OperatorToken.Text: "~" } inv
            => BitNot(Vec(inv.Operand), inv),

        IdentifierNameSyntax id when _locals.TryGetValue(id.Identifier.Text, out var k)
            => (id.Identifier.Text, k),

        IdentifierNameSyntax id when _uniformPreLocals.Contains(id.Identifier.Text)
            => Broadcast(id.Identifier.Text, _l ? Kind.L : _d ? Kind.D : _preLocalKinds[id.Identifier.Text]),

        IdentifierNameSyntax id when _params.TryGetValue(id.Identifier.Text, out var p) &&
                                     p.PKind is ParamKind.UniformFloat
                                             or ParamKind.UniformInt
                                             or ParamKind.UniformDouble
                                             or ParamKind.UniformLong
                                             or ParamKind.UniformByte
                                             or ParamKind.UniformShort
            => Broadcast(id.Identifier.Text, _l
                    ? Kind.L
                    : _d
                    ? Kind.D
                    : p.PKind switch
                    {
                        ParamKind.UniformInt or ParamKind.UniformByte or ParamKind.UniformShort => Kind.I,
                        ParamKind.UniformDouble => Kind.D,
                        ParamKind.UniformLong => Kind.L,
                        _ => Kind.F,
                    }),

        // A 'const'/'static readonly' scalar declared outside the method: uniform, so broadcast.
        // (Checked after locals and params, which shadow it, exactly as in C#.)
        IdentifierNameSyntax cid when _consts.TryGetValue(cid.Identifier.Text, out var cst)
            => ConstBroadcast(cst, cid),

        IdentifierNameSyntax id when id.Identifier.Text == _loopVar
            => _l
                ? ("(VLong.ProgramIndex + __i)", Kind.L)
                : _d
                ? ("(VDouble.ProgramIndex + (double)__i)", Kind.D)
                : ("(VInt.ProgramIndex + __i)", Kind.I),

        // Struct array-member element: 's.field[k]' (constant k) → the backing gang 's.field_k'.
        ElementAccessExpressionSyntax sae when TryStructArrayElement(sae, out string? sag, out var sak) => (sag, sak),

        // Struct field access: 'v.field' on a struct local, or 'buf[i].field' on a struct buffer.
        MemberAccessExpressionSyntax sfa when TryStructFieldRead(sfa, out var sfr) => sfr,

        // Scalar field of a uniform [SpmdStruct] parameter: 'p.Bias' => broadcast.
        MemberAccessExpressionSyntax uma when TryUniformStructMemberRead(uma, out var umr) => umr,

        // Qualified user constant: 'Dist.Scale', 'Tuning.Gain', or the generator's rewritten
        // 'global::Ns.Type.Member' form.
        MemberAccessExpressionSyntax uc when _consts.TryGetValue(ConstScan.Normalize(uc.ToString()), out var ucv)
            => ConstBroadcast(ucv, uc),

        // Known scalar constants: MathF.PI / Math.PI / float.MaxValue / int.MinValue / ...
        MemberAccessExpressionSyntax cma when TryConstMember(cma, out var cc) => cc,

        // Uniform '.Length' on a buffer/array param → broadcast int.
        MemberAccessExpressionSyntax lma when lma.Name.Identifier.Text == "Length" && IsUniformExpression(lma)
            => _d ? ($"new VDouble({lma})", Kind.D) : ($"new VInt({lma})", Kind.I),

        // 2-D array access a[i, j] on a float[,]/int[,]/double[,] param.
        ElementAccessExpressionSyntax ea2 when ea2.ArgumentList.Arguments.Count == 2 &&
            ea2.Expression is IdentifierNameSyntax a2 &&
            _params.TryGetValue(a2.Identifier.Text, out var p2) && p2.Is2D
            => Emit2DLoad(ea2, p2),

        ElementAccessExpressionSyntax ea when TryGetContiguousIndex(ea, out string? buf, out string? idx) &&
                                              _params.TryGetValue(buf, out var p) && p.IsBuffer
            => LoadBuffer(p, buf, idx),

        // Gather: buf[non-loop-index], lowered to Memory.Gather(buf, indices).
        ElementAccessExpressionSyntax eaGather when
            eaGather.Expression is IdentifierNameSyntax gatherId &&
            _params.TryGetValue(gatherId.Identifier.Text, out var gatherParam) && gatherParam.IsBuffer
            => EmitGather(eaGather, gatherId.Identifier.Text, gatherParam),

        // Array member of a uniform [SpmdStruct] parameter: 'p.Coef[j]' (uniform j) => broadcast.
        ElementAccessExpressionSyntax uea when TryUniformStructArrayRead(uea, out var uar) => uar,

        BinaryExpressionSyntax bin => BinExpr(bin),

        ConditionalExpressionSyntax tern => TernExpr(tern),

        InvocationExpressionSyntax call => VecCall(call),

        _ => throw new UnsupportedConstructException($"expression '{Trunc(e)}' ({e.Kind()})", e.GetLocation()),
    };

    private (string, Kind) LoadBuffer(ParamInfo p, string buf, string idx) => p.ElemKind switch
    {
        _ when p.IsHalf => ($"HalfIO.Load({buf}, {idx})", Kind.F),
        Kind.B => ($"VInt.LoadZeroExtend({buf}, {idx})", Kind.I),
        Kind.S => ($"VInt.LoadSignExtend({buf}, {idx})", Kind.I),
        _ => (_contiguous?.Load(p, VType(p.ElemKind)) ?? $"{VType(p.ElemKind)}.Load({buf}, {idx})", p.ElemKind),
    };

    private string HalfValue(AssignmentExpressionSyntax assignment)
    {
        // Only elide the *final* conversion. The store itself rounds to Half.
        if (assignment.OperatorToken.Text != "=" ||
            Unparen(assignment.Right) is not CastExpressionSyntax cast ||
            cast.Type.ToString() is not ("Half" or "System.Half"))
        {
            throw new UnsupportedConstructException("Half stores require a final (Half) cast from float", assignment.GetLocation());
        }

        var value = Vec(cast.Expression);
        if (value.Kind != Kind.F)
            throw new UnsupportedConstructException("Half stores require float arithmetic", assignment.GetLocation());
        return value.Code;
    }

    private static (string, Kind) WrapParen((string Code, Kind Kind) inner)
        => ($"({inner.Code})", inner.Kind);

    private static (string, Kind) Neg((string Code, Kind Kind) inner)
        => ($"(-{inner.Code})", inner.Kind);

    private static (string, Kind) BitNot((string Code, Kind Kind) inner, SyntaxNode at)
        => inner.Kind == Kind.I
            ? ($"(~{inner.Code})", Kind.I)
            : throw new UnsupportedConstructException("'~' on non-int lanes", at.GetLocation());

    private (string, Kind) Broadcast(string name, Kind k)
        => _contiguous != null && _params.ContainsKey(name)
            ? (_contiguous.Broadcast(VType(k), name), k)
            : ($"new {VType(k)}({name})", k);

    /// <summary>
    /// Broadcast a named scalar constant into the kernel's gang. The constant keeps its own
    /// type in 32-bit kernels (an int constant stays int lanes, so <c>x &amp; Mask</c> is still
    /// integer work); 64-bit kernels widen it to their single lane type, like a uniform parameter.
    /// </summary>
    private (string, Kind) ConstBroadcast(ConstInfo c, SyntaxNode at)
    {
        if (_l && c.Kind is Kind.F or Kind.D)
        {
            throw new UnsupportedConstructException(
                $"floating-point constant '{c.Text}' in a long kernel (64-bit integer gang)", at.GetLocation());
        }

        var k = _l ? Kind.L : _d ? Kind.D : SpmdGenerator.LaneKind(c.Kind);
        return ($"new {VType(k)}({c.Code})", k);
    }

    private (string, Kind) LitExpr(LiteralExpressionSyntax lit)
    {
        string text = lit.Token.Text;

        // In a long kernel, every integer literal is a VLong lane; floats are invalid.
        if (_l)
        {
            if (text.EndsWith("f") || text.EndsWith("F") || text.EndsWith("d") || text.EndsWith("D") || text.Contains('.'))
            {
                throw new UnsupportedConstructException(
                    $"floating literal '{text}' in a long kernel", lit.GetLocation());
            }

            return ($"new VLong({text.TrimEnd('L', 'l', 'u', 'U')})", Kind.L);
        }

        // Hex/binary literals are int lanes ("0xFF" ends in 'F' but is not a float) — unless
        // they carry the 'L' suffix, which opts into 64-bit integers exactly like a decimal
        // one does (a mask such as '0xFFFFFFFFL' has to stay a VLong2, not truncate to VInt).
        bool isHexOrBinary = text.StartsWith("0x") || text.StartsWith("0X") ||
                             text.StartsWith("0b") || text.StartsWith("0B");
        if (isHexOrBinary)
        {
            if (!_d && (text.EndsWith("L") || text.EndsWith("l")))
                return ($"new VLong2({text})", Kind.L);
            return _d
                ? ($"new VDouble({text})", Kind.D)
                : ($"new VInt({text})", Kind.I);
        }

        if (_d)
            return ($"new VDouble({text.TrimEnd('f', 'F', 'd', 'D')})", Kind.D);
        // A 'd'-suffixed literal in a float/int kernel opts that expression into
        // double precision (VDouble2 pairs at full gang width).
        if (text.EndsWith("d") || text.EndsWith("D"))
            return ($"new VDouble2({text.TrimEnd('d', 'D')})", Kind.D);
        // An 'L'-suffixed literal opts into 64-bit integers (VLong2 pairs at full gang width).
        if (text.EndsWith("L") || text.EndsWith("l"))
            return ($"new VLong2({text.TrimEnd('u', 'U')})", Kind.L);
        if (text.EndsWith("f") || text.EndsWith("F") || text.Contains('.'))
            return ($"new VFloat({text.TrimEnd('f', 'F')}f)", Kind.F);
        return ($"new VInt({text})", Kind.I);
    }

    private (string, Kind) CastExpr(CastExpressionSyntax cast)
    {
        var inner = Vec(cast.Expression);
        string t = cast.Type.ToString();
        if (ReferenceEquals(cast, _redundantNarrowCast))
            t = "int";   // the store this feeds truncates to the buffer's width itself
        if (_l)
        {
            // Long kernel: (long)/(int) are identity on the 64-bit integer lane; no floats.
            if (t is "long" or "int")
                return (inner.Code, Kind.L);
            throw new UnsupportedConstructException(
                $"cast to '{t}' in a long kernel (only (long)/(int) casts supported)", cast.GetLocation());
        }

        if (_d)
        {
            // Double kernels: every lane value is already VDouble; (double) is the identity,
            // and (int)/(long) truncate toward zero, the double stays the carrier type
            // (used mostly as gather/scatter indices, where VLong truncation reapplies).
            if (t == "double")
                return (inner.Code, Kind.D);
            if (t is "int" or "long")
            {
                Warn(Descriptors.DoubleConvertPerf, cast, cast.ToString());
                return ($"VectorMath.Truncate({inner.Code})", Kind.D);
            }

            throw new UnsupportedConstructException(
                $"cast to '{t}' in a double kernel (only (double)/(int)/(long) casts supported)", cast.GetLocation());
        }
        // Float/int kernels: cross-gang-width double conversions via VDouble2.
        if (inner.Kind == Kind.D)
        {
            if (t is "int" or "long")
                Warn(Descriptors.DoubleConvertPerf, cast, cast.ToString());
            return t switch
            {
                "float" => ($"({inner.Code}).ToFloat()", Kind.F),
                "int" => ($"({inner.Code}).ToIntTruncate()", Kind.I),
                "double" => (inner.Code, Kind.D),
                "byte" => ($"((({inner.Code}).ToIntTruncate()) & new VInt(0xFF))", Kind.I),
                "ushort" => ($"((({inner.Code}).ToIntTruncate()) & new VInt(0xFFFF))", Kind.I),
                "sbyte" => ($"(((({inner.Code}).ToIntTruncate()) << 24) >> 24)", Kind.I),
                "short" => ($"(((({inner.Code}).ToIntTruncate()) << 16) >> 16)", Kind.I),
                _ => throw new UnsupportedConstructException($"cast to '{t}'", cast.GetLocation()),
            };
        }
        // ...and cross-gang-width long conversions via VLong2.
        if (inner.Kind == Kind.L)
        {
            return t switch
            {
                "long" => (inner.Code, Kind.L),
                "int" => ($"({inner.Code}).ToInt()", Kind.I),
                "float" => ($"({inner.Code}).ToFloat()", Kind.F),
                "double" => ($"({inner.Code}).ToDouble2()", Kind.D),
                "byte" => ($"((({inner.Code}).ToInt()) & new VInt(0xFF))", Kind.I),
                "ushort" => ($"((({inner.Code}).ToInt()) & new VInt(0xFFFF))", Kind.I),
                "sbyte" => ($"(((({inner.Code}).ToInt()) << 24) >> 24)", Kind.I),
                "short" => ($"(((({inner.Code}).ToInt()) << 16) >> 16)", Kind.I),
                _ => throw new UnsupportedConstructException($"cast to '{t}'", cast.GetLocation()),
            };
        }

        return t switch
        {
            "float" => (Coerce(inner, Kind.F, cast), Kind.F),
            "int" => (Coerce(inner, Kind.I, cast), Kind.I),
            "long" => (Coerce(inner, Kind.L, cast), Kind.L),
            "double" => (Coerce(inner, Kind.D, cast), Kind.D),
            "byte" => ($"(({Coerce(inner, Kind.I, cast)}) & new VInt(0xFF))", Kind.I),
            "ushort" => ($"(({Coerce(inner, Kind.I, cast)}) & new VInt(0xFFFF))", Kind.I),
            "sbyte" => ($"((({Coerce(inner, Kind.I, cast)}) << 24) >> 24)", Kind.I),
            "short" => ($"((({Coerce(inner, Kind.I, cast)}) << 16) >> 16)", Kind.I),
            _ => throw new UnsupportedConstructException($"cast to '{t}'", cast.GetLocation()),
        };
    }

    private bool TrySinCosLocals(StatementSyntax first, StatementSyntax second, string indent, StringBuilder sb)
    {
        if (first is not LocalDeclarationStatementSyntax { Declaration: { Variables.Count: 1 } a } ||
            second is not LocalDeclarationStatementSyntax { Declaration: { Variables.Count: 1 } b } ||
            a.Type.ToString() != (_d ? "double" : "float") || b.Type.ToString() != a.Type.ToString() ||
            a.Variables[0].Initializer?.Value is not { } left || b.Variables[0].Initializer?.Value is not { } right ||
            !TrySinCos(left, right, out string? argument, out bool sinFirst))
        {
            return false;
        }

        string x = a.Variables[0].Identifier.Text;
        string y = b.Variables[0].Identifier.Text;
        _locals[x] = _locals[y] = LaneFloatKind;
        string names = sinFirst ? $"{x}, {y}" : $"{y}, {x}";
        _ = sb.AppendLine($"{indent}var ({names}) = VectorMath.SinCos({argument});");
        return true;
    }

    private bool TrySinCos(ExpressionSyntax left, ExpressionSyntax right, out string argument, out bool sinFirst)
    {
        argument = "";
        sinFirst = false;
        if (_l || Unparen(left) is not InvocationExpressionSyntax { ArgumentList.Arguments.Count: 1 } a ||
            Unparen(right) is not InvocationExpressionSyntax { ArgumentList.Arguments.Count: 1 } b)
        {
            return false;
        }

        string math = _d ? "Math." : "MathF.";
        sinFirst = a.Expression.ToString() == math + "Sin";
        if ((!sinFirst && a.Expression.ToString() != math + "Cos") ||
            b.Expression.ToString() != math + (sinFirst ? "Cos" : "Sin"))
        {
            return false;
        }

        var input = a.ArgumentList.Arguments[0].Expression;
        if (!SyntaxFactory.AreEquivalent(input, b.ArgumentList.Arguments[0].Expression))
            return false;
        argument = Coerce(Vec(input), LaneFloatKind, input);
        return true;
    }

    private (string, Kind) BinExpr(BinaryExpressionSyntax bin)
    {
        if (bin.OperatorToken.Text == "*" && TrySinCos(bin.Left, bin.Right, out string? input, out _))
            return ($"VectorMath.SinCosProduct({input})", LaneFloatKind);

        string op = bin.OperatorToken.Text;

        // Shifts on int lanes. Uniform counts use Vector<T> whole-gang shifts; varying
        // (per-lane) counts use VInt.Shift*Variable (AVX2 vpsllvd/vpsravd/vpsrlvd, or a
        // per-lane loop elsewhere). C# semantics: only the low 5 bits of each count matter.
        if (op is "<<" or ">>" or ">>>")
        {
            var (code, knd) = Vec(bin.Left);
            if (knd is not (Kind.I or Kind.L))
            {
                throw new UnsupportedConstructException(
                    $"shift '{op}' on non-integer lanes", bin.GetLocation());
            }

            var shKind = knd;
            if (IsUniformExpression(bin.Right))
            {
                string cnt = bin.Right.ToString();
                return op switch
                {
                    "<<" => ($"({code} << {cnt})", shKind),
                    ">>" => ($"({code} >> {cnt})", shKind),
                    _ => ($"{VType(shKind)}.ShiftRightLogical({code}, {cnt})", shKind),
                };
            }

            if (shKind == Kind.L)
            {
                throw new UnsupportedConstructException(
                    "varying (per-lane) shift count on long lanes (only uniform shift counts on long)", bin.GetLocation());
            }

            string counts = Coerce(Vec(bin.Right), Kind.I, bin.Right);
            return op switch
            {
                "<<" => ($"VInt.ShiftLeftVariable({code}, {counts})", Kind.I),
                ">>" => ($"VInt.ShiftRightArithmeticVariable({code}, {counts})", Kind.I),
                _ => ($"VInt.ShiftRightLogicalVariable({code}, {counts})", Kind.I),
            };
        }

        // For '+', an operand that is itself a product keeps its two lowered factors around so
        // the FMA check below can reuse them. (Lowering the factors a second time just to test
        // for a fusable product doubled the work at every level of a Horner chain: exponential.)
        ((string Code, Kind Kind) A, (string Code, Kind Kind) B)? lFactors = null, rFactors = null;
        var l = op == "+" ? VecKeepingFactors(bin.Left, out lFactors) : Vec(bin.Left);
        var r = op == "+" ? VecKeepingFactors(bin.Right, out rFactors) : Vec(bin.Right);

        // Implicit int->long->float->double promotion when kinds are mixed (mirrors C#).
        var kind = Promote(l.Kind, r.Kind);
        string lc = CoerceCode(l, kind, bin.Left);
        string rc = CoerceCode(r, kind, bin.Right);
        bool isInt = kind is Kind.I or Kind.L;

        // For a local multiplied by 2^n - 1, shift and subtract avoid the
        // latency of vector multiply in integer recurrences. Never repeat a load.
        if (op == "*" && kind == Kind.I && bin.Left is IdentifierNameSyntax local &&
            _locals.ContainsKey(local.Identifier.Text) && bin.Right is LiteralExpressionSyntax { Token.Value: int factor } &&
            factor > 1 && (factor & unchecked(factor + 1)) == 0)
        {
            int shift = 0;
            for (int bits = factor; bits > 0; bits >>= 1)
                shift++;
            return ($"(({lc} << {shift}) - {lc})", kind);
        }

        // Integer / and % have no SIMD instruction, a per-lane scalar loop. Flag it unless the
        // divisor is a compile-time constant (the JIT can then strength-reduce; still note it).
        if (isInt && op is "/" or "%")
            Warn(Descriptors.IntDividePerf, bin, bin.ToString());

        // 'a * b + c' on float/double lanes fuses into one FMA (higher throughput, single rounding).
        // Only when neither factor needs a precision-changing coercion (both already the target
        // kind), so MulAdd still tracks the scalar reference.
        if (op == "+" && kind is Kind.F or Kind.D)
        {
            if (lFactors is { } lf && lf.A.Kind == kind && lf.B.Kind == kind)
                return ($"{VType(kind)}.MulAdd({lf.A.Code}, {lf.B.Code}, {rc})", kind);
            if (rFactors is { } rf && rf.A.Kind == kind && rf.B.Kind == kind)
                return ($"{VType(kind)}.MulAdd({rf.A.Code}, {rf.B.Code}, {lc})", kind);
        }

        return op switch
        {
            "+" or "-" or "*" => ($"({lc} {op} {rc})", kind),
            "/" when !isInt => ($"({lc} / {rc})", kind),
            // Integer / and %: per-lane scalar loops. The divisor gets 1 selected into
            // inactive lanes so masked-off lanes can't raise DivideByZeroException.
            "/" => ($"{VType(kind)}.Divide({lc}, {GuardedDivisor(rc, kind)})", kind),
            "%" when isInt => ($"{VType(kind)}.Remainder({lc}, {GuardedDivisor(rc, kind)})", kind),
            "%" => throw new UnsupportedConstructException(
                "'%' on float/double lanes (use int/long lanes, or x - Floor(x/y)*y)", bin.GetLocation()),
            "&" or "|" or "^" when isInt => ($"({lc} {op} {rc})", kind),
            _ => throw new UnsupportedConstructException($"operator '{op}'", bin.GetLocation()),
        };
    }

    /// <summary>
    /// Lower <paramref name="e"/> exactly as <see cref="Vec"/> does, and when it is a (possibly
    /// parenthesized) product also hand back its two lowered factors.
    /// </summary>
    private (string Code, Kind Kind) VecKeepingFactors(
        ExpressionSyntax e, out ((string Code, Kind Kind) A, (string Code, Kind Kind) B)? factors)
    {
        factors = null;
        if (e is ParenthesizedExpressionSyntax p)
            return WrapParen(VecKeepingFactors(p.Expression, out factors));
        if (e is not BinaryExpressionSyntax { OperatorToken.Text: "*" } mul)
            return Vec(e);
        if (TrySinCos(mul.Left, mul.Right, out string argument, out _))
            return ($"VectorMath.SinCosProduct({argument})", LaneFloatKind);

        var a = Vec(mul.Left);
        var b = Vec(mul.Right);
        factors = (a, b);
        var kind = Promote(a.Kind, b.Kind);
        return ($"({CoerceCode(a, kind, mul.Left)} * {CoerceCode(b, kind, mul.Right)})", kind);
    }

    /// <summary>
    /// Recognize a fusable <c>x * y</c> on float/double lanes where neither factor needs a
    /// precision-changing coercion (both already the target kind), so <c>MulAdd</c> still tracks the
    /// scalar reference. Yields the two factor codes.
    /// </summary>
    private bool TryFmaFactors(ExpressionSyntax e, Kind target, out string a, out string b)
    {
        a = b = "";
        if (target is not (Kind.F or Kind.D))
            return false;
        if (Unparen(e) is not BinaryExpressionSyntax { OperatorToken.Text: "*" } mul)
            return false;
        if (TrySinCos(mul.Left, mul.Right, out _, out _))
            return false;
        var (leftCode, leftKind) = Vec(mul.Left);
        var (rightCode, rightKind) = Vec(mul.Right);
        if (leftKind != target || rightKind != target)
            return false;
        a = leftCode;
        b = rightCode;
        return true;
    }

    private string GuardedDivisor(string divisor, Kind kind)
        => _exprMask == null ? divisor : $"{VType(kind)}.Select({_exprMask}, {divisor}, {VType(kind)}.One)";

    private static Kind Promote(Kind a, Kind b)
    {
        if (a == Kind.D || b == Kind.D)
            return Kind.D;
        if (a == Kind.F || b == Kind.F)
            return Kind.F;
        if (a == Kind.L || b == Kind.L)
            return Kind.L;
        return Kind.I;
    }

    private (string, Kind) TernExpr(ConditionalExpressionSyntax tern)
    {
        // Both arms are computed for every lane, so each arm's faulting operations (integer
        // divide, gather) are guarded by the lanes that actually select it — the scalar code
        // only evaluates the chosen arm ('d != 0 ? n / d : 0' must not divide by zero).
        string cond = Mask(tern.Condition);
        string? outer = _exprMask;
        _exprMask = outer == null ? cond : $"({outer} & {cond})";
        var t = Vec(tern.WhenTrue);
        _exprMask = outer == null ? $"(!{cond})" : $"({outer} & !{cond})";
        var f = Vec(tern.WhenFalse);
        _exprMask = outer;
        var kind = Promote(t.Kind, f.Kind);
        return ($"{SelectOf(kind)}({cond}, {CoerceCode(t, kind, tern.WhenTrue)}, {CoerceCode(f, kind, tern.WhenFalse)})", kind);
    }

    /// <summary>
    /// Lane kind of a scalar struct field. Array members must be indexed (<c>f[k]</c>).
    /// </summary>
    private Kind FieldKind(string structType, string field, SyntaxNode at)
    {
        if (_structs.TryGetValue(structType, out var si))
        {
            foreach (var f in si.Fields)
            {
                if (f.Name == field)
                {
                    if (f.IsArray)
                    {
                        throw new UnsupportedConstructException(
                            $"array member '{field}' used without an index (write '{field}[k]' with a constant k)", at.GetLocation());
                    }

                    // Narrow (byte/short) fields live as int gangs in the companion.
                    return SpmdGenerator.LaneKind(f.Kind);
                }
            }
        }

        throw new UnsupportedConstructException($"field '{field}' on struct '{structType}'", at.GetLocation());
    }

    /// <summary>
    /// Recognize element access into a struct-local array member: <c>s.field[k]</c> where
    /// <c>s</c> is a struct local, <c>field</c> is a <c>[SpmdArray]</c> member, and <c>k</c> is a
    /// compile-time integer literal. Yields the backing gang (<c>s.field_k</c>) and its lane kind.
    /// </summary>
    private bool TryStructArrayElement(ElementAccessExpressionSyntax ea, out string gang, out Kind kind)
    {
        gang = "";
        kind = default;
        if (ea.Expression is not MemberAccessExpressionSyntax ma)
            return false;
        if (ma.Expression is not IdentifierNameSyntax sid)
            return false;
        if (!_structLocals.TryGetValue(sid.Identifier.Text, out string? st))
            return false;
        if (!_structs.TryGetValue(st, out var si))
            return false;
        var f = si.Fields.FirstOrDefault(x => x.Name == ma.Name.Identifier.Text);
        if (f is null || !f.IsArray)
            return false;
        if (ea.ArgumentList.Arguments.Count != 1)
            return false;
        var idxExpr = ea.ArgumentList.Arguments[0].Expression;
        if (idxExpr is not LiteralExpressionSyntax lit || !int.TryParse(lit.Token.ValueText, out int k))
        {
            throw new UnsupportedConstructException(
                $"array-member index '{Trunc(idxExpr)}' must be a compile-time integer literal (SoA-in-registers has no runtime-indexed lane)", ea.GetLocation());
        }

        if (k < 0 || k >= f.ArrayLength)
        {
            throw new UnsupportedConstructException(
                $"array-member index {k} out of range for '{f.Name}[{f.ArrayLength}]'", ea.GetLocation());
        }

        gang = $"{sid.Identifier.Text}.{f.GangName(k)}";
        kind = SpmdGenerator.LaneKind(f.Kind);
        return true;
    }

    private string VName(string structType) => _structs[structType].VName;

    /// <summary>
    /// Read of a struct field: <c>v.field</c> (struct local) or <c>buf[i].field</c> (struct buffer).
    /// </summary>
    private bool TryStructFieldRead(MemberAccessExpressionSyntax ma, out (string, Kind) result)
    {
        result = default;
        string field = ma.Name.Identifier.Text;
        if (ma.Expression is IdentifierNameSyntax id && _structLocals.TryGetValue(id.Identifier.Text, out string? st))
        {
            result = ($"{id.Identifier.Text}.{field}", FieldKind(st, field, ma));
            return true;
        }

        if (ma.Expression is ElementAccessExpressionSyntax ea && TryStructBufferField(ea, out string? bufName, out string? bufStruct, out string? idx))
        {
            var k = FieldKind(bufStruct, field, ma);
            result = (StructFieldGather(bufName, bufStruct, field, idx), k);
            return true;
        }

        return false;
    }

    /// <summary>
    /// Field read on a uniform [SpmdStruct] parameter: <c>p.Bias</c> stays a scalar
    /// expression in the companion (the struct is a plain value argument) and broadcasts
    /// into a gang, exactly like a uniform scalar parameter.
    /// </summary>
    private bool TryUniformStructMemberRead(MemberAccessExpressionSyntax ma, out (string, Kind) result)
    {
        result = default;
        if (ma.Expression is not IdentifierNameSyntax id ||
            !_params.TryGetValue(id.Identifier.Text, out var p) ||
            p.PKind != ParamKind.UniformStruct)
        {
            return false;
        }

        var k = FieldKind(p.StructType!, ma.Name.Identifier.Text, ma);
        var bk = UniformBroadcastKind(k, ma);
        result = ($"new {VType(bk)}({ma})", bk);
        return true;
    }

    /// <summary>
    /// Array-member read on a uniform [SpmdStruct] parameter: <c>p.Coef[j]</c>. The member is
    /// an ordinary scalar array here, so any UNIFORM index broadcasts (unlike varying struct
    /// locals, whose SoA-in-registers layout needs a compile-time literal). A LANE-VARYING
    /// index lowers to a per-lane gather from the scalar array — exactly ISPC's lowering of
    /// <c>uniformStruct.arr[varyingIndex]</c> — and is flagged ISPC101 like any other gather.
    /// </summary>
    private bool TryUniformStructArrayRead(ElementAccessExpressionSyntax ea, out (string, Kind) result)
    {
        result = default;
        if (ea.Expression is not MemberAccessExpressionSyntax ma ||
            ma.Expression is not IdentifierNameSyntax id ||
            !_params.TryGetValue(id.Identifier.Text, out var p) ||
            p.PKind != ParamKind.UniformStruct)
        {
            return false;
        }

        var si = _structs[p.StructType!];
        var f = si.Fields.FirstOrDefault(x => x.Name == ma.Name.Identifier.Text)
            ?? throw new UnsupportedConstructException(
                $"field '{ma.Name.Identifier.Text}' on struct '{p.StructType}'", ea.GetLocation());
        if (!f.IsArray)
        {
            throw new UnsupportedConstructException(
                $"indexing non-array field '{f.Name}' of uniform struct '{id.Identifier.Text}'", ea.GetLocation());
        }

        if (ea.ArgumentList.Arguments.Count != 1)
        {
            throw new UnsupportedConstructException(
                $"multi-dimensional index into uniform array member '{id.Identifier.Text}.{f.Name}'", ea.GetLocation());
        }

        var idxArg = ea.ArgumentList.Arguments[0].Expression;
        if (IsUniformExpression(idxArg))
        {
            var bk = UniformBroadcastKind(f.Kind, ea);
            result = ($"new {VType(bk)}({ea})", bk);
            return true;
        }

        // Lane-varying index → gather. Inactive lanes (in masked flow) take the fallback,
        // which downstream blends discard, so out-of-loop lanes never read the array.
        Warn(Descriptors.GatherPerf, ea, ea.ToString());
        string src = $"{id.Identifier.Text}.{f.Name}";
        string gmask = GatherMask;

        if (_d)
        {
            // Double kernels index with VLong (truncated from the double lane expression);
            // double members gather natively, float/byte/short members through widening
            // gathers (narrow ones land in VLong, then convert to the double lane).
            if (f.Kind is Kind.L)
            {
                throw new UnsupportedConstructException(
                    $"per-lane index into 'long' array member '{src}' in a double kernel", ea.GetLocation());
            }

            string idxD = $"VLong.FromDoubleTruncate({Coerce(Vec(idxArg), Kind.D, idxArg)})";
            result = f.Kind switch
            {
                Kind.D => ($"Memory.Gather({src}, {idxD}, {gmask}, 0d)", Kind.D),
                Kind.F => ($"Memory.Gather({src}, {idxD}, {gmask}, 0f)", Kind.D),
                _ => ($"Memory.Gather({src}, {idxD}, {gmask}, 0).ToDouble()", Kind.D),
            };
            return true;
        }

        if (_l)
        {
            // Long kernels index with VLong directly; long members gather natively,
            // int/byte/short members through the widening gathers.
            if (f.Kind is Kind.F or Kind.D)
            {
                throw new UnsupportedConstructException(
                    $"per-lane index into '{SpmdGenerator.ElemTypeName(f.Kind)}' array member '{src}' in a long kernel", ea.GetLocation());
            }

            string idxL = Coerce(Vec(idxArg), Kind.L, idxArg);
            result = f.Kind == Kind.L
                ? ($"Memory.Gather({src}, {idxL}, {gmask}, 0L)", Kind.L)
                : ($"Memory.Gather({src}, {idxL}, {gmask}, 0)", Kind.L);
            return true;
        }

        // 32-bit kernels: every member kind gathers. Float/int lanes use the int-gang
        // gathers, byte/short members widen into int lanes, and double/long members come
        // back as full-gang-width VDouble2/VLong2 pairs (the index gang widens into two
        // long-gang halves, one hardware gather each).
        string idx = Coerce(Vec(idxArg), Kind.I, idxArg);
        result = f.Kind switch
        {
            Kind.F => ($"Memory.Gather({src}, {idx}, {gmask}, 0f)", Kind.F),
            Kind.I or Kind.B or Kind.S => ($"Memory.Gather({src}, {idx}, {gmask}, 0)", Kind.I),
            Kind.D => ($"Memory.Gather({src}, {idx}, {gmask}, 0d)", Kind.D),
            _ => ($"Memory.Gather({src}, {idx}, {gmask}, 0L)", Kind.L),
        };
        return true;
    }

    /// <summary>
    /// The gang kind a uniform struct field broadcasts to: its own kind in 32-bit kernels;
    /// the wide lane kind in double/long kernels (mirroring uniform scalar parameters).
    /// </summary>
    private Kind UniformBroadcastKind(Kind fieldKind, SyntaxNode at)
    {
        if (_l)
        {
            return fieldKind is Kind.I or Kind.L or Kind.B or Kind.S
                ? Kind.L
                : throw new UnsupportedConstructException(
                    "float/double struct field in a long kernel (64-bit integer gang)", at.GetLocation());
        }

        if (_d)
            return Kind.D;
        return SpmdGenerator.LaneKind(fieldKind);
    }

    /// <summary>
    /// Broadcast a whole uniform [SpmdStruct] parameter into its varying companion
    /// (ISPC's implicit uniform→varying struct conversion): every field gang takes the
    /// scalar field's value, array members one gang per element.
    /// </summary>
    private string BroadcastStruct(string name, string structType)
    {
        var si = _structs[structType];
        var sets = new List<string>();
        foreach (var f in si.Fields)
        {
            string gangType = VType(SpmdGenerator.LaneKind(f.Kind));
            if (f.IsArray)
            {
                for (int k = 0; k < f.ArrayLength; k++)
                    sets.Add($"{f.GangName(k)} = new {gangType}({name}.{f.Name}[{k}])");
            }
            else
            {
                sets.Add($"{f.Name} = new {gangType}({name}.{f.Name})");
            }
        }

        return $"new {si.VName} {{ {string.Join(", ", sets)} }}";
    }

    /// <summary>
    /// A struct-valued expression: local, <c>new S{...}</c>/<c>new S(...)</c>, helper call, or ternary.
    /// </summary>
    private (string Code, string StructType) VecStruct(ExpressionSyntax e)
    {
        switch (e)
        {
            case ParenthesizedExpressionSyntax p:
                return VecStruct(p.Expression);
            case IdentifierNameSyntax id when _structLocals.TryGetValue(id.Identifier.Text, out string? st):
                return (id.Identifier.Text, st);
            case IdentifierNameSyntax uid when _params.TryGetValue(uid.Identifier.Text, out var up) &&
                    up.PKind == ParamKind.UniformStruct:
            {
                if (Wide)
                {
                    throw new UnsupportedConstructException(
                        "a uniform struct value in a 64-bit (double/long) kernel", e.GetLocation());
                }

                return (BroadcastStruct(uid.Identifier.Text, up.StructType!), up.StructType!);
            }
            case ElementAccessExpressionSyntax ea when TryStructBufferField(ea, out string? bn, out string? bs, out string? bidx):
            {
                // Whole-struct read 'buf[i]' → construct the varying struct from each field's gang load.
                var si = _structs[bs];
                if (si.Fields.Count > 1)
                    Warn(Descriptors.GatherPerf, ea, ea.ToString());
                string fields = string.Join(", ", si.Fields.Select(f => StructFieldGather(bn, bs, f.Name, bidx)));
                return ($"new {si.VName}({fields})", bs);
            }
            case ObjectCreationExpressionSyntax oc:
                return VecStructNew(oc);
            case InvocationExpressionSyntax call when TryResolveHelper(call, out var fnInfo, out string helperName) &&
                    _structs.ContainsKey(fnInfo.ReturnType):
                return ($"{helperName}({EmitCallArgs(call, fnInfo)})", fnInfo.ReturnType);
            case ConditionalExpressionSyntax tern:
            {
                var (code, structType) = VecStruct(tern.WhenTrue);
                var (falseCode, _) = VecStruct(tern.WhenFalse);
                return ($"{VName(structType)}.Select({Mask(tern.Condition)}, {code}, {falseCode})", structType);
            }
            default:
                throw new UnsupportedConstructException(
                    $"struct expression '{Trunc(e)}' (use a local, 'new S{{...}}', 'new S(...)', a helper call, or a ternary)", e.GetLocation());
        }
    }

    private (string Code, string StructType) VecStructNew(ObjectCreationExpressionSyntax oc)
    {
        string type = oc.Type.ToString();
        if (!_structs.TryGetValue(type, out var si))
            throw new UnsupportedConstructException($"'new {type}' (not a [SpmdStruct])", oc.GetLocation());
        string vt = si.VName;

        // Zero-argument construction 'new S()' → all-zero gangs (same as 'default').
        if (oc.Initializer == null && (oc.ArgumentList == null || oc.ArgumentList.Arguments.Count == 0))
            return ("default", type);

        // Object initializer: new S { x = a, arr = new float[]{ e0, e1, ... }, ... }
        if (oc.Initializer != null)
        {
            var sets = new List<string>();
            foreach (var ex in oc.Initializer.Expressions)
            {
                if (ex is not AssignmentExpressionSyntax a || a.Left is not IdentifierNameSyntax fn)
                    throw new UnsupportedConstructException($"struct initializer '{Trunc(ex)}'", ex.GetLocation());
                var field = si.Fields.FirstOrDefault(x => x.Name == fn.Identifier.Text)
                    ?? throw new UnsupportedConstructException($"field '{fn.Identifier.Text}' on struct '{type}'", ex.GetLocation());
                if (field.IsArray)
                {
                    // 'arr = new float[N]' (sized, no initializer) → zero-filled; leave the gangs at
                    // their default (0), matching the scalar array's zero-init, and emit no sets.
                    if (a.Right is ArrayCreationExpressionSyntax { Initializer: null })
                        continue;
                    // 'arr = new float[]{ e0, e1 }' → gang assignments 'arr_0 = e0, arr_1 = e1'.
                    var elems = ExtractArrayElements(a.Right, field.ArrayLength);
                    for (int i = 0; i < field.ArrayLength; i++)
                        sets.Add($"{field.GangName(i)} = {Coerce(Vec(elems[i]), SpmdGenerator.LaneKind(field.Kind), elems[i])}");
                }
                else
                {
                    sets.Add($"{field.Name} = {Coerce(Vec(a.Right), SpmdGenerator.LaneKind(field.Kind), a.Right)}");
                }
            }

            return ($"new {vt} {{ {string.Join(", ", sets)} }}", type);
        }
        // Positional constructor: new S(a, b, ...), args map to fields in declaration order.
        if (si.HasArrayField)
        {
            throw new UnsupportedConstructException(
                $"positional 'new {type}(...)' isn't supported for a struct with array members (use an object initializer, e.g. 'new {type} {{ f = new float[]{{ ... }} }}')", oc.GetLocation());
        }

        var ctorArgs = oc.ArgumentList?.Arguments ?? default;
        if (ctorArgs.Count != si.Fields.Count)
        {
            throw new UnsupportedConstructException(
                $"'new {type}(...)' expects {si.Fields.Count} field args (or use 'new {type} {{ field = ... }}')", oc.GetLocation());
        }

        var ctor = new List<string>();
        for (int i = 0; i < ctorArgs.Count; i++)
            ctor.Add(Coerce(Vec(ctorArgs[i].Expression), SpmdGenerator.LaneKind(si.Fields[i].Kind), ctorArgs[i].Expression));
        return ($"new {vt}({string.Join(", ", ctor)})", type);
    }

    /// <summary>
    /// Pull the N element expressions from an array-member initializer:
    /// <c>new float[]{ ... }</c>, <c>new[]{ ... }</c>, or a bare <c>{ ... }</c> initializer.
    /// </summary>
    private List<ExpressionSyntax> ExtractArrayElements(ExpressionSyntax e, int n)
    {
        List<ExpressionSyntax>? xs = e switch
        {
            ArrayCreationExpressionSyntax { Initializer: { } init } => [.. init.Expressions],
            ImplicitArrayCreationExpressionSyntax { Initializer: { } init2 } => [.. init2.Expressions],
            InitializerExpressionSyntax init3 => [.. init3.Expressions],
            _ => null,
        };
        if (xs is null)
        {
            throw new UnsupportedConstructException(
                $"array-member initializer '{Trunc(e)}' (use 'new float[]{{ ... }}')", e.GetLocation());
        }

        if (xs.Count != n)
        {
            throw new UnsupportedConstructException(
                $"array-member initializer has {xs.Count} elements, expected {n}", e.GetLocation());
        }

        return xs;
    }

    /// <summary>
    /// Coerce a call's arguments to the helper's parameter types (primitive or struct).
    /// </summary>
    private string EmitCallArgs(InvocationExpressionSyntax call, FunctionInfo fn)
    {
        var args = call.ArgumentList.Arguments;
        if (args.Count != fn.Parameters.Count)
        {
            throw new UnsupportedConstructException(
                $"call to '{fn.Name}' expects {fn.Parameters.Count} arguments", call.GetLocation());
        }

        var parts = new List<string>();
        for (int i = 0; i < args.Count; i++)
        {
            string ptype = fn.Parameters[i].Type;
            if (_structs.ContainsKey(ptype))
                parts.Add(VecStruct(args[i].Expression).Code);
            else
                parts.Add(Coerce(Vec(args[i].Expression), SpmdGenerator.KindOfScalar(ptype, call.GetLocation()), args[i].Expression));
        }

        return string.Join(", ", parts);
    }

    // Struct-buffer parameter access (buf[i].field). Implemented in phase 2.
    private readonly Dictionary<string, string> _structBuffers = [];   // param name → struct type
    private bool TryStructBufferField(ElementAccessExpressionSyntax ea, out string bufName, out string bufStruct, out string idx)
    {
        bufName = "";
        bufStruct = "";
        idx = "__i";
        if (ea.Expression is not IdentifierNameSyntax id)
            return false;
        if (!_structBuffers.TryGetValue(id.Identifier.Text, out bufStruct))
            return false;
        bufName = id.Identifier.Text;
        if (ea.ArgumentList.Arguments.Count != 1)
            return false;
        if (!TryClassifyAffine(ea.ArgumentList.Arguments[0].Expression, out string? off))
            return false;
        idx = off == "0" ? "__i" : $"(__i + ({off}))";
        return true;
    }

    /// <summary>
    /// Load one field of a gang of struct-buffer elements. The struct buffer is viewed as a
    /// flat array of its (single) field type; field <c>f</c> of element e sits at <c>e*N + f</c>, a
    /// stride-N slice, a contiguous gang load when N==1, else a strided load (<c>Memory.LoadStrided</c>).
    /// </summary>
    private string StructFieldGather(string bufName, string structType, string field, string baseIdx)
    {
        var si = _structs[structType];
        int n = si.Fields.Count;
        int fi = si.Fields.FindIndex(f => f.Name == field);
        var k = si.Fields[fi].Kind;
        string flat = SpmdGenerator.StructFlatView(bufName, k, !si.AllSameKind);
        if (n == 1)
            return $"{VType(k)}.Load({flat}, {baseIdx})";
        // Field fi of structs base..base+w-1: a regular stride-n pattern. For float/int fields the
        // runtime picks a de-interleave (NEON ld2/ld3/ld4, Vector.Unzip on .NET 11) where one
        // exists, else gathers. 64-bit fields in a 32-bit kernel are VDouble2/VLong2 pairs, which
        // only the widening gather produces.
        if (!Wide && k is Kind.F or Kind.I)
            return $"Memory.LoadStrided({flat}, {baseIdx}, {n}, {fi})";
        string idxVec = $"(({IntT}.ProgramIndex + ({baseIdx})) * {n} + {fi})";
        return $"Memory.Gather({flat}, {idxVec}, {GatherMask}, 0)";
    }

    /// <summary>
    /// Store to <c>buf[i].field = expr</c> (with optional compound op).
    /// </summary>
    private void EmitStructFieldStore(string bufName, string structType, string field, string baseIdx,
        AssignmentExpressionSyntax asg, string op, string? mask, string indent, StringBuilder sb)
    {
        var k = FieldKind(structType, field, asg);
        if (op != "=" && _structs[structType].Fields.Count > 1)
        {
            throw new UnsupportedConstructException(
                $"compound '{op}' on struct-buffer field '{field}' (only '=' supported for AoS scatter)", asg.GetLocation());
        }

        string rhs = op == "="
            ? Coerce(Vec(asg.Right), k, asg.Right)
            : CombineCompoundOnExpr(op, StructFieldGather(bufName, structType, field, baseIdx), asg, k);
        EmitStructFieldStoreRaw(bufName, structType, field, baseIdx, rhs, mask, indent, sb);
    }

    /// <summary>
    /// Store an already-lowered value into one field of a gang of struct-buffer elements
    /// (contiguous when the struct has one field, else an AoS scatter).
    /// </summary>
    private void EmitStructFieldStoreRaw(string bufName, string structType, string field, string baseIdx,
        string valueCode, string? mask, string indent, StringBuilder sb)
    {
        var si = _structs[structType];
        int n = si.Fields.Count;
        int fi = si.Fields.FindIndex(f => f.Name == field);
        var k = si.Fields[fi].Kind;
        string flat = SpmdGenerator.StructFlatView(bufName, k, !si.AllSameKind);
        string vt = VType(k);
        if (n == 1)
        {
            _ = sb.AppendLine(mask == null
                ? $"{indent}({valueCode}).Store({flat}, {baseIdx});"
                : $"{indent}{vt}.Select({mask}, {valueCode}, {vt}.Load({flat}, {baseIdx})).Store({flat}, {baseIdx});");
            return;
        }

        if (!Wide && k is Kind.F or Kind.I)
        {
            _ = sb.AppendLine($"{indent}Memory.StoreStrided({flat}, {baseIdx}, {n}, {fi}, {valueCode}, {ScatterMask(mask)});");
            return;
        }

        string idxVec = $"(({IntT}.ProgramIndex + ({baseIdx})) * {n} + {fi})";
        _ = sb.AppendLine($"{indent}Memory.Scatter({flat}, {idxVec}, {valueCode}, {ScatterMask(mask)});");
    }

    /// <summary>
    /// Resolve a call to a <c>[SpmdFunction]</c> helper's varying companion, yielding the name
    /// to emit: a bare call stays bare (the companion lands in this same partial type), a
    /// qualified call is emitted fully qualified, since the generated file has no <c>using</c>
    /// directives of its own to lean on.
    /// </summary>
    private bool TryResolveHelper(InvocationExpressionSyntax call, out FunctionInfo fn, out string emitName)
    {
        fn = null!;
        emitName = "";
        switch (call.Expression)
        {
            case IdentifierNameSyntax bare when _functions.TryGetValue(bare.Identifier.Text, out var bareFn):
                fn = bareFn;
                emitName = bareFn.Name;
                return true;
            case MemberAccessExpressionSyntax ma when _functions.TryGetValue(ma.ToString().Replace(" ", ""), out var qualFn):
                fn = qualFn;
                emitName = qualFn.QualifiedName;
                return true;
            default:
                return false;
        }
    }

    private (string Code, Kind Kind) VecCall(InvocationExpressionSyntax call)
    {
        string callee = call.Expression.ToString().Replace(" ", "");

        // A call to another [SpmdFunction] returning a primitive → its varying companion.
        // Bare ('Lerp') resolves within this type; qualified ('Dist.Normal') anywhere.
        if (TryResolveHelper(call, out var fnInfo, out string helperName))
        {
            if (_structs.ContainsKey(fnInfo.ReturnType))
            {
                throw new UnsupportedConstructException(
                    $"struct-returning call '{fnInfo.Name}' used where a scalar is expected", call.GetLocation());
            }

            string callArgs = EmitCallArgs(call, fnInfo);
            return ($"{helperName}({callArgs})", SpmdGenerator.KindOfScalar(fnInfo.ReturnType, call.GetLocation()));
        }

        if (!Wide && callee is "LaneBits.PopCount" or "LaneBits.LeadingZeros" or "LaneBits.TrailingZeros")
        {
            var operand = call.ArgumentList.Arguments[0].Expression;
            return ($"{callee}({Coerce(Vec(operand), Kind.I, operand)})", Kind.I);
        }

        string fn = callee switch
        {
            "Math.Sqrt" or "MathF.Sqrt" => "Sqrt",
            "Math.Abs" or "MathF.Abs" => "Abs",
            "Math.Min" or "MathF.Min" => "Min",
            "Math.Max" or "MathF.Max" => "Max",
            "Math.Sin" or "MathF.Sin" => "Sin",
            "Math.Cos" or "MathF.Cos" => "Cos",
            "Math.Tan" or "MathF.Tan" => "Tan",
            "Math.Exp" or "MathF.Exp" => "Exp",
            "Math.Log" or "MathF.Log" => "Log",
            "Math.Pow" or "MathF.Pow" => "Pow",
            "Math.Tanh" or "MathF.Tanh" => "Tanh",
            "Math.Floor" or "MathF.Floor" => "Floor",
            // C#'s one-argument Round rounds ties to even; VectorMath.Round is ties-away-from-zero.
            "Math.Round" or "MathF.Round" => "RoundToEven",
            "Math.Clamp" or "MathF.Clamp" => "Clamp",
            "Math.Atan" or "MathF.Atan" => "Atan",
            "Math.Atan2" or "MathF.Atan2" => "Atan2",
            "Math.Asin" or "MathF.Asin" => "Asin",
            "Math.Acos" or "MathF.Acos" => "Acos",
            "Math.Cbrt" or "MathF.Cbrt" => "Cbrt",
            "MathF.FusedMultiplyAdd" or "Math.FusedMultiplyAdd" => "!FMA",
            "Spmd.MultiplyHighUnsigned" or "IspcSharp.Spmd.MultiplyHighUnsigned" => "!MULHI",
            _ => null,
        } ?? throw new UnsupportedConstructException($"call to '{callee}' (no VectorMath mapping)", call.GetLocation());

        // Long kernels only have integer math, Min/Max/Abs (no transcendentals on 64-bit ints).
        if (_l && fn is not ("Min" or "Max" or "Abs"))
        {
            throw new UnsupportedConstructException(
                $"'{callee}' on long lanes (only Math.Min/Max/Abs are available for 64-bit integers)", call.GetLocation());
        }

        // VectorMath has VFloat, VDouble, and VDouble2 overloads under the same names,
        // so the emitted call text is identical, only the argument coercion differs.
        // If any argument is double (a VDouble2 in float kernels), the whole call is
        // computed in double precision, mirroring C# overload resolution.
        var callArgs2 = call.ArgumentList.Arguments.Select(a => a.Expression).ToList();
        if (fn == "RoundToEven" && callArgs2.Count == 2)
        {
            // Math.Round(x, MidpointRounding.X): the mode is a compile-time choice of function.
            string mode = callArgs2[1].ToString().Replace(" ", "");
            fn = mode.EndsWith("MidpointRounding.AwayFromZero") ? "Round"
                : mode.EndsWith("MidpointRounding.ToEven") ? "RoundToEven"
                : throw new UnsupportedConstructException(
                    $"'{callee}' with second argument '{Trunc(callArgs2[1])}' (only MidpointRounding.ToEven / MidpointRounding.AwayFromZero)",
                    call.GetLocation());
            callArgs2.RemoveAt(1);
        }

        // Validate a pair of lookups against the same bound together. Only
        // reorder pure index arithmetic, never other reads or throwing operations.
        static bool PureIndex(ElementAccessExpressionSyntax read)
            => read.ArgumentList.Arguments.Count == 1 &&
            read.ArgumentList.DescendantNodes().All(n => n is ArgumentSyntax or LiteralExpressionSyntax or
                ParenthesizedExpressionSyntax or IdentifierNameSyntax or BinaryExpressionSyntax { OperatorToken.Text: "+" or "-" or "*" });

        if (fn is "Min" or "Max" && _contiguous != null && !Wide && _profile == null && _exprMask == null &&
            callArgs2.Count == 2 && callArgs2[0] is ElementAccessExpressionSyntax first &&
            callArgs2[1] is ElementAccessExpressionSyntax second && first.Expression is IdentifierNameSyntax table &&
            second.Expression.ToString() == table.Identifier.Text &&
            _params.TryGetValue(table.Identifier.Text, out var source) && source.PKind == ParamKind.IntArray &&
            !TryGetContiguousIndex(first, out _, out _) && !TryGetContiguousIndex(second, out _, out _) &&
            PureIndex(first) && PureIndex(second))
        {
            string name = _contiguous.Table(source.Name);
            var left = first.ArgumentList.Arguments[0].Expression;
            var right = second.ArgumentList.Arguments[0].Expression;
            string x = Coerce(Vec(left), Kind.I, left);
            string y = Coerce(Vec(right), Kind.I, right);
            return ($"Memory.GatherExtremum({name}, {x}, {y}, {(fn == "Max" ? "true" : "false")})", Kind.I);
        }

        var vecArgs = callArgs2
            .Select(a => (Value: Vec(a), Node: a))
            .ToArray();
        // Min/Max/Abs over 64-bit integer lanes stay in long precision (VLong2), the same way
        // a double argument pins the call to double, VectorMath has matching VLong2 overloads.
        bool longIntCall = !_l && fn is "Min" or "Max" or "Abs" &&
            vecArgs.Any(a => a.Value.Kind == Kind.L) &&
            vecArgs.All(a => a.Value.Kind is Kind.L or Kind.I);
        // Min/Max/Abs over pure int lanes stay int (hardware pminsd/pmaxsd/pabsd), matching
        // C#'s Math.Min(int, int) overload instead of detouring through float. This is also
        // the byte/short clamp path: Math.Min(x + 60, 255) on widened narrow lanes.
        bool intCall = !_l && !_d && fn is "Min" or "Max" or "Abs" or "Clamp" &&
            vecArgs.All(a => a.Value.Kind == Kind.I);
        // Spmd.MultiplyHighUnsigned is int-only in both directions — it reinterprets its
        // operands as unsigned 32-bit and yields the top 32 bits of the product — so it pins
        // the call to int lanes instead of joining the float/double promotion above.
        var target = fn == "!MULHI"
            ? Kind.I
            : _d || vecArgs.Any(a => a.Value.Kind == Kind.D)
            ? Kind.D
            : longIntCall
            ? Kind.L
            : intCall
            ? Kind.I
            : LaneFloatKind;
        string[] args = [.. vecArgs.Select(a => CoerceCode(a.Value, target, a.Node))];
        string code = fn switch
        {
            "!FMA" => $"{VType(target)}.MulAdd({string.Join(", ", args)})",
            "!MULHI" => $"VInt.MultiplyHighUnsigned({string.Join(", ", args)})",
            _ => $"VectorMath.{fn}({string.Join(", ", args)})",
        };
        return (code, target);
    }

    internal string Mask(ExpressionSyntax e) => e switch
    {
        ParenthesizedExpressionSyntax p => $"({Mask(p.Expression)})",
        PrefixUnaryExpressionSyntax { OperatorToken.Text: "!" } not => $"(!{Mask(not.Operand)})",
        BinaryExpressionSyntax bin => MaskBin(bin),
        _ => throw new UnsupportedConstructException($"condition '{Trunc(e)}'", e.GetLocation()),
    };

    private string MaskBin(BinaryExpressionSyntax bin)
    {
        string op = bin.OperatorToken.Text;
        if (op is "&&" or "||")
        {
            // Short-circuit: the right operand only "runs" for lanes the left one lets through,
            // so its faulting operations (integer divide, gather) are guarded by that lane set.
            string left = Mask(bin.Left);
            string? outer = _exprMask;
            string pass = op == "&&" ? left : $"!{left}";
            _exprMask = outer == null ? (op == "&&" ? left : $"({pass})") : $"({outer} & {pass})";
            string right = Mask(bin.Right);
            _exprMask = outer;
            return op == "&&" ? $"({left} & {right})" : $"({left} | {right})";
        }

        var l = Vec(bin.Left);
        var r = Vec(bin.Right);
        var kind = Promote(l.Kind, r.Kind);
        string lc = CoerceCode(l, kind, bin.Left);
        string rc = CoerceCode(r, kind, bin.Right);
        string vt = VType(kind);

        return op switch
        {
            "<" or ">" or "<=" or ">=" => $"({lc} {op} {rc})",
            "==" => $"{vt}.Eq({lc}, {rc})",
            "!=" => $"{vt}.Neq({lc}, {rc})",
            _ => throw new UnsupportedConstructException($"condition operator '{op}'", bin.GetLocation()),
        };
    }

    private string Coerce((string Code, Kind Kind) v, Kind target, SyntaxNode at)
        => CoerceCode(v, target, at);

    private string CoerceCode((string Code, Kind Kind) v, Kind target, SyntaxNode at)
    {
        if (v.Kind == target)
            return v.Code;
        if (v.Kind == Kind.I && target == Kind.F)
            return $"({v.Code}).ToFloat()";
        // float -> int requires an explicit cast in the source, which arrives via CastExpr.
        if (v.Kind == Kind.F && target == Kind.I)
            return $"VInt.FromFloatTruncate({v.Code})";
        // Implicit float/int -> double widening in float/int kernels (mirrors C#):
        // values become VDouble2 pairs at full gang width.
        if (!_d && target == Kind.D && v.Kind == Kind.F)
            return $"VDouble2.FromFloat({v.Code})";
        if (!_d && target == Kind.D && v.Kind == Kind.I)
            return $"VDouble2.FromInt({v.Code})";
        // int -> long widening in float/int kernels (mirrors C#): values become VLong2 pairs.
        // (float -> long only via an explicit cast; both flow through here.)
        if (!_l && target == Kind.L && v.Kind == Kind.I)
            return $"VLong2.FromInt({v.Code})";
        if (!_l && target == Kind.L && v.Kind == Kind.F)
            return $"VLong2.FromFloatTruncate({v.Code})";
        // long -> double widening in float/int kernels (mirrors C#).
        if (!_d && !_l && target == Kind.D && v.Kind == Kind.L)
            return $"({v.Code}).ToDouble2()";
        // double -> float/int and long -> float/int narrowing requires an explicit cast (CastExpr).
        throw new UnsupportedConstructException($"lane conversion at '{Trunc(at)}'", at.GetLocation());
    }

    /// <summary>
    /// Recognize a contiguous gang index: an affine sum where exactly one additive term has
    /// unit stride in the loop variable (the loop var itself, or an affine-in-lane local) and
    /// every other term is uniform, 'buf[i]', 'buf[i + u]', 'buf[i + a + b]', 'buf[even]'
    /// (where 'int even = i + k'), 'buf[y*width + x]', etc.
    /// Returns the scalar base-index expression ("__i" or "__i + (uniform sum)").
    /// </summary>
    private bool TryGetContiguousIndex(ElementAccessExpressionSyntax ea, out string bufferName, out string indexExpr)
    {
        bufferName = ea.Expression.ToString();
        indexExpr = "__i";
        if (ea.ArgumentList.Arguments.Count != 1)
            return false;
        if (!TryClassifyAffine(ea.ArgumentList.Arguments[0].Expression, out string? offset))
            return false;
        indexExpr = offset == "0" ? "__i" : $"__i + ({offset})";
        return true;
    }

    /// <summary>
    /// Classify an index expression as affine-in-lane with unit stride: exactly one additive
    /// term is the loop variable or an affine-in-lane local, and every other term is uniform.
    /// Yields the uniform base offset ("0" when there is none). Used for both contiguous
    /// buffer access and to propagate affine-ness through 'int odd = even + half'.
    /// </summary>
    private bool TryClassifyAffine(ExpressionSyntax e, out string offset)
    {
        offset = "0";
        if (_compact)
            return false;
        var terms = new List<(ExpressionSyntax Expr, bool Negative)>();
        FlattenAdditive(e, terms, negative: false);

        var uniformParts = new List<string>();
        int unitStride = 0;
        foreach (var (t, negative) in terms)
        {
            var tt = Unparen(t);
            if (tt is IdentifierNameSyntax lv && lv.Identifier.Text == _loopVar)
            {
                if (negative)
                    return false;   // 'u - i' walks backwards: stride -1, not a contiguous gang
                unitStride++;
                continue;
            }

            if (tt is IdentifierNameSyntax al && _affineOffset.TryGetValue(al.Identifier.Text, out string? innerOff))
            {
                if (negative)
                    return false;
                unitStride++;
                if (innerOff != "0")
                    uniformParts.Add(innerOff.Contains(' ') ? $"({innerOff})" : innerOff);
                continue;
            }

            if (IsUniformExpression(tt))
            {
                // A subtracted uniform term ('i - 1', 'i - half') is just a negative offset.
                // Anything but a simple operand is parenthesized so joining the terms with '+'
                // can't regroup it ('i + k + (a << 1)' must not become 'k + a << 1').
                bool simple = tt is IdentifierNameSyntax or LiteralExpressionSyntax or MemberAccessExpressionSyntax
                    or InvocationExpressionSyntax or ElementAccessExpressionSyntax;
                string part = simple ? tt.ToString() : $"({tt})";
                uniformParts.Add(negative ? $"-{part}" : part);
                continue;
            }

            return false;   // a lane-varying term that isn't unit-stride → not contiguous
        }

        if (unitStride != 1)
            return false;

        offset = uniformParts.Count == 0 ? "0" : string.Join(" + ", uniformParts);
        return true;
    }

    /// <summary>
    /// Split an index expression into its signed additive terms: 'i + a - (b - c)' yields
    /// +i, +a, -b, +c.
    /// </summary>
    private static void FlattenAdditive(ExpressionSyntax e, List<(ExpressionSyntax Expr, bool Negative)> terms, bool negative)
    {
        e = Unparen(e);
        if (e is BinaryExpressionSyntax { OperatorToken.Text: "+" or "-" } b)
        {
            FlattenAdditive(b.Left, terms, negative);
            FlattenAdditive(b.Right, terms, b.OperatorToken.Text == "-" ? !negative : negative);
        }
        else
        {
            terms.Add((e, negative));
        }
    }

    private static ExpressionSyntax Unparen(ExpressionSyntax e)
        => e is ParenthesizedExpressionSyntax p ? Unparen(p.Expression) : e;

    /// <summary>
    /// True for a <c>default</c> / <c>default(T)</c> initializer (a zeroed struct).
    /// </summary>
    private static bool IsDefaultExpr(ExpressionSyntax e)
        => e.IsKind(SyntaxKind.DefaultLiteralExpression) || e is DefaultExpressionSyntax;

    /// <summary>
    /// Lower buf[non-loop-index] to Memory.Gather(buf, indices).
    /// The index expression is evaluated as a VInt (per-lane indices), then gathered.
    /// </summary>
    private (string Code, Kind Kind) EmitGather(
        ElementAccessExpressionSyntax ea, string bufName, ParamInfo p)
    {
        if (ea.ArgumentList.Arguments.Count != 1)
        {
            throw new UnsupportedConstructException(
                $"multi-dimensional gather from '{bufName}' (only single-index a[expr] supported)", ea.GetLocation());
        }

        var idxExpr = ea.ArgumentList.Arguments[0].Expression;
        if (!Wide && !p.IsHalf && p.ElemKind is Kind.I or Kind.F &&
            idxExpr is InvocationExpressionSyntax { ArgumentList.Arguments.Count: 1 } hint &&
            hint.Expression.ToString() is "Spmd.CoherentIndex" or "IspcSharp.Spmd.CoherentIndex")
        {
            var arg = hint.ArgumentList.Arguments[0].Expression;
            string indices = Coerce(Vec(arg), Kind.I, arg);
            string suffix = _exprMask == null && _profile == null ? "" : ", " + GatherMask;
            return ($"Memory.GatherCoherent({bufName}, {indices}{suffix})", p.ElemKind);
        }

        Warn(Descriptors.GatherPerf, ea, ea.ToString());
        if (p.IsHalf)
            return ($"HalfIO.Gather({bufName}, {Coerce(Vec(idxExpr), Kind.I, idxExpr)}, {GatherMask})", Kind.F);

        // Byte/short buffers (32-bit kernels only; wide kernels reject narrow buffers at
        // the mode check): a widening gather into int lanes — a per-lane loop, since no
        // 8/16-bit hardware gather exists. Masked so inactive lanes never read.
        if (p.ElemKind is Kind.B or Kind.S)
        {
            string nIdx = Coerce(Vec(idxExpr), Kind.I, idxExpr);
            return ($"Memory.Gather({bufName}, {nIdx}, {GatherMask}, 0)", Kind.I);
        }

        // Long kernels index with VLong directly (the lane expression is already 64-bit).
        // Inside divergent flow the gather takes the execution mask: inactive lanes carry
        // whatever index they had (often the very value the branch tests for, as in
        // 'if (j >= 0) x = table[j]'), so they must not be read.
        string gmask = GatherMask;
        if (_l)
        {
            string idxL = Coerce(Vec(idxExpr), Kind.L, idxExpr);
            return ($"Memory.Gather({bufName}, {idxL}, {gmask}, 0L)", Kind.L);
        }

        // Double kernels index with VLong (truncated from the double lane expression).
        if (_d)
        {
            string idxD = Coerce(Vec(idxExpr), Kind.D, idxExpr);
            return ($"Memory.Gather({bufName}, VLong.FromDoubleTruncate({idxD}), {gmask}, 0d)", Kind.D);
        }

        string idx = Coerce(Vec(idxExpr), Kind.I, idxExpr);

        if (_exprMask == null && _profile == null)
            return (_contiguous?.Gather(bufName, idx) ?? $"Memory.Gather({bufName}, {idx})", p.ElemKind);

        // Memory.Gather(ReadOnlySpan<float>, VInt, VMask, float) → VFloat
        // Memory.Gather(ReadOnlySpan<int>, VInt, VMask, int) → VInt
        return p.ElemKind == Kind.F
            ? ($"Memory.Gather({bufName}, {idx}, {gmask}, 0f)", Kind.F)
            : ($"Memory.Gather({bufName}, {idx}, {gmask}, 0)", Kind.I);
    }

    /// <summary>
    /// Recognize a known scalar constant member (MathF.PI, float.MaxValue, int.MinValue, ...).
    /// </summary>
    private bool TryConstMember(MemberAccessExpressionSyntax ma, out (string, Kind) result)
    {
        result = default;
        string member = ma.Name.Identifier.Text;
        if (member is not ("PI" or "E" or "Tau" or "MaxValue" or "MinValue"
            or "Epsilon" or "NaN" or "PositiveInfinity" or "NegativeInfinity"))
        {
            return false;
        }

        string full = ma.ToString().Replace(" ", "");
        Kind k;
        if (full.StartsWith("MathF.") || full.StartsWith("float."))
            k = Kind.F;
        else if (full.StartsWith("Math.") || full.StartsWith("double."))
            k = Kind.D;
        else if (full.StartsWith("int.") || full.StartsWith("byte.") || full.StartsWith("short."))
            k = Kind.I;
        else
            return false;

        if (_d)
            k = Kind.D;   // double kernel: everything is a VDouble lane
        result = ($"new {VType(k)}({ma})", k);
        return true;
    }

    /// <summary>
    /// Lower a 2-D array read a[i, j] to a contiguous load (row-major) or a gather.
    /// </summary>
    private (string Code, Kind Kind) Emit2DLoad(ElementAccessExpressionSyntax ea, ParamInfo p)
    {
        var idx0 = ea.ArgumentList.Arguments[0].Expression;
        var idx1 = ea.ArgumentList.Arguments[1].Expression;
        if (TryGet2DContiguous(idx0, idx1, p.ColsName, out string? flatBase))
            return (_contiguous?.Load(p, VType(p.ElemKind)) ?? $"{VType(p.ElemKind)}.Load({p.FlatName}, {flatBase})", p.ElemKind);

        Warn(Descriptors.GatherPerf, ea, ea.ToString());
        string flatIdx = Build2DFlatIndex(idx0, idx1, p.ColsName);
        string gmask = GatherMask;
        if (_l)
            return ($"Memory.Gather({p.FlatName}, {flatIdx}, {gmask}, 0L)", Kind.L);
        if (_d)
            return ($"Memory.Gather({p.FlatName}, {flatIdx}, {gmask}, 0d)", Kind.D);
        if (p.ElemKind == Kind.F)
            return ($"Memory.Gather({p.FlatName}, {flatIdx}, {gmask}, 0f)", Kind.F);
        return ($"Memory.Gather({p.FlatName}, {flatIdx}, {gmask}, 0)", Kind.I);
    }

    /// <summary>
    /// Lower a 2-D array store a[i, j] = ... to a contiguous store or a scatter.
    /// </summary>
    private void Emit2DStore(ElementAccessExpressionSyntax ea, ParamInfo p,
        AssignmentExpressionSyntax asg, string op, string? mask, string indent, StringBuilder sb)
    {
        var idx0 = ea.ArgumentList.Arguments[0].Expression;
        var idx1 = ea.ArgumentList.Arguments[1].Expression;
        var ek = p.ElemKind;

        if (TryGet2DContiguous(idx0, idx1, p.ColsName, out string? flatBase))
        {
            string vtype = VType(ek);
            string load = _contiguous?.Load(p, vtype) ?? $"{vtype}.Load({p.FlatName}, {flatBase})";
            string rhs = CombineCompoundOnExpr(op, load, asg, ek);
            if (_contiguous != null)
            {
                string value = mask == null ? rhs : $"{vtype}.Select({mask}, {rhs}, {load})";
                _ = sb.AppendLine(indent + _contiguous.Store(p, value));
                return;
            }

            _ = mask == null
                ? sb.AppendLine($"{indent}({rhs}).Store({p.FlatName}, {flatBase});")
                : sb.AppendLine($"{indent}{vtype}.Select({mask}, {rhs}, {load}).Store({p.FlatName}, {flatBase});");
            return;
        }

        if (op != "=")
        {
            throw new UnsupportedConstructException(
                $"compound scatter '{op}' on 2-D array '{p.Name}' (only '=' supported for non-contiguous stores)", asg.GetLocation());
        }

        Warn(Descriptors.ScatterPerf, ea, ea.ToString());
        string flatIdx = Build2DFlatIndex(idx0, idx1, p.ColsName);
        string val = Coerce(Vec(asg.Right), ek, asg.Right);
        string maskArg = ScatterMask(mask);
        _ = sb.AppendLine($"{indent}Memory.Scatter({p.FlatName}, {flatIdx}, {val}, {maskArg});");
    }

    /// <summary>
    /// A 2-D access is contiguous iff the row index is uniform and the column index is the
    /// loop variable (optionally plus a uniform offset): a[row, k] → flat 'row*cols + k',
    /// coefficient 1 on the lane. Returns the scalar base index for a gang Load/Store.
    /// </summary>
    private bool TryGet2DContiguous(ExpressionSyntax idx0, ExpressionSyntax idx1, string cols, out string flatBase)
    {
        flatBase = "";
        // Contiguous iff the row index is uniform and the column index is unit-stride in the
        // loop variable (the loop var, loop var + uniform, or an affine-in-lane local).
        if (!IsUniformExpression(idx0))
            return false;
        if (!TryClassifyAffine(idx1, out string? colOff))
            return false;

        string rowOffset = $"({idx0}) * ({cols})";
        string off = colOff == "0" ? rowOffset : $"{rowOffset} + ({colOff})";
        flatBase = $"__i + ({off})";
        return true;
    }

    /// <summary>
    /// Build the per-lane flat index 'idx0*cols + idx1' as a VInt (or VLong in double kernels).
    /// </summary>
    private string Build2DFlatIndex(ExpressionSyntax idx0, ExpressionSyntax idx1, string cols)
    {
        string colsB = Wide ? $"new VLong((long){cols})" : $"new VInt({cols})";
        return $"({BuildIntIndex(idx0)} * {colsB} + {BuildIntIndex(idx1)})";
    }

    /// <summary>
    /// Build an integer index lane expression (VInt, or VLong in 64-bit kernels) from
    /// affine index syntax, the loop variable becomes ProgramIndex+base, uniforms broadcast.
    /// </summary>
    private string BuildIntIndex(ExpressionSyntax e)
    {
        if (IsUniformExpression(e))
            return Wide ? $"new VLong((long)({e}))" : $"new VInt({e})";
        return e switch
        {
            ParenthesizedExpressionSyntax p => $"({BuildIntIndex(p.Expression)})",
            IdentifierNameSyntax id when id.Identifier.Text == _loopVar
                => Wide ? "(VLong.ProgramIndex + (long)__i)" : "(VInt.ProgramIndex + __i)",
            BinaryExpressionSyntax bin when bin.OperatorToken.Text is "+" or "-" or "*"
                => $"({BuildIntIndex(bin.Left)} {bin.OperatorToken.Text} {BuildIntIndex(bin.Right)})",
            _ => throw new UnsupportedConstructException(
                $"non-affine 2-D index '{Trunc(e)}' (indices must be affine in the loop variable and uniforms)", e.GetLocation()),
        };
    }

    private static string Trunc(SyntaxNode n)
    {
        string s = n.ToString();
        return s.Length > 60 ? s.Substring(0, 57) + "..." : s;
    }
}
