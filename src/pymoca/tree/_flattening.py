#!/usr/bin/env python
"""
Modelica flattening — MLS 5.6.2

Entry: flatten_class(root, class_name) → InstanceClass (new pipeline, steps 1+2)
       flatten_instance(instance) → _flatten_instance()
Adapter: flatten_to_tree(root, class_name) → ast.Tree (for backend compatibility)
"""

from __future__ import annotations

import copy
import math
import operator
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import TypeVar, cast, overload

import numpy as np

from . import (
    FlatteningError,
    InstantiationError,
    LookupOptions,
    ModelicaSemanticError,
    NameLookupError,
    RecursionGuard,
)
from ._instantiation import (
    _VARIABILITY_ORDER,
    _get_lexical_parent_instance,
    _instantiate_class,
    instantiate,
)
from ._listener import TreeListener, TreeWalker, logger
from ._name_lookup import _find_name
from .instance import (
    InstanceClass,
    InstanceElement,
    InstanceSymbol,
    InstanceTree,
    InstantiationState,
    element_instance_name_tuple,
)
from .. import ast

# An equation or statement operand, preserved across a flattening rewrite.
_OperandT = TypeVar("_OperandT")


@dataclass(frozen=True)
class FlatteningContext:
    """Per-flatten state threaded through reference resolution and rewriting."""

    flat_class: InstanceClass
    guard: RecursionGuard
    opts: LookupOptions
    name_flat_class: InstanceClass | None = None
    prefix: str | None = None
    iteration_variables: frozenset[str] = frozenset()


def flatten_instance(
    instance: InstanceClass,
    expand_connect: bool = True,
    evaluate_parameters: bool = False,
) -> InstanceClass:
    """Flatten an instance class

    :param instance: The instance class to flatten
    :param expand_connect: Whether to expand ``ConnectClause``s into equations. When
        False, they are left in ``flat.equations`` unexpanded. Connector member
        symbols are present in the flattened class either way.
    :param evaluate_parameters: When True, fold parameter and constant values to literals
    :return: The flattened class
    """
    if not isinstance(instance, InstanceClass):
        raise TypeError(f"Expected InstanceClass, got {type(instance)}")

    opts = LookupOptions(evaluate_parameters=evaluate_parameters)
    flat_class = _create_partial_flat_instance(instance)
    _flatten_instance(instance, flat_class, opts=opts)
    _register_external_objects(flat_class)
    _flatten_discovered_functions(flat_class)
    if evaluate_parameters:
        _evaluate_parameter_values(flat_class)
    _generate_value_equations(flat_class)
    _check_all_references_valid(flat_class)
    _process_transitions(flat_class)
    if expand_connect:
        _generate_connect_equations(flat_class)
    return flat_class


def _create_partial_flat_instance(instance: InstanceClass) -> InstanceClass:
    flat_class = InstanceClass(
        name=_flatten_name(instance),
        comment=instance.comment,
        type=instance.type,
        ast_ref=instance.ast_ref,
        parent=instance.parent,
        parent_instance=instance.parent_instance,
        instantiation_state=instance.instantiation_state,
    )

    # Populate classes and extends for name lookup
    for name, class_ in instance.classes.items():
        class_copy = copy.copy(class_)
        class_copy.parent_instance = flat_class  # type: ignore[attr-defined]
        flat_class.classes[name] = class_copy
    for extends in instance.extends:  # type: ignore[attr-defined]
        extends_copy = copy.copy(extends)
        extends_copy.parent_instance = flat_class  # type: ignore[attr-defined]
        flat_class.extends.append(extends_copy)

    return flat_class


def _flatten_instance(
    instance: InstanceClass,
    flat_class: InstanceClass,
    *,
    guard: RecursionGuard | None = None,
    opts: LookupOptions | None = None,
    prefix: str = "",
) -> None:
    """Flatten an instance class

    :param instance: The instance class to flatten
    :param flat_class: The flattened class; function calls discovered while flattening
        are accumulated directly into ``flat_class.functions``
    :param guard: Cycle detection state shared across a single operation
    :param opts: Name lookup options (instantiate_in_place, search flags, etc.)
    :param prefix: The prefix for the current instance
    :return: None

    The passed instance may be updated by fully instantiating elements as needed.
    We allow the top-level flattened instance to retain connectors so that we can
    flatten a set of components and connect them together later.
    """
    # Outline of spec 3.5 section 5.6.2 *Generation of the flat equation system*.
    # "Simple Type" below means Integer, Real, Boolean, String, enumeration, Clock,
    # or External Object.
    #
    # 1 Recursively walk the tree, beginning at the class to be flattened, and process
    # components with the following items used throughout:
    # * A. "all references by name in conditional declarations, modifications, dimension
    #   definitions, annotations, equations and algorithms are resolved to the real
    #   instance to which they are referring to ... [Either the referenced instance
    #   belongs to the model to be simulated the path starts at the model itself, or if
    #   not, it starts at the unnamed root of the instance tree, e.g. in case of a
    #   constant in a package.]"
    # * B. Names are replaced by the global unique identifier of the instance "[This
    #   identifier is normally constructed from the names of the instances along a path
    #   in the instance tree (and omitting the unnamed nodes of extends clauses),
    #   separated by dots. Either the referenced instance belongs to the model to be
    #   simulated the path starts at the model itself, or if not, it starts at the
    #   unnamed root of the instance tree, e.g. in case of a constant in a package.]"
    # * C. Classes and symbols are instantiated as needed (if not a fully instantiated instance)
    # * D. Classes are ignored unless needed by components
    # * E. Function calls encountered in the above are processed as needed:
    #   - Fill the call with default arguments (section 12.4.1) (TODO)
    #   - Look up the function in the instance tree
    #   - Recursively flatten the function call
    #   - Add to the list of functions
    #
    # 1.1 Insert components into the variables list
    # 1.2 Evaluate the conditional declaration expression and mark the declaration for
    #     deletion (TODO)
    # 1.3 Resolve dimensions, including enclosing instances
    # 1.4 Resolve modifications of value attributes of simple types and records (TODO: records)
    # 1.5 Resolve modifications of other attributes of simple types
    # 1.6 Recursively "handle" non-simple types
    # 1.7 Resolve references in equations and algorithms
    # 1.8 Recursively "handle" unnamed extends instances
    # 1.9 Check that all references now point to a valid instance (not conditionally false)
    #
    # 2 Generate connect equations for all connections in the flattened tree
    #
    # 3 Process transitions in the flattened tree (TODO)

    if guard is None:
        guard = RecursionGuard()
    if opts is None:
        opts = LookupOptions()
    ctx = FlatteningContext(flat_class=flat_class, guard=guard, opts=opts)

    # 1.1–1.6 Process local symbols per MLS 5.6.2
    for name, symbol in list(cast(dict[str, InstanceSymbol], instance.symbols).items()):

        assert isinstance(name, str)
        # Steps A-D
        if name in InstanceTree.BUILTIN_TYPES and prefix:
            flat_name = prefix
        elif prefix:
            flat_name = prefix + "." + name
        else:
            flat_name = name
        flat_symbol: InstanceSymbol = copy.copy(symbol)
        # dimensions inner lists are shared with the parsed AST via
        # _copy_symbol_contents; _resolve_dimensions mutates dim_list[i] in-place,
        # so make fresh inner lists to avoid corrupting the shared parsed AST.
        if flat_symbol.dimensions:
            flat_symbol.dimensions = [list(dl) for dl in flat_symbol.dimensions]
        # Strip input/output prefixes from nested symbols — these are
        # connector-local causality markers (MLS 9.1.1) and should not
        # propagate to the parent model's flattened namespace.
        if prefix:
            flat_symbol.prefixes = [p for p in flat_symbol.prefixes if p not in ("input", "output")]
        if symbol.type.name in InstanceTree.BUILTIN_TYPES:
            flat_symbol.name = flat_name
            flat_class.symbols[flat_name] = flat_symbol
        elif isinstance(flat_symbol.type, InstanceClass) and _is_simple_class(flat_symbol.type):
            # Enumeration and external object symbols are simple leaf types (MLS 5.6.2),
            # treated symmetrically with builtin types: place directly in the flat namespace.
            flat_symbol.name = flat_name
            flat_class.symbols[flat_name] = flat_symbol
        elif not isinstance(flat_symbol.type, InstanceClass):
            # scope==instance (declaring class) already differs from flat_class (root); no
            # derived-vs-base asymmetry here, so name_flat_class is not needed.
            resolved = _resolve_name(flat_symbol.type, instance, ctx)
            is_class = isinstance(resolved, InstanceClass)
            flat_symbol.type = resolved if is_class else resolved.parent  # type: ignore[assignment]
            # If the resolved type is a simple class, add the symbol here now that
            # the type is known (covers the ComponentRef → InstanceClass resolution path).
            if _is_simple_class(flat_symbol.type) and flat_name not in flat_class.symbols:
                flat_symbol.name = flat_name
                flat_class.symbols[flat_name] = flat_symbol

        # 1.2 Evaluate conditional declarations (TODO)
        _evaluate_conditional_declarations(flat_symbol, flat_class)

        # 1.3 Resolve dimensions, including enclosing instances
        _resolve_dimensions(flat_symbol, instance, ctx)

        # 1.4 Resolve modifications of value attributes of simple types and records
        # 1.5 Resolve modifications of other attributes of simple types
        if isinstance(flat_symbol.type, InstanceClass):
            _check_component_type(flat_symbol.type)
        if (
            flat_symbol.type.name in InstanceTree.BUILTIN_TYPES
            or _is_simple_class(flat_symbol.type)
            or "record" in flat_symbol.prefixes
        ):
            _resolve_modifications(flat_symbol, ctx)
        else:
            # 1.6 Recursively "handle" non-simple types
            symbols_before_recursive = set(flat_class.symbols.keys())
            assert isinstance(flat_symbol.type, InstanceClass)
            _flatten_instance(
                flat_symbol.type,
                flat_class,
                guard=guard,
                opts=opts,
                prefix=flat_name,
            )

            # Propagate outer symbol dimensions to inner symbols (MLS 5.6.2 step 1.3)
            # Always propagate (including scalar [[None]]) to preserve nesting depth
            # for backend indexing.  Only propagate to symbols added by this recursive
            # call to avoid double-prepending when extends chains share component names.
            outer_dims = flat_symbol.dimensions
            flat_name_prefix = flat_name + "."
            new_sym_names = set(flat_class.symbols.keys()) - symbols_before_recursive
            outer_variability = next(
                (p for p in _VARIABILITY_ORDER if p in flat_symbol.prefixes), None
            )
            for sym_name in new_sym_names:
                if sym_name == flat_name:
                    # A collapsed builtin leaf has no array-ness of its own
                    flat_class.symbols[sym_name].dimensions = outer_dims
                elif sym_name.startswith(flat_name_prefix):
                    sym = flat_class.symbols[sym_name]
                    sym.dimensions = outer_dims + sym.dimensions
                    # Propagate outer variability to structured-component elements;
                    # the most restrictive variability wins (MLS 4.4.4.1).
                    if outer_variability is not None:
                        _apply_outer_variability(sym, outer_variability)

            # Propagate outer symbol prefixes and replaceable to the leaf builtin symbol
            inner_sym = flat_class.symbols.get(flat_name)
            if inner_sym is not None and flat_name in new_sym_names:
                for pfx in flat_symbol.prefixes:
                    if pfx not in inner_sym.prefixes:
                        inner_sym.prefixes.insert(0, pfx)
                inner_sym.replaceable = flat_symbol.replaceable
                inner_sym.final = flat_symbol.final
                inner_sym.inner = flat_symbol.inner
                inner_sym.outer = flat_symbol.outer

    # 1.8 Recursively "handle" unnamed extends instances.
    # Extends must be processed before equations (step 1.7) so that inherited symbols
    # are present when equations of the current class are resolved.
    for extends in instance.extends:  # type: ignore[attr-defined]
        if not isinstance(extends, InstanceClass):
            continue
        _flatten_instance(
            extends,
            flat_class,
            guard=guard,
            opts=opts,
            prefix=prefix,
        )

    # 1.7 Resolve references in equations and algorithms
    _collect_and_resolve_equations(instance, prefix, ctx)

    # Steps 1.9, 2, and 3 are done outside the recursion in the caller


def _is_simple_class(cls) -> bool:
    """Return True for enumeration and external object classes (simple types, MLS 5.6.2)."""
    return ast.is_enumeration(cls) or ast.is_external_object(cls)


def _check_component_type(cls: InstanceClass) -> None:
    """Reject ExternalObject itself and misused external object classes as a type (MLS 12.9.7)."""
    ref = cls.ast_ref if isinstance(cls.ast_ref, ast.Class) else cls
    if isinstance(ref, ast.ExternalObjectClass):
        raise ModelicaSemanticError("Partial class ExternalObject cannot be a component type")
    for ext in cls.extends:
        if isinstance(ext, InstanceClass) and ast.is_external_object(ext):
            base = cast(ast.Class, ext.ast_ref).full_name
            raise ModelicaSemanticError(
                f"Class {cls.full_name} must not extend external object class {base}"
            )
    if ast.is_external_object(cls) and ref.type != "class":
        raise ModelicaSemanticError(
            f"External object class {cls.full_name} must be a class, not a {ref.type}"
        )


def _apply_outer_variability(sym: InstanceSymbol, outer: str) -> None:
    """Apply an enclosing component's variability prefix if more restrictive (MLS 4.4.4.1)."""
    inner = next((p for p in _VARIABILITY_ORDER if p in sym.prefixes), None)
    if inner is None:
        sym.prefixes.insert(0, outer)
    elif _VARIABILITY_ORDER.index(outer) < _VARIABILITY_ORDER.index(inner):
        sym.prefixes[sym.prefixes.index(inner)] = outer


def _evaluate_conditional_declarations(symbol: InstanceSymbol, parent: ast.Class):
    # TODO: 1.2 Evaluate the conditional declaration expression
    pass


def _resolve_dimensions(
    symbol: InstanceSymbol,
    instance: InstanceClass,
    ctx: FlatteningContext,
) -> None:
    """Resolve parametric array dimensions to concrete integers.

    Each element in symbol.dimensions is a list of dimension specifiers.
    ComponentRef and Expression elements are resolved to Primary(value=int(...)).
    """
    for dim_list in symbol.dimensions:
        for i, elem in enumerate(dim_list):
            if isinstance(elem, ast.Primary) or isinstance(elem, ast.Slice):
                continue
            elif isinstance(elem, ast.ComponentRef):
                # Dimension refs are always declared in the same class (instance);
                # no base-vs-derived asymmetry, so name_flat_class is not needed.
                resolved = _resolve_name(elem, instance, ctx)
                if isinstance(resolved, InstanceSymbol):
                    val = resolved.value
                    if isinstance(val, ast.Primary):
                        val = val.value
                    if not isinstance(val, (int, float)):
                        const_val = _get_constant_value(resolved)
                        if isinstance(const_val, ast.Primary):
                            val = const_val.value
                    if isinstance(val, (int, float)):
                        dim_list[i] = ast.Primary(value=int(val))
            elif isinstance(elem, ast.Expression):
                try:
                    result = _resolve_expression(elem, instance, ctx)
                except (
                    NotImplementedError,
                    ModelicaSemanticError,
                    NameLookupError,
                    InstantiationError,
                    FlatteningError,
                ):
                    result = None
                if isinstance(result, (int, float)):
                    dim_list[i] = ast.Primary(value=int(result))


def _resolve_modifications(
    symbol: InstanceSymbol,
    ctx: FlatteningContext,
) -> None:
    """Resolve modifications of a symbol"""
    # TODO: Resolve modifications of records
    if "record" in symbol.prefixes:
        raise NotImplementedError("Record modifications not implemented yet")

    # TODO: Instantiation should move type class modifications down to the builtin
    if isinstance(symbol.type, ast.ComponentRef):
        # type class, modifications at this level
        modification_environment = symbol.modification_environment  # type: ignore[union-attr]
    elif _is_simple_class(symbol.type):
        # No value-attribute modifications to inherit from the type class
        modification_environment = symbol.modification_environment  # type: ignore[union-attr]
    else:
        assert symbol.type.name is not None
        modification_environment = cast(
            InstanceSymbol, symbol.type.symbols[symbol.type.name]
        ).modification_environment

    for arg in modification_environment.arguments:
        assert isinstance(arg.value, ast.ElementModification)
        if arg.value.component == "value" and "record" in symbol.prefixes:
            # TODO: record value modification
            continue
        _resolve_modification_attribute(symbol, arg, ctx)


def _resolve_modification_attribute(
    symbol: InstanceSymbol,
    arg: ast.ClassModificationArgument,
    ctx: FlatteningContext,
):
    # MLS 5.6.2 step 1.4 turns value modifications on non-parameter/non-constant
    # simple-type variables into equations. Here we only set the resolved value on the
    # symbol (`setattr` below). `_generate_value_equations` emits equations in a second
    # pass after all recursion completes because a value expression may reference a
    # not-yet-processed symbol and each `_flatten_instance` recursion can mutate
    # `flat_class.symbols`.
    mod = cast(ast.ElementModification, arg.value)
    value = mod.modifications[0]
    assert not isinstance(value, ast.ClassModification)
    mod_scope = arg.scope if isinstance(arg.scope, InstanceClass) else symbol.parent_instance
    assert isinstance(mod_scope, InstanceClass)
    if isinstance(value, ast.Primary):
        value = value.value
    elif isinstance(value, ast.ComponentRef):
        assert isinstance(symbol.parent, InstanceClass)
        # 'time' is a Modelica built-in variable (MLS §2.7); leave it as-is.
        if value.name == "time" and not value.child:
            pass
        elif _has_subscript(value):
            # A subscripted reference denotes array elements, which have no
            # InstanceSymbol of their own, so rewrite a copy of the ref instead
            # of resolving it to the whole array's symbol.
            assert isinstance(symbol.parent_instance, InstanceClass)
            assert isinstance(arg.scope, InstanceClass)
            value = copy.deepcopy(value)
            TreeWalker().walk(_FunctionCallResolver(arg.scope, ctx.flat_class.functions), value)
            value = _rewrite_cref_in_place(
                value,
                arg.scope,
                replace(ctx, flat_class=symbol.parent_instance, name_flat_class=ctx.flat_class),
            )
        else:
            assert symbol.parent_instance is not None
            assert arg.scope is not None
            value = _resolve_name(
                value,
                arg.scope,
                replace(ctx, flat_class=symbol.parent_instance, name_flat_class=ctx.flat_class),
            )
            value = cast(InstanceSymbol, value)
            const_val = _get_constant_value(value)
            if const_val is not None and isinstance(const_val, ast.Primary):
                value = const_val.value
    elif isinstance(value, (ast.Array, ast.Expression, ast.ForArray, ast.IfExpression)):
        # Discover function calls so the function flattening pass emits them.
        value = copy.deepcopy(value)
        func_resolver = _FunctionCallResolver(mod_scope, ctx.flat_class.functions)
        walker = TreeWalker()
        walker.walk(func_resolver, value)
    expr_scope = arg.scope if isinstance(arg.scope, InstanceClass) else symbol.parent_instance
    expr_flat_class = symbol.parent_instance
    if (
        isinstance(value, ast.Array)
        and isinstance(expr_scope, InstanceClass)
        and isinstance(expr_flat_class, InstanceClass)
    ):
        # Elements resolve in the scope where the modification appears (MLS 7.2.4).
        expr_ctx = replace(ctx, flat_class=expr_flat_class, name_flat_class=ctx.flat_class)
        _rewrite_operand_list(value.values, expr_scope, expr_ctx)
    elif (
        isinstance(value, (ast.ForArray, ast.IfExpression))
        and isinstance(expr_scope, InstanceClass)
        and isinstance(expr_flat_class, InstanceClass)
    ):
        # Resolve names in the scope of the modification
        expr_ctx = replace(ctx, flat_class=expr_flat_class, name_flat_class=ctx.flat_class)
        value = _rewrite_operand(value, expr_scope, expr_ctx)
    if isinstance(value, ast.Expression):
        if isinstance(expr_scope, InstanceClass) and isinstance(expr_flat_class, InstanceClass):
            expr_ctx = replace(ctx, flat_class=expr_flat_class, name_flat_class=ctx.flat_class)
            # Try to evaluate constant expressions (e.g. +1 → 1, -1.0 → -1.0);
            # keep the original Expression if evaluation fails (e.g. references
            # to non-constant variables or unsupported operators).
            try:
                result = _resolve_expression(value, expr_scope, expr_ctx)
                if result is not None:
                    value = result
            except (
                NotImplementedError,
                ModelicaSemanticError,
                NameLookupError,
                InstantiationError,
                FlatteningError,
            ):
                pass  # keep original ast.Expression
            # When the expression cannot be folded to a scalar, rewrite any
            # ComponentRef operands to their flat names so that the stored
            # Expression is consistent with the rest of the flattened tree.
            # This mirrors the name_flat_class treatment in the ComponentRef branch
            # above (MLS §5.6.2 point B).
            if isinstance(value, ast.Expression):
                value = _flatten_expression_crefs(value, expr_scope, expr_ctx)

    setattr(symbol, mod.component.name, value)


class ExpressionEvaluator(TreeListener):
    """Calculate an ast.Expression tree containing only Primary and ComponentRef operands

    TODO: Ensure expression evaluation is according to Modelica spec"""

    # Unary and binary operator callables for Modelica → Python dispatch.
    # Includes built-in mathematical functions that can appear as Expression operators
    # in dimension expressions (e.g. n = div(shift, resolution)).
    unary_operator = {
        "+": operator.pos,
        "-": operator.neg,
        "not": operator.not_,
        # Modelica built-in scalar functions (MLS §3.7.1)
        "abs": abs,
        "integer": math.floor,  # integer(x) = floor(x) cast to Integer (MLS §3.7.1)
        "floor": math.floor,
        "ceil": math.ceil,
        "sqrt": math.sqrt,
    }
    binary_operator = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
        "^": operator.pow,
        "and": operator.and_,
        "or": operator.or_,
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "==": operator.eq,
        "<>": operator.ne,
        # Modelica built-in integer/real functions (MLS §3.7.1)
        "div": lambda x, y: int(math.trunc(x / y)),  # truncated integer division
        "mod": lambda x, y: x - math.floor(x / y) * y,  # MLS mod (floor-based)
        "rem": lambda x, y: x - int(math.trunc(x / y)) * y,  # MLS rem (truncation-based)
        "max": max,
        "min": min,
    }

    def __init__(self, scope: InstanceClass, ctx: FlatteningContext):
        self.scope = scope
        self.ctx = ctx
        self.result = None
        super().__init__()

    def enterExpression(self, tree: ast.Expression):
        op_str = str(tree.operator)
        operands = []
        for operand in tree.operands:
            if isinstance(operand, ast.ComponentRef):
                operand = _resolve_name(operand, self.scope, self.ctx)
            if isinstance(operand, InstanceSymbol):
                const_val = _get_constant_value(operand)
                if const_val is not None and isinstance(const_val, ast.Primary):
                    operand = const_val
                elif self.ctx.opts.evaluate_parameters and "parameter" in operand.prefixes:
                    param_val = _get_parameter_value_from_chain(operand)
                    if param_val is not None:
                        operand = param_val
                # else: fall through with InstanceSymbol; arithmetic TypeError becomes
                # ModelicaSemanticError in the try/except below, keeping the expression
            elif not isinstance(operand, ast.Primary):
                raise NotImplementedError(f"Expression operand type not implemented: {operand!r}")
            operands.append(operand)

        try:
            if len(operands) == 1:
                op_func = self.unary_operator.get(op_str)
                if op_func is None:
                    raise NotImplementedError(f"Unsupported unary operator {op_str!r} in {tree!r}")
                self.result = op_func(operands[0].value)
            else:
                op_func = self.binary_operator.get(op_str)
                if op_func is None:
                    raise NotImplementedError(f"Unsupported binary operator {op_str!r} in {tree!r}")
                self.result = op_func(operands[0].value, operands[1].value)
        except (NotImplementedError, ModelicaSemanticError):
            raise
        except Exception as exc:
            raise ModelicaSemanticError(
                f"Unable to evaluate expression: {op_str!r} on {[o.value for o in operands]}"
            ) from exc


def _flatten_expression_crefs(
    expr: ast.Expression,
    scope: InstanceClass,
    ctx: FlatteningContext,
) -> ast.Expression:
    """Return a deep copy of expr with ComponentRef operands rewritten to flat names.

    Mirrors the name_flat_class treatment in _resolve_name: each ComponentRef is
    resolved in scope and renamed relative to name_flat_class (MLS §5.6.2 point B).
    Operands that cannot be resolved are left unchanged.
    """
    result = copy.deepcopy(expr)
    _rewrite_operand_list(result.operands, scope, ctx)
    return result


def _composite_flat_name(prefix: str, cref: ast.ComponentRef) -> str:
    """Compose the flat name `prefix.name.child1.child2...` for a ComponentRef."""
    return f"{prefix}.{cref}" if prefix else str(cref)


def _absorb_child_indices(ref: ast.ComponentRef) -> None:
    """Move the indices of a ComponentRef's children onto the ref itself.

    Leaves `ref.child` in place; callers clear it once they have set the flat name.
    """
    c = ref
    while c.child:
        assert len(c.child) <= 1
        c = c.child[0]
        ref.indices = ref.indices + c.indices


def _has_subscript(ref: ast.ComponentRef) -> bool:
    """Whether a ComponentRef or any of its children carries an array subscript."""
    c: ast.ComponentRef | None = ref
    while c is not None:
        if any(index is not None for dims in c.indices for index in dims):
            return True
        c = c.child[0] if c.child else None
    return False


def _collapse_to_flat_name(ref: ast.ComponentRef, prefix: str) -> None:
    """Rename a ComponentRef to its composite flat name, collapsing its children.

    Indices of the collapsed children move onto the ref itself, so `a.b[i]`
    becomes a single ref named `prefix.a.b` indexed by `i`.
    """
    name = _composite_flat_name(prefix, ref)
    _absorb_child_indices(ref)
    ref.name = name
    ref.child = []


def _rewrite_cref_in_place(
    cref: ast.ComponentRef,
    scope: InstanceClass,
    ctx: FlatteningContext,
) -> ast.Primary | ast.ComponentRef:
    """Resolve a ComponentRef to its flat name in place, including its index expressions.

    Returns `cref` itself, whether rewritten in place or left unchanged, or a Primary to
    substitute for it when it resolves to an (unindexed) constant. Constant values are
    inlined during flattening (MLS 5.6.2), so such a reference does not get a flat name of
    its own -- it may not even end up anywhere in the flattened tree (e.g. a global library
    constant that is never instantiated as a component).
    """
    resolved: InstanceClass | InstanceSymbol | None = None
    fast_name = _composite_flat_name(ctx.prefix, cref) if ctx.prefix is not None else None
    if cref.resolved:
        pass
    elif cref.name in ctx.iteration_variables:
        # A for-loop index is local to the loop body (MLS 11.2.2): never a flat
        # symbol or a constant, and unknown to name lookup, so leave it as-is.
        pass
    elif ctx.prefix is not None and fast_name in ctx.flat_class.symbols:
        # Innermost binding wins (MLS 5.3.1): the flattened instance's own member
        # beats a same-named symbol of an enclosing instance.
        _collapse_to_flat_name(cref, ctx.prefix)
        cref.resolved = True
    else:
        try:
            resolved = _resolve_name(cref, scope, ctx)
            assert resolved.name is not None
            _absorb_child_indices(cref)
            cref.name = resolved.name
            cref.child = []
            cref.resolved = True
        except Exception:
            pass  # leave un-resolvable refs (builtins, functions) unchanged

    # A constant with its own flat symbol keeps its name: backend alias
    # detection matches a simple `x = c` equation.
    if (
        not _has_subscript(cref)
        and isinstance(resolved, InstanceSymbol)
        and "constant" in resolved.prefixes
        and cref.name not in ctx.flat_class.symbols
    ):
        const_val = _get_constant_value(resolved)
        if isinstance(const_val, ast.Primary) and const_val.value is not None:
            return const_val

    for dim_list in cref.indices:
        _rewrite_operand_list(dim_list, scope, ctx)
    return cref


def _rewrite_operand_list(
    operands: list,
    scope: InstanceClass,
    ctx: FlatteningContext,
) -> None:
    """Rewrite in place every ComponentRef found in a list of expression operands."""
    for i, operand in enumerate(operands):
        operands[i] = _rewrite_operand(operand, scope, ctx)


@overload
def _rewrite_operand(
    operand: ast.ComponentRef, scope: InstanceClass, ctx: FlatteningContext
) -> ast.ComponentRef | ast.Primary: ...


@overload
def _rewrite_operand(
    operand: _OperandT, scope: InstanceClass, ctx: FlatteningContext
) -> _OperandT: ...


def _rewrite_operand(operand, scope: InstanceClass, ctx: FlatteningContext):
    """Rewrite in place the ComponentRefs of one expression operand.

    Returns the operand, or the Primary replacing it when it names an inlined
    constant.
    """
    if isinstance(operand, ast.ComponentRef):
        return _rewrite_cref_in_place(operand, scope, ctx)
    if isinstance(operand, list):
        # Multi-output function call target, or an assignment statement's targets.
        _rewrite_operand_list(operand, scope, ctx)
    elif isinstance(operand, ast.Expression):
        _rewrite_operand_list(operand.operands, scope, ctx)
    elif isinstance(operand, ast.Array):
        _rewrite_operand_list(operand.values, scope, ctx)
    elif isinstance(operand, ast.IfExpression):
        _rewrite_operand_list(operand.conditions, scope, ctx)
        _rewrite_operand_list(operand.expressions, scope, ctx)
    elif isinstance(operand, ast.IndexedExpression):
        operand.expression = _rewrite_operand(operand.expression, scope, ctx)
        _rewrite_operand_list(operand.indices, scope, ctx)
    elif isinstance(operand, ast.Slice):
        for attr in ("start", "stop", "step"):
            setattr(operand, attr, _rewrite_operand(getattr(operand, attr), scope, ctx))
    elif isinstance(operand, ast.ForArray):
        body_ctx = _enter_for_indices(operand.indices, scope, ctx)
        operand.expression = _rewrite_operand(operand.expression, scope, body_ctx)
    return operand


def _resolve_expression(
    expr: ast.Expression,
    scope: InstanceClass,
    ctx: FlatteningContext,
) -> int | float | bool | str | None:
    """Calculate the given expression or return None if not possible"""
    assert isinstance(expr, ast.Expression)
    listener = ExpressionEvaluator(scope, ctx)
    walker = TreeWalker()
    walker.walk(listener, expr)
    return listener.result


def range_values(start: int | float, step: int | float, stop: int | float) -> list[int | float]:
    """Return the elements of the range start:step:stop (MLS 10.4.3)."""
    if step == 0:
        raise ModelicaSemanticError("Range step must not be zero")
    if (step > 0 and start > stop) or (step < 0 and start < stop):
        return []
    if isinstance(start, int) and isinstance(step, int) and isinstance(stop, int):
        n = (stop - start) // step
    else:
        n = math.floor((stop - start) / step)
    return [start + m * step for m in range(n + 1)]


class _EquationRefResolver(TreeListener):
    """Resolve ComponentRef names in equations to flattened dot-separated names.

    Follows the same depth/cutoff pattern as legacy ComponentRefFlattener:
    when a ComponentRef resolves to a known flat symbol, rewrite it in place;
    when it doesn't (builtins like ``time``, function names, for-loop indices),
    skip it and all its children.
    """

    def __init__(self, flat_class: InstanceClass, prefix: str):
        self.flat_class = flat_class
        self.prefix = prefix
        self.depth = 0
        self.cutoff_depth = sys.maxsize
        self.iterators: list[str] = []
        super().__init__()

    def exitForIndex(self, tree: ast.ForIndex):
        # Only after the range, which is not in scope of its own iterator (MLS 11.2.2).
        self.iterators.append(tree.name)

    def exitForArray(self, tree: ast.ForArray):
        del self.iterators[-len(tree.indices) :]

    def enterComponentRef(self, tree: ast.ComponentRef):
        self.depth += 1
        if self.depth > self.cutoff_depth:
            return

        if tree.resolved:
            return

        if tree.name in self.iterators and not tree.child:
            self.cutoff_depth = self.depth
            return

        if _composite_flat_name(self.prefix, tree) in self.flat_class.symbols:
            _collapse_to_flat_name(tree, self.prefix)
            tree.resolved = True
        else:
            # Not a known symbol — leave alone (builtin, function, for-index, etc.)
            self.cutoff_depth = self.depth

    def exitComponentRef(self, tree: ast.ComponentRef):
        self.depth -= 1
        if self.depth < self.cutoff_depth:
            self.cutoff_depth = sys.maxsize


def _partial_instance(cls: ast.Class, scope: InstanceClass) -> InstanceClass:
    """Return *cls*, instantiated in *scope* unless it is at least partially instantiated."""
    if isinstance(cls, InstanceClass) and cls.instantiation_state >= InstantiationState.PARTIAL:
        return cls
    return cast(InstanceClass, _instantiate_element(cls, scope, ast.ClassModification()))


def _external_object_constructor(cls: ast.Class) -> ast.Class | None:
    """Return the constructor function if *cls* is an external object class (MLS 12.9.7)."""
    cls = _partial_instance(cls, cls.parent)  # type: ignore[arg-type]
    if not ast.is_external_object(cls):
        return None
    return _external_object_function(cls, "constructor")


def _external_object_function(cls: InstanceClass, name: str) -> ast.Class:
    """Return the constructor or destructor of external object class *cls* (MLS 12.9.7)."""
    func = cls.classes.get(name)
    if func is None:
        raise ModelicaSemanticError(f"External object class {cls.full_name} has no {name}")
    return func


class _FunctionCallResolver(TreeListener):
    """Discover function calls in equations/statements, resolve to fully-scoped names."""

    def __init__(self, instance: InstanceClass, functions: OrderedDict):
        self.instance = instance
        self.functions = functions
        super().__init__()

    def exitExpression(self, tree: ast.Expression):
        if not isinstance(tree.operator, ast.ComponentRef):
            return
        try:
            found = _find_name(self.instance, tree.operator, RecursionGuard(), LookupOptions())
        except Exception:
            return
        if found is None or not isinstance(found, ast.Class):
            return  # built-in function (sin, cos, etc.) or symbol
        if found.type == "class":
            found = _external_object_constructor(found) or found
        elif found.name in ("constructor", "destructor") and ast.is_external_object(found.parent):
            raise ModelicaSemanticError(
                f"External object function {found.full_name} must not be called explicitly"
            )
        full_name = found.full_name
        tree.operator = full_name
        self.functions[full_name] = found


def _find_local_or_inherited_symbol(instance: InstanceClass, name: str) -> InstanceSymbol | None:
    """Look up *name* in instance.symbols, recursing into extends instances."""
    sym = instance.symbols.get(name)
    if sym is not None:
        return sym
    for extends in instance.extends:
        if isinstance(extends, InstanceClass):
            sym = _find_local_or_inherited_symbol(extends, name)
            if sym is not None:
                return sym
    return None


def _is_inner_connector(ref: ast.ComponentRef, instance: InstanceClass) -> bool:
    """Determine if a connect ref is an inside connector per MLS 9.1.2.

    A connector is inside if the first name in the ref resolves to a non-connector
    component (i.e., the connector is a port of that component). If the first name
    resolves to a connector of the current class, the ref is outside - including any
    connector element of it reached by a deeper path.
    """
    first_name = ref.name
    sym = _find_local_or_inherited_symbol(instance, first_name)
    if sym is None:
        return False
    if isinstance(sym.type, InstanceClass) and sym.type.type in (
        "connector",
        "expandableconnector",
    ):
        return False
    return True


def _enter_for_indices(
    indices,
    scope: InstanceClass,
    ctx: FlatteningContext,
) -> FlatteningContext:
    """Resolve a for-loop's own range expressions and return the context for its body.

    A range (`1:n` in `for i in 1:n loop`) is never in scope of its own index, but
    a later for-index is shorthand for a nested loop, so its range sees the
    indices before it (MLS 11.2.2).
    """
    for idx in indices:
        idx.expression = _rewrite_operand(idx.expression, scope, ctx)
        ctx = replace(ctx, iteration_variables=ctx.iteration_variables | {idx.name})
    return ctx


def _resolve_equation_refs(
    node,
    scope: InstanceClass,
    ctx: FlatteningContext,
) -> None:
    """Recursively resolve ComponentRefs throughout an equation to their flat
    names, inlining constants along the way, including inside for/if/when bodies."""
    if isinstance(node, ast.Equation):
        node.left = _rewrite_operand(node.left, scope, ctx)
        node.right = _rewrite_operand(node.right, scope, ctx)
    elif isinstance(node, ast.Function):
        _rewrite_operand_list(node.arguments, scope, ctx)
    elif isinstance(node, ast.ConnectClause):
        assert ctx.prefix is not None
        _collapse_to_flat_name(node.left, ctx.prefix)
        _collapse_to_flat_name(node.right, ctx.prefix)
    elif isinstance(node, ast.ForEquation):
        ctx = _enter_for_indices(node.indices, scope, ctx)
        for sub in node.equations:
            _resolve_equation_refs(sub, scope, ctx)
    elif isinstance(node, (ast.IfEquation, ast.WhenEquation)):
        node.conditions = [_rewrite_operand(cond, scope, ctx) for cond in node.conditions]
        for block in node.blocks:
            for i, item in enumerate(block):
                if isinstance(item, ast.Expression):
                    block[i] = _rewrite_operand(item, scope, ctx)
                else:
                    _resolve_equation_refs(item, scope, ctx)


def _resolve_statement_refs(
    node,
    scope: InstanceClass,
    ctx: FlatteningContext,
) -> None:
    """Recursively resolve ComponentRefs throughout an algorithm statement to
    their flat names, mirroring _resolve_equation_refs for equations."""
    if isinstance(node, ast.AssignmentStatement):
        # An assignment target names a variable, never a constant, so it is only
        # ever rewritten in place, never replaced by a literal.
        node.left = _rewrite_operand(node.left, scope, ctx)
        node.right = _rewrite_operand(node.right, scope, ctx)
    elif isinstance(node, ast.ForStatement):
        ctx = _enter_for_indices(node.indices, scope, ctx)
        for sub in node.statements:
            _resolve_statement_refs(sub, scope, ctx)
    elif isinstance(node, (ast.IfStatement, ast.WhenStatement)):
        node.conditions = [_rewrite_operand(cond, scope, ctx) for cond in node.conditions]
        for block in node.blocks:
            for item in block:
                _resolve_statement_refs(item, scope, ctx)
    elif isinstance(node, ast.WhileStatement):
        node.condition = _rewrite_operand(node.condition, scope, ctx)
        for item in node.statements:
            _resolve_statement_refs(item, scope, ctx)


def _collect_and_resolve_equations(
    instance: InstanceClass,
    prefix: str,
    ctx: FlatteningContext,
) -> None:
    """Deep-copy equations from *instance*, resolve refs, append to ``ctx.flat_class``."""
    # Equation/statement context: enable the composite-flat-name fast path and
    # name renaming relative to the flat root (see _rewrite_cref_in_place).
    ctx = replace(ctx, name_flat_class=ctx.flat_class, prefix=prefix)
    flat_class = ctx.flat_class
    walker = TreeWalker()
    func_resolver = _FunctionCallResolver(instance, flat_class.functions)

    # Snapshot lists before iteration to avoid mutation issues if the
    # instance's lists are modified during extends processing.
    equations = instance.equations
    initial_equations = instance.initial_equations
    statements = instance.statements
    initial_statements = instance.initial_statements

    for eq in equations:
        eq_copy = copy.deepcopy(eq)
        if isinstance(eq_copy, ast.ConnectClause):
            # Annotate inner/outer per MLS 9.2 (before flattening collapses children)
            assert isinstance(eq, ast.ConnectClause)
            eq_copy._left_inner = _is_inner_connector(cast(ast.ComponentRef, eq.left), instance)
            eq_copy._right_inner = _is_inner_connector(cast(ast.ComponentRef, eq.right), instance)
            # Manually flatten connect refs (connector names aren't in flat_class.symbols)
            _collapse_to_flat_name(eq_copy.left, prefix)
            _collapse_to_flat_name(eq_copy.right, prefix)
        else:
            walker.walk(func_resolver, eq_copy)
            _resolve_equation_refs(eq_copy, instance, ctx)
        flat_class.equations.append(eq_copy)

    for eq in initial_equations:
        eq_copy = copy.deepcopy(eq)
        walker.walk(func_resolver, eq_copy)
        _resolve_equation_refs(eq_copy, instance, ctx)
        flat_class.initial_equations.append(eq_copy)

    for stmt in statements:
        stmt_copy = copy.deepcopy(stmt)
        walker.walk(func_resolver, stmt_copy)
        _resolve_statement_refs(stmt_copy, instance, ctx)
        flat_class.statements.append(stmt_copy)

    for stmt in initial_statements:
        stmt_copy = copy.deepcopy(stmt)
        walker.walk(func_resolver, stmt_copy)
        _resolve_statement_refs(stmt_copy, instance, ctx)
        flat_class.initial_statements.append(stmt_copy)


def _flatten_discovered_functions(flat_class: InstanceClass) -> None:
    """Flatten discovered function classes and add to flat_class.functions."""
    functions = flat_class.functions
    processed = set()
    while set(functions.keys()) - processed:
        for full_name in list(functions.keys()):
            if full_name in processed:
                continue
            func_class = functions[full_name]

            # Instantiate if needed
            if (
                not isinstance(func_class, InstanceClass)
                or func_class.instantiation_state < InstantiationState.FULL
            ):
                func_instance_raw = _instantiate_element(
                    func_class,
                    func_class.parent,  # type: ignore[arg-type]
                    ast.ClassModification(),
                )
                func_instance = cast(InstanceClass, func_instance_raw)
            else:
                func_instance = func_class

            # Flatten using new pipeline — discovers nested function calls
            flat_func = _create_partial_flat_instance(func_instance)
            # Same instance path as func_instance while names are resolved relative to it
            flat_func.name = func_instance.name
            _flatten_instance(func_instance, flat_func)
            _flatten_external_clause(func_instance, flat_func)
            _register_external_objects(flat_func)
            _flatten_derivative_annotations(func_instance, flat_func)
            # Name the flat function by its dict key, which its call sites reference
            flat_func.name = full_name

            # Merge nested discoveries back
            for nested_name, nested_class in flat_func.functions.items():
                if nested_name not in functions:
                    functions[nested_name] = nested_class

            flat_class.functions[full_name] = flat_func
            processed.add(full_name)


def _register_external_objects(flat: InstanceClass) -> None:
    """Record the external object classes of *flat* and queue their lifecycle functions."""
    for sym in flat.symbols.values():
        cls = sym.type
        if not isinstance(cls, InstanceClass) or not ast.is_external_object(cls):
            continue
        lifecycle = tuple(_external_object_function(cls, f) for f in ("constructor", "destructor"))
        constructor, destructor = (_formal_counts(func, cls) for func in lifecycle)
        if constructor[1] != 1:
            raise ModelicaSemanticError(
                f"External object constructor {lifecycle[0].full_name} must have one output"
            )
        if destructor != (1, 0):
            raise ModelicaSemanticError(
                f"External object destructor {lifecycle[1].full_name} must have one input"
                " and no outputs"
            )
        value = sym.value
        unbound = value is None or isinstance(value, ast.Primary) and value.value is None
        if unbound and not ({"input", "output"} & set(sym.prefixes) or sym.outer):
            raise ModelicaSemanticError(f"External object {sym.name} has no binding")
        # The destructor is never called explicitly, so queue it for flattening here
        for func in lifecycle:
            flat.functions.setdefault(func.full_name, func)
        flat.external_objects[cls.full_name] = (lifecycle[0].full_name, lifecycle[1].full_name)


def _formal_counts(func: ast.Class, scope: InstanceClass) -> tuple[int, int]:
    """Return the numbers of inputs and outputs of a function, including inherited ones."""
    symbols = _declared_symbols(_partial_instance(func, scope))
    return sum("input" in s.prefixes for s in symbols), sum("output" in s.prefixes for s in symbols)


def _flatten_derivative_annotations(instance: InstanceClass, flat_func: InstanceClass) -> None:
    """Record the derivative annotations of a function and queue their functions (MLS 12.7.1)."""
    scope = _find_derivative_scope(instance)
    if scope is None:
        return
    derivatives: list[tuple[ast.DerivativeAnnotation, ast.Class]] = []
    for mod in _derivative_modifications(scope):
        name = next((m for m in mod.modifications if isinstance(m, ast.ComponentRef)), None)
        if name is None:
            continue
        try:
            found = _find_name(scope, name, RecursionGuard(), LookupOptions())
        except (NameLookupError, ModelicaSemanticError):
            found = None
        if not isinstance(found, ast.Class) or not found.type.endswith("function"):
            logger.warning(
                "Ignoring derivative annotations of %s: %s is not a function",
                flat_func.full_instance_name,
                name,
            )
            return
        derivative = ast.DerivativeAnnotation(function=found.full_name)
        for attrs in (m for m in mod.modifications if isinstance(m, ast.ClassModification)):
            for attr in (a.value for a in attrs.arguments):
                if not isinstance(attr, ast.ElementModification) or not attr.modifications:
                    continue
                key, value = str(attr.component), attr.modifications[0]
                if key == "order":
                    order = value.value if isinstance(value, ast.Primary) else None
                    if type(order) is not int or order < 1:
                        logger.warning(
                            "Ignoring derivative annotations of %s: order of %s must be a"
                            " positive integer literal",
                            flat_func.full_instance_name,
                            name,
                        )
                        return
                    derivative.order = order
                elif key == "noDerivative":
                    derivative.no_derivative.append(str(value))
                elif key == "zeroDerivative":
                    derivative.zero_derivative.append(str(value))
        derivatives.append((derivative, found))
    for derivative, found in derivatives:
        flat_func.functions.setdefault(found.full_name, found)
        flat_func.derivatives.append(derivative)


def _derivative_modifications(cls: InstanceClass) -> list[ast.ElementModification]:
    """Return the derivative annotations declared on *cls* itself."""
    # Extends instances carry an empty annotation, the declared one is on the AST class
    ref = cls.ast_ref if isinstance(cls.ast_ref, ast.Class) else cls
    annotation = ref.annotation or cls.annotation
    return [
        arg.value
        for arg in (annotation.arguments if annotation is not None else [])
        if isinstance(arg.value, ast.ElementModification)
        and str(arg.value.component) == "derivative"
    ]


def _find_derivative_scope(instance: InstanceClass) -> InstanceClass | None:
    """Return the class declaring the derivative annotations of a function, if any."""
    if _derivative_modifications(instance):
        return instance
    # A derivative is only valid for the same formals, so new formals stop the inheritance
    if any({"input", "output"} & set(s.prefixes) for s in instance.symbols.values()):
        return None
    for extends in instance.extends:
        if isinstance(extends, InstanceClass):
            found = _find_derivative_scope(extends)
            if found is not None:
                return found
    return None


def _find_external_clause(
    instance: InstanceClass,
) -> tuple[ast.ExternalClause, InstanceClass] | None:
    """Return the external clause of a function and the class declaring it, if any."""
    ast_ref = instance.ast_ref
    if isinstance(ast_ref, ast.Class) and ast_ref.external is not None:
        return ast_ref.external, instance
    for extends in instance.extends:
        if isinstance(extends, InstanceClass):
            found = _find_external_clause(extends)
            if found is not None:
                return found
    return None


def _flatten_external_clause(instance: InstanceClass, flat_func: InstanceClass) -> None:
    """Resolve the external clause into *flat_func*, making a default call explicit (MLS 12.9)."""
    found = _find_external_clause(instance)
    if found is None:
        return
    clause, declaring = found
    language = clause.language
    if language not in ("builtin", "FORTRAN 77") and not language.startswith("C"):
        raise ModelicaSemanticError(
            f'External language "{language}" of {flat_func.full_instance_name} must be'
            ' "builtin", "C", "C..." or "FORTRAN 77"'
        )
    if flat_func.statements or flat_func.initial_statements:
        raise ModelicaSemanticError(
            f"Function {flat_func.full_instance_name} has both an algorithm section and an"
            " external clause"
        )
    external = copy.deepcopy(clause)
    ctx = FlatteningContext(
        flat_class=flat_func,
        guard=RecursionGuard(),
        opts=LookupOptions(),
        name_flat_class=flat_func,
        prefix="",
    )
    if external.external_name is None:
        external.external_name = cast(ast.Class, declaring.ast_ref).name
        _set_default_external_call(external, declaring)
    else:
        _check_external_call(external, declaring, flat_func.full_instance_name)
        if external.output is not None:
            external.output = cast(
                ast.ComponentRef, _rewrite_operand(external.output, declaring, ctx)
            )
        _rewrite_operand_list(external.arguments, declaring, ctx)
    external.resources = _external_resources(
        external.annotation, cast(ast.Class, declaring.ast_ref)
    )
    external.array_layout = _array_layout(
        external, cast(ast.Class, declaring.ast_ref), flat_func.full_instance_name
    )
    flat_func.external = external


def _check_external_call(
    external: ast.ExternalClause, scope: InstanceClass, name: str | None
) -> None:
    """Raise if an explicit external call has an invalid output or argument (MLS 12.9)."""

    def lookup(ref: ast.ComponentRef) -> ast.Class | ast.Symbol | None:
        try:
            return _find_name(scope, ref, RecursionGuard(), LookupOptions())
        except (NameLookupError, ModelicaSemanticError):
            return None

    output = external.output
    returned = lookup(output) if output is not None else None
    if output is not None and "output" not in getattr(returned, "prefixes", ()):
        raise ModelicaSemanticError(
            f"External call of {name} must return to an output, not {output}"
        )
    if isinstance(returned, ast.Symbol) and _declared_ndims(returned):
        raise ModelicaSemanticError(
            f"External call of {name} must not return array {output}, pass it as an argument"
        )

    def is_integer_constant(arg) -> bool:
        if isinstance(arg, ast.ComponentRef):
            sym = lookup(arg)
            return isinstance(sym, ast.Symbol) and (
                "constant" in sym.prefixes and str(sym.type) == "Integer"
            )
        return isinstance(arg, ast.Primary) and type(arg.value) is int

    def is_valid(arg) -> bool:
        if isinstance(arg, ast.ComponentRef):
            return isinstance(lookup(arg), ast.Symbol)
        if isinstance(arg, ast.Primary):
            return True
        if isinstance(arg, ast.Expression) and str(arg.operator) == "size":
            return (
                len(arg.operands) == 2
                and isinstance(arg.operands[0], ast.ComponentRef)
                and is_valid(arg.operands[0])
                and is_integer_constant(arg.operands[1])
            )
        # A negative scalar constant
        return (
            isinstance(arg, ast.Expression)
            and str(arg.operator) == "-"
            and len(arg.operands) == 1
            and isinstance(arg.operands[0], ast.Primary)
        )

    for i, arg in enumerate(external.arguments, 1):
        if not is_valid(arg):
            raise ModelicaSemanticError(
                f"External call of {name} has invalid argument {i}: arguments must be declared"
                " component references, scalar constants or size of a constant dimension"
            )


_RESOURCE_ANNOTATIONS = {
    "Include": "includes",
    "IncludeDirectory": "include_dirs",
    "Library": "libraries",
    "LibraryDirectory": "library_dirs",
}


def _external_resources(
    annotation: ast.ClassModification | None, declaring: ast.Class
) -> ast.ExternalResources:
    """Normalize the resource annotations of an external clause (MLS 12.9.4)."""
    resources = ast.ExternalResources()
    for arg in annotation.arguments if annotation is not None else []:
        mod = arg.value
        if not isinstance(mod, ast.ElementModification) or not mod.modifications:
            continue
        field = _RESOURCE_ANNOTATIONS.get(str(mod.component))
        if field is None:
            continue
        value = mod.modifications[0]
        items = value.values if isinstance(value, ast.Array) else [value]
        strings = [
            i.value for i in items if isinstance(i, ast.Primary) and isinstance(i.value, str)
        ]
        setattr(resources, field, strings)

    ancestors = declaring.ancestors()
    top = ancestors[1] if len(ancestors) > 1 else declaring
    root = ancestors[0] if ancestors else declaring
    resources.include_dirs = resources.include_dirs or [f"modelica://{top.name}/Resources/Include"]
    resources.library_dirs = resources.library_dirs or [f"modelica://{top.name}/Resources/Library"]
    resources.include_dirs = [_resolve_modelica_uri(uri, root) for uri in resources.include_dirs]
    resources.library_dirs = [_resolve_modelica_uri(uri, root) for uri in resources.library_dirs]
    return resources


def _array_layout(external: ast.ExternalClause, declaring: ast.Class, name: str) -> str:
    """Return the arrayLayout of an external function or its language default (MLS 12.9.1.2)."""
    for annotation in (declaring.annotation, external.annotation):
        for arg in annotation.arguments if annotation is not None else []:
            mod = arg.value
            if not isinstance(mod, ast.ElementModification) or str(mod.component) != "arrayLayout":
                continue
            value = mod.modifications[0] if mod.modifications else None
            if isinstance(value, ast.Primary) and value.value in ("rowMajor", "columnMajor"):
                return value.value
            raise ModelicaSemanticError(
                f'arrayLayout of {name} must be "rowMajor" or "columnMajor"'
            )
    return "columnMajor" if external.language == "FORTRAN 77" else "rowMajor"


def _resolve_modelica_uri(uri: str, root: ast.Class) -> str:
    """Return the file path of a modelica: URI, or *uri* if it cannot be resolved (MLS 13.5)."""
    match = re.fullmatch(r"modelica:/{1,2}([^/]+)(/.*)?", uri, re.IGNORECASE)
    if match is None:
        return uri
    class_name, resource = match.groups()
    top_name, *packages = class_name.split(".")
    top = root.classes.get(top_name)
    if top is None or top.resource_dir is None:
        return uri
    resource = resource or ""
    path = str(top.resource_dir.joinpath(*packages, *filter(None, resource.split("/"))))
    return path + os.sep if resource.endswith("/") else path


def _set_default_external_call(external: ast.ExternalClause, instance: InstanceClass) -> None:
    """Fill in the arguments and returned output of an omitted external call (MLS 12.9.1-2)."""
    formals = [s for s in _declared_symbols(instance) if {"input", "output"} & set(s.prefixes)]
    outputs = [s for s in formals if "output" in s.prefixes]
    # An array cannot be a return value, so it is passed like other outputs (MLS 12.9.2)
    returned = outputs[0] if len(outputs) == 1 and not _declared_ndims(outputs[0]) else None
    arguments = external.arguments
    for sym in formals:
        if sym is returned:
            continue
        arguments.append(ast.ComponentRef(name=sym.name))
        for dim in range(1, _declared_ndims(sym) + 1):
            arguments.append(
                ast.Expression(
                    operator="size",
                    operands=[ast.ComponentRef(name=sym.name), ast.Primary(value=dim)],
                )
            )
    if returned is not None:
        external.output = ast.ComponentRef(name=returned.name)


def _declared_ndims(sym: ast.Symbol) -> int:
    """Return the number of array dimensions of *sym*, including those of short class types."""
    ndims = ast.count_dimensions(sym.dimensions)
    cls = sym.type
    while isinstance(cls, InstanceClass) and cast(ast.Class, cls.ast_ref).is_short_class_definition:
        component = cast(ast.Class, cls.ast_ref).extends[0].component
        ndims += ast.count_dimensions(component.indices if component is not None else [])
        cls = cls.extends[0] if cls.extends else None
    return ndims


def _check_all_references_valid(flat_class: InstanceClass):
    # TODO: 1.9 Check that all references now point to a valid instance (not conditionally false)
    pass


def _generate_connect_equations(flat_class: InstanceClass):
    """Generate equations from connect clauses (MLS 9.2).

    For each ConnectClause, expand into variable-level equations:
    - Non-flow variables (no prefix, input, output): equality equations
    - Flow variables: Kirchhoff sum-to-zero equations
    - Constant/parameter: skipped
    Disconnected flow variables default to 0.
    """
    # Track disconnected flow variables
    disconnected_flow_variables = OrderedDict()
    for name, sym in flat_class.symbols.items():
        if "flow" in sym.prefixes:
            disconnected_flow_variables[name] = name

    flow_connections = OrderedDict()
    orig_equations = flat_class.equations[:]
    flat_class.equations = []

    for equation in orig_equations:
        if not isinstance(equation, ast.ConnectClause):
            flat_class.equations.append(equation)
            continue

        left_inner = getattr(equation, "_left_inner", False)
        right_inner = getattr(equation, "_right_inner", False)
        left_name = equation.left.name
        right_name = equation.right.name

        # Find connector variables by prefix in flat_class.symbols
        left_prefix = left_name + "."
        connector_vars = []
        for sym_name, sym in flat_class.symbols.items():
            if sym_name.startswith(left_prefix):
                suffix = sym_name[len(left_prefix) :]
                type_indices = getattr(sym.type, "indices", [])
                connector_vars.append((suffix, sym.prefixes, type_indices))

        if not connector_vars:
            # Elementary type connection (e.g., connecting Reals directly)
            flat_class.equations.append(ast.Equation(left=equation.left, right=equation.right))
            continue

        for suffix, prefixes, type_indices in connector_vars:
            l_name = left_name + "." + suffix
            r_name = right_name + "." + suffix
            left = ast.ComponentRef(
                name=l_name,
                indices=equation.left.indices + type_indices,
            )
            right = ast.ComponentRef(
                name=r_name,
                indices=equation.right.indices + type_indices,
            )

            if len(prefixes) == 0 or prefixes[0] in ["input", "output"]:
                flat_class.equations.append(ast.Equation(left=left, right=right))
            elif "flow" in prefixes:
                # Build flow connection groups for sum-to-zero equations
                left_key = (
                    l_name,
                    tuple(
                        i.value if isinstance(i, ast.Primary) else str(i)
                        for index_array in left.indices
                        for i in index_array
                        if i is not None
                    ),
                    left_inner,
                )
                right_key = (
                    r_name,
                    tuple(
                        i.value if isinstance(i, ast.Primary) else str(i)
                        for index_array in right.indices
                        for i in index_array
                        if i is not None
                    ),
                    right_inner,
                )

                left_connected = flow_connections.get(left_key, OrderedDict())
                right_connected = flow_connections.get(right_key, OrderedDict())

                left_connected.update(right_connected)
                connected = left_connected
                connected[left_key] = (left, left_inner)
                connected[right_key] = (right, right_inner)

                for k in connected:
                    flow_connections[k] = connected

                disconnected_flow_variables.pop(l_name, None)
                disconnected_flow_variables.pop(r_name, None)
            elif prefixes[0] in ["constant", "parameter"]:
                pass
            else:
                raise NotImplementedError(
                    "Unsupported connector variable prefixes {}".format(prefixes)
                )

    # Generate flow sum-to-zero equations
    processed: set[int] = set()
    for connected_variables in flow_connections.values():
        if id(connected_variables) not in processed:
            processed.add(id(connected_variables))
            operand_specs = list(connected_variables.values())
            if all(not op_spec[1] for op_spec in operand_specs):
                # All outer variables — no sign inversion needed
                operands = [op_spec[0] for op_spec in operand_specs]
            else:
                operands = [
                    (
                        op_spec[0]
                        if op_spec[1]
                        else ast.Expression(operator="-", operands=[op_spec[0]])
                    )
                    for op_spec in operand_specs
                ]
            expr = operands[-1]
            for op in reversed(operands[:-1]):
                expr = ast.Expression(operator="+", operands=[op, expr])
            flat_class.equations.append(ast.Equation(left=expr, right=ast.Primary(value=0)))

    # Disconnected flow variables default to 0
    for name in disconnected_flow_variables.values():
        flat_class.equations.append(
            ast.Equation(left=ast.ComponentRef(name=name), right=ast.Primary(value=0))
        )


def _get_parameter_value_from_chain(isym: InstanceSymbol) -> ast.Primary | None:
    """Walk an InstanceSymbol value chain to a literal, for inline parameter folding

    Returns None if literal value not found
    """
    val = isym.value
    seen = {id(isym)}
    while True:
        if val is None or (isinstance(val, ast.Primary) and val.value is None):
            return None
        if isinstance(val, ast.Primary):
            return val
        if isinstance(val, (int, float, bool, str)):
            return ast.Primary(value=val)
        if isinstance(val, InstanceSymbol):
            vid = id(val)
            if vid in seen:
                return None
            seen.add(vid)
            val = val.value
            continue
        return None


def _resolve_param_ref(name: str, flat_class: InstanceClass, seen: set[str]) -> ast.Primary | None:
    """Resolve a flat parameter/constant name to its literal value, following chains

    Returns None when the chain is unresolvable or cyclic
    """
    if name in seen:
        return None
    seen = seen | {name}
    flat_sym = flat_class.symbols.get(name)
    if flat_sym is None:
        return None
    return _fold_flat_value(flat_sym.value, flat_class, seen)


def _fold_flat_value(value, flat_class: InstanceClass, seen: set[str]) -> ast.Primary | None:
    """Fold an already-flattened value to an ast.Primary literal if possible

    Return None if any operand is unresolvable (e.g. references a non-constant variable
    or an unsupported operator).
    """
    if value is None or (isinstance(value, ast.Primary) and value.value is None):
        return None
    if isinstance(value, ast.Primary):
        return value
    if isinstance(value, (int, float, bool, str)):
        return ast.Primary(value=value)
    if isinstance(value, InstanceSymbol):
        return _resolve_param_ref(value.name, flat_class, seen)
    if isinstance(value, ast.ComponentRef) and not value.child:
        return _resolve_param_ref(value.name, flat_class, seen)
    if isinstance(value, ast.Expression):
        folded_operands: list[ast.Primary] = []
        for operand in value.operands:
            folded_operand = _fold_flat_value(operand, flat_class, seen)
            if folded_operand is None:
                return None
            folded_operands.append(folded_operand)
        operands = folded_operands
        op_str = str(value.operator)
        try:
            if len(operands) == 1:
                op_func = ExpressionEvaluator.unary_operator.get(op_str)
                if op_func is None:
                    return None
                return ast.Primary(value=op_func(operands[0].value))
            op_func = ExpressionEvaluator.binary_operator.get(op_str)
            if op_func is None:
                return None
            return ast.Primary(value=op_func(operands[0].value, operands[1].value))
        except Exception:
            return None
    return None


def _evaluate_parameter_values(flat_class: InstanceClass) -> None:
    """Fold parameter and constant symbol values to ast.Primary

    Unresolvable or cyclic references are left unchanged.
    """
    _FOLD_PREFIXES = frozenset({"parameter", "constant"})
    for sym in flat_class.symbols.values():
        if not (_FOLD_PREFIXES & set(sym.prefixes)):
            continue
        folded = _fold_flat_value(sym.value, flat_class, set())
        if folded is not None:
            sym.value = folded


def _generate_value_equations(flat_class: InstanceClass) -> None:
    """Convert resolved value modifications to equations (MLS 5.6.2 step 1.4).

    For each non-parameter/non-constant flat symbol with a resolved .value,
    emit an equation  sym = value  and clear sym.value to the sentinel.

    Parameters, constants and external objects retain their .value as a declaration
    binding (used by backends as the constant/parameter value or constructor call).

    ComponentRef operands that remain in source scope (when expression
    evaluation failed) are flattened to dot-separated names by
    _EquationRefResolver using the symbol's own prefix.
    """
    _NON_EQUATION_PREFIXES = frozenset({"constant", "parameter"})
    walker = TreeWalker()
    for flat_name, sym in list(flat_class.symbols.items()):
        value = sym.value
        if value is None or (isinstance(value, ast.Primary) and value.value is None):
            continue
        if _NON_EQUATION_PREFIXES & set(sym.prefixes) or ast.is_external_object(sym.type):
            continue

        rhs = copy.deepcopy(_to_ast_value(value))

        # Resolve any source-scope ComponentRefs remaining in rhs (happens when
        # _resolve_expression fails and keeps the original ast.Expression).
        # The prefix for source-scope refs inside this symbol's value equals the
        # instance path containing the symbol (everything before the last dot).
        prefix = flat_name.rsplit(".", 1)[0] if "." in flat_name else ""
        resolver = _EquationRefResolver(flat_class, prefix)
        walker.walk(resolver, rhs)

        flat_class.equations.append(
            ast.Equation(
                left=ast.ComponentRef(name=flat_name),
                right=rhs,
            )
        )
        sym.value = ast.Primary(value=None)


def _process_transitions(flat_class: InstanceClass):
    # TODO: 3. Process transitions in the flattened tree
    pass


def _flatten_name(
    element: InstanceElement,
    remove_prefix: str = "",
) -> str:
    """Flatten the instance path into a name str

    :param instance: The instance having the name to flatten
    :param remove_prefix: The prefix to remove from the name
    :return: The flattened name
    """
    assert isinstance(element, InstanceElement)
    element_full_name = element_instance_name_tuple(element)
    flat_name_start = 0
    for names in zip(element_full_name, remove_prefix.split(".")):
        if names[0] != names[1]:
            break
        flat_name_start += 1
    return ".".join(element_full_name[flat_name_start:])


def _class_lineage_contains(instance: InstanceClass, target: ast.Class) -> bool:
    """Whether instance's class or any of its transitive extends classes is target"""
    if instance.ast_ref is target or (
        instance.ast_ref is not None and instance.ast_ref.full_name == target.full_name
    ):
        return True
    return any(
        isinstance(extends, InstanceClass) and _class_lineage_contains(extends, target)
        for extends in instance.extends
    )


def _flat_name_from_scope(
    element: InstanceElement,
    scope: InstanceClass,
    context: InstanceClass,
    name_flat_class: InstanceClass,
) -> str | None:
    """Rebuild the flat name of an element found through the class tree.

    Returns None when element does not lie inside scope or no enclosing instance
    matches.
    """
    scope_class = scope.ast_ref
    if not isinstance(scope_class, ast.Class):
        return None
    element_tuple = element_instance_name_tuple(element)
    scope_tuple = element_instance_name_tuple(scope)
    if element_tuple[: len(scope_tuple)] != scope_tuple:
        return None
    relative = element_tuple[len(scope_tuple) :]
    current: InstanceElement | None = context
    while current is not None:
        if isinstance(current, InstanceClass) and _class_lineage_contains(current, scope_class):
            prefix = _flatten_name(current, name_flat_class.full_instance_name)
            return ".".join(filter(None, (prefix, *relative)))
        current = getattr(current, "parent_instance", None)
    return None


def _resolve_name(
    name: str | ast.ComponentRef,
    scope: InstanceClass | ast.Class,
    ctx: FlatteningContext,
) -> InstanceClass | InstanceSymbol:
    """Resolve a name reference and return a flat-named element.

    Two contexts govern resolution, which usually coincide but can differ for
    modifications written in a base class that reference symbols in a derived class
    (MLS section 4.5.1 and 5.6):

    - ``scope``: where to look the name up (the syntactic scope where the reference
      appears, e.g. the base class containing a modification expression).
    - ``ctx.flat_class`` / ``ctx.name_flat_class``: the root model relative to which
      the returned element's flat path is computed.  ``ctx.flat_class`` is also where
      the element is cached/registered; ``ctx.name_flat_class`` overrides the naming
      root without touching ``ctx.flat_class.symbols``.

    Pass a ``replace()`` variant of the context with ``name_flat_class`` set when
    ``scope`` and the flat-naming root differ - for example, when resolving a
    ComponentRef that appears in a modification value
    (``_resolve_modification_attribute``).  When ``name_flat_class`` is given the
    returned element is a clone with the correct flat name, but it is *not*
    registered in ``name_flat_class.symbols``; the element will be registered
    through its own definition site when it is processed in the normal flattening
    pass.
    """

    # Implements points A-C of the MLS 5.6.2 outline in _flatten_instance: resolve the
    # reference to the real instance, rename it to the global unique dot-separated
    # identifier, instantiating classes and symbols as needed along the way.

    # When scope is a raw ast.Class (not yet an InstanceClass), find the
    # corresponding InstanceClass by walking up the instance tree from
    # ctx.flat_class.  This happens for deeply-nested modifications whose scope
    # wasn't resolved to an InstanceClass during instantiation.
    if not isinstance(scope, InstanceClass):
        current = ctx.flat_class
        while current is not None:
            if isinstance(current, InstanceClass) and (
                current.ast_ref is scope
                or (current.ast_ref is not None and current.ast_ref.full_name == scope.full_name)
            ):
                scope = current
                break
            current = getattr(current, "parent_instance", None)
        if not isinstance(scope, InstanceClass):
            raise FlatteningError(
                f"Unable to find instance for scope {scope.full_name} "
                f"from {ctx.flat_class.full_name}"
            )

    # Step C: Fully instantiate the scope class if needed.
    # Unnamed extends (name='') must NOT be cached to avoid collision when a class
    # has multiple unnamed extends — two different extends would share the same key.
    # Named scopes are cached (update_parent_instance=True) for performance.
    if scope.instantiation_state < InstantiationState.FULL:
        scope = _instantiate_class(
            scope,
            ast.ClassModification(),
            scope.parent_instance,  # type: ignore[arg-type]
            guard=ctx.guard,
            opts=ctx.opts,
            update_parent_instance=bool(scope.name),
        )

    found = _find_name(
        scope,
        name,
        ctx.guard,
        LookupOptions(instantiate_in_place=ctx.opts.instantiate_in_place),
    )
    if found is None:
        raise ModelicaSemanticError(f"Unable to resolve {name} in scope {scope.full_name}")

    is_symbol = isinstance(found, ast.Symbol)

    if (
        not isinstance(found, InstanceElement)
        or found.instantiation_state < InstantiationState.FULL
    ):
        element = _instantiate_element(
            found,
            scope,
            ast.ClassModification(),
            guard=ctx.guard,
            opts=ctx.opts,
        )
    else:
        element = found

    # Deduplication against name_flat_class.symbols is intentionally skipped: entries
    # there may have been registered by _flatten_instance's direct path without updating
    # parent_instance, so returning them would give the wrong parent for
    # modification-value clones.  Multiple modifications referencing the same symbol
    # will receive distinct clones — safe as long as consumers key off the name string
    # rather than object identity (which is the current convention).
    if (name_flat_class := ctx.name_flat_class) is not None:
        root_tuple = tuple(name_flat_class.full_instance_name.split("."))
        if element_instance_name_tuple(element)[: len(root_tuple)] == root_tuple:
            flat_name = _flatten_name(element, name_flat_class.full_instance_name)
        else:
            # element was found through the class tree so rebuild the flat name
            flat_name = _flat_name_from_scope(element, scope, ctx.flat_class, name_flat_class)
            if flat_name is None:
                flat_name = _flatten_name(element, name_flat_class.full_instance_name)
        element = element.clone()
        element.name = flat_name
        element.parent_instance = name_flat_class
        element.parent = name_flat_class
        return cast(InstanceClass | InstanceSymbol, element)

    flat_class = ctx.flat_class
    flat_name = _flatten_name(element, flat_class.full_instance_name)

    # Check to see if the name is already resolved
    if is_symbol and flat_name in flat_class.symbols:
        return cast(InstanceClass | InstanceSymbol, flat_class.symbols[flat_name])
    elif flat_name in flat_class.classes:
        return cast(InstanceClass | InstanceSymbol, flat_class.classes[flat_name])

    # Make copy so we can flatten name without changing originals.
    # Reparent under flat_class so full_instance_name / full_name reflect
    # the flat path (flat_name already encodes the ancestor components).
    element = element.clone()
    element.name = flat_name
    element.parent_instance = flat_class
    element.parent = flat_class
    if is_symbol:
        # Composite lookup skips the flatten walk, so back-fill the declared literal
        symbol = cast(InstanceSymbol, element)
        const_val = _get_constant_value(symbol)
        if const_val is not None:
            symbol.value = const_val
        flat_class.symbols[flat_name] = symbol  # type: ignore[assignment]
    else:
        flat_class.classes[flat_name] = cast(InstanceClass, element)  # type: ignore[assignment]

    return cast(InstanceClass | InstanceSymbol, element)


def _instantiate_element(
    element: ast.Class | ast.Symbol | InstanceClass | InstanceSymbol,
    scope: InstanceClass,
    modification_environment: ast.ClassModification,
    *,
    guard: RecursionGuard | None = None,
    opts: LookupOptions | None = None,
    update_parent_instance: bool = True,
    target_state: InstantiationState = InstantiationState.FULL,
) -> InstanceClass | InstanceSymbol:

    if guard is None:
        guard = RecursionGuard()
    if opts is None:
        opts = LookupOptions(instantiate_in_place=False)

    is_symbol = isinstance(element, ast.Symbol)

    if isinstance(element, InstanceElement):
        if is_symbol:
            # For symbols, class_to_instantiate (below) will be the
            # containing class (element.parent).  Its parent in the instance
            # tree is element.parent_instance.parent_instance, NOT
            # element.parent_instance (which IS the containing class).
            assert element.parent_instance is not None
            parent_instance = element.parent_instance.parent_instance
        else:
            parent_instance = element.parent_instance
        parent = element.parent
    else:
        element_class = element.parent if is_symbol else element
        assert element_class is not None
        parent = _get_lexical_parent_instance(
            element_class,
            scope,
            guard=guard,
            opts=opts,
        )
        parent_instance = parent

    class_to_instantiate = element.parent if is_symbol else element
    assert class_to_instantiate is not None
    assert parent_instance is not None
    instance = _instantiate_class(
        class_to_instantiate,
        ast.ClassModification(),
        parent_instance,
        guard=guard,
        opts=opts,
        update_parent_instance=update_parent_instance,
        target_state=target_state,
    )

    if is_symbol:
        return cast(InstanceSymbol, instance.symbols[element.name])
    else:
        return instance


# ---------------------------------------------------------------------------
# Adapter: InstanceClass → ast.Class / ast.Tree  (for backend compatibility)
# ---------------------------------------------------------------------------

_VALUE_ATTRS = (
    "start",
    "min",
    "max",
    "nominal",
    "value",
    "fixed",
    "unit",
    "quantity",
    "displayUnit",
)


def _find_builtin_value_modification(type_class) -> ast.Primary | None:
    """Find a "value" modification on the builtin leaf of type_class, if any.

    For a symbol typed directly as a builtin, the leaf is type_class's own
    same-named synthetic member. For a type that is itself an alias one or more
    levels removed from a builtin (e.g. `type Accel = Real(...)`), that synthetic
    member instead lives inside the alias's own unnamed extends chain; ast_ref.name
    (not the blanked .name of an unnamed extends instance) identifies it there.
    """
    if not isinstance(type_class, InstanceClass):
        return None
    ast_name = type_class.ast_ref.name if type_class.ast_ref is not None else type_class.name
    if ast_name in InstanceTree.BUILTIN_TYPES:
        builtin_sym = type_class.symbols.get(ast_name)
        if isinstance(builtin_sym, InstanceSymbol):
            for arg in builtin_sym.modification_environment.arguments:
                if (
                    isinstance(arg.value, ast.ElementModification)
                    and arg.value.component.name == "value"
                    and arg.value.modifications
                ):
                    mod_val = arg.value.modifications[0]
                    if isinstance(mod_val, ast.Primary):
                        return mod_val
    for ext in type_class.extends:
        found = _find_builtin_value_modification(ext)
        if found is not None:
            return found
    return None


def _get_constant_value(isym: InstanceSymbol):
    """Extract the resolved constant value from an InstanceSymbol, or None if unavailable."""
    if "constant" not in isym.prefixes:
        return None
    # Check if value was already resolved
    if isym.value is not None and not (
        isinstance(isym.value, ast.Primary) and isym.value.value is None
    ):
        return isym.value
    return _find_builtin_value_modification(isym.type)


def _to_ast_value(val):
    """Wrap a raw Python value or InstanceSymbol back into an AST node."""
    if isinstance(val, ast.Primary):
        return val
    if isinstance(val, (ast.Expression, ast.Array, ast.ComponentRef)):
        return val
    if isinstance(val, InstanceSymbol):
        # For constants, substitute the actual value (MLS 5.6.2)
        const_val = _get_constant_value(val)
        if const_val is not None:
            return const_val
        # An InstanceSymbol here came out of name resolution, so its name is
        # already the final flat name -- mark the ref so later passes don't
        # re-scope it (it may be spelled like a raw local name of a sibling).
        return ast.ComponentRef(name=val.name, resolved=True)
    if isinstance(val, (int, float, bool, str)) or val is None:
        return ast.Primary(value=val)
    return val


def _instance_to_ast_symbol(isym: InstanceSymbol) -> ast.Symbol:
    """Convert an InstanceSymbol to a plain ast.Symbol for TreeWalker compatibility."""
    sym = ast.Symbol()
    for attr in (
        "name",
        "type",
        "prefixes",
        "replaceable",
        "final",
        "inner",
        "outer",
        "dimensions",
        "comment",
        "id",
        "order",
        "visibility",
        "class_modification",
    ):
        setattr(sym, attr, getattr(isym, attr))
    # Wrap raw values back into ast.Primary for backend compatibility
    for attr in _VALUE_ATTRS:
        setattr(sym, attr, _to_ast_value(getattr(isym, attr)))
    # Normalize type to ComponentRef for TreeWalker compatibility
    if isinstance(sym.type, InstanceClass):
        if ast.is_external_object(sym.type):
            # Fully qualified so backends can look it up in external_objects
            sym.type = ast.ComponentRef.from_string(sym.type.full_name)
        else:
            sym.type = ast.ComponentRef(name=sym.type.name)
    return sym


def _instance_to_ast_class(flat_instance: InstanceClass) -> ast.Class:
    """Convert a flat InstanceClass to a plain ast.Class for backend consumption."""
    flat_class = ast.Class()
    flat_class.name = flat_instance.name
    flat_class.type = flat_instance.type
    flat_class.comment = flat_instance.comment
    flat_class.annotation = flat_instance.annotation
    flat_class.external = flat_instance.external
    flat_class.external_objects = flat_instance.external_objects
    flat_class.derivatives = flat_instance.derivatives

    # Convert symbols
    for name, isym in flat_instance.symbols.items():
        sym = _instance_to_ast_symbol(cast(InstanceSymbol, isym))
        sym.parent = flat_class
        flat_class.symbols[name] = sym

    # Equations are plain AST nodes — copy directly
    flat_class.equations = flat_instance.equations
    flat_class.initial_equations = flat_instance.initial_equations
    flat_class.statements = flat_instance.statements
    flat_class.initial_statements = flat_instance.initial_statements

    # Functions
    for fname, func in flat_instance.functions.items():
        if isinstance(func, InstanceClass):
            flat_class.functions[fname] = _instance_to_ast_class(func)
        else:
            flat_class.functions[fname] = func

    return flat_class


def _add_connector_symbols(
    instance: InstanceClass,
    flat_class: ast.Class,
    prefix: str,
) -> None:
    """Walk the instance tree and add connector-level symbols to *flat_class*.

    ``expand_connectors`` expects a symbol entry for each connector (e.g.
    ``a.up``) with a ``_connector_type`` attribute containing a flat
    ``ast.Class`` of the connector's variables.  The new flattening only
    produces leaf symbols (``a.up.H``, ``a.up.Q``), so we recreate the
    intermediate entries here.
    """
    for name, sym in instance.symbols.items():
        if not isinstance(sym.type, InstanceClass):
            continue
        full_name = prefix + "." + name if prefix else name
        if sym.type.type in ("connector", "expandableconnector"):
            # Create a stub symbol for this connector
            stub = ast.Symbol()
            stub.name = full_name
            stub.type = ast.ComponentRef(name=sym.type.name)
            stub.prefixes = list(sym.prefixes)
            stub.comment = sym.comment
            # Flatten the connector type to get its variables
            connector_flat = flatten_instance(sym.type)
            stub._connector_type = _instance_to_ast_class(connector_flat)
            flat_class.symbols[full_name] = stub
        # Recurse into composite types (models containing connectors)
        _add_connector_symbols(sym.type, flat_class, full_name)
    # Recurse into extends instances (connectors inherited from base classes)
    for extends in instance.extends:
        if isinstance(extends, InstanceClass):
            _add_connector_symbols(extends, flat_class, prefix)


def flatten_class(
    root: ast.Tree,
    class_name: str | ast.ComponentRef,
    *,
    expand_connect: bool = True,
    evaluate_parameters: bool = False,
) -> InstanceClass:
    """Instantiate and flatten class_name, returning the flat InstanceClass."""
    instance = instantiate(root, str(class_name))
    return flatten_instance(
        instance,
        expand_connect=expand_connect,
        evaluate_parameters=evaluate_parameters,
    )


def flatten_to_tree(root: ast.Tree, class_name: ast.ComponentRef) -> ast.Tree:
    """Flatten a class using the new instantiation/flattening pipeline,
    returning an ast.Tree compatible with legacy backends.

    Plug-compatible with legacy ``flatten(root, class_name)``.
    """
    # 1. Instantiate
    class_name_str = str(class_name)
    instance = instantiate(root, class_name_str)

    # 2. Flatten (defer connect expansion to expand_connectors below)
    flat_instance = flatten_instance(instance, expand_connect=False)

    # 3. Convert InstanceClass → ast.Class
    inputs = {
        name: _input_formals(func)
        for name, func in flat_instance.functions.items()
        if isinstance(func, InstanceClass)
    }
    flat_class = _instance_to_ast_class(flat_instance)

    # 4. Add connector-level symbols with _connector_type for expand_connectors.
    #    Must happen before the ComponentRef walk so connector names (e.g. plug_p)
    #    are present in flat_class.symbols and equation refs like plug_p.pin get
    #    resolved.  The new flattening recurses into connectors producing leaf
    #    symbols (e.g. a.up.H, a.up.Q) but expand_connectors expects an
    #    intermediate symbol for each connector (e.g. a.up) with _connector_type.
    _add_connector_symbols(instance, flat_class, prefix="")

    # 5. Resolve component refs in symbol attributes (e.g. value = 2 * p1 → 2 * nested.p1).
    # Symbols are fresh objects from _instance_to_ast_class, but their value attributes
    # (start, min, max, value, …) come from _to_ast_value which returns ComponentRef /
    # Expression / Array objects BY REFERENCE from the parsed AST.  ComponentRefFlattener
    # mutates those objects in-place, which would corrupt the shared parsed AST and break
    # subsequent flattenings of other models.  Deepcopy only the non-trivial attrs before
    # walking; Primary / scalar values are immutable and safe to share.
    # _connector_type on connector stubs must be hidden from the walker: it holds
    # an ast.Class whose ComponentRefs are shared with the parsed AST and must not
    # be mutated.  Strip and restore around the walk.
    connector_types = {}
    for sym_name, sym in flat_class.symbols.items():
        ct = sym.__dict__.pop("_connector_type", None)
        if ct is not None:
            connector_types[sym_name] = ct
    w = TreeWalker()
    for sym_name, sym in flat_class.symbols.items():
        prefix = sym_name.rsplit(".", 1)[0] + "." if "." in sym_name else ""
        for attr in _VALUE_ATTRS:
            val = getattr(sym, attr, None)
            if not isinstance(val, (ast.Primary, type(None), int, float, bool, str)):
                setattr(sym, attr, copy.deepcopy(val))
        if sym.dimensions:
            sym.dimensions = copy.deepcopy(sym.dimensions)
        w.walk(ComponentRefFlattener(flat_class, prefix), sym)
    for sym_name, ct in connector_types.items():
        flat_class.symbols[sym_name]._connector_type = ct

    # 6. Post-processing (same order as legacy flatten)
    expand_connectors(flat_class)
    for name, func in flat_class.functions.items():
        add_variable_value_statements(func, inputs.get(name, set()))
    annotate_states(flat_class)

    # 6. Build ast.Tree
    out = ast.Tree()
    # Drop the builtin stub classes ast.Tree pre-populates for name lookup: the flat
    # output needs only the flat class and its functions, like the legacy flatten output
    out.classes.clear()
    flat_name = class_name_str
    flat_class.name = flat_name
    out.classes[flat_name] = flat_class

    # Pull functions to top level (before the model class)
    functions_and_classes = flat_class.functions
    flat_class.functions = OrderedDict()
    functions_and_classes.update(out.classes)
    out.classes = functions_and_classes

    return out


# ---------------------------------------------------------------------------
# Post-processing helpers (used by flatten_to_tree above)
# ---------------------------------------------------------------------------


class ComponentRefFlattener(TreeListener):
    """
    A listener that flattens references to components and performs name mangling,
    it also locates all symbols and determines which are states (
    one of the equations contains a derivative of the symbol)
    """

    def __init__(self, container: ast.Class, instance_prefix: str):
        self.container = container
        self.instance_prefix = instance_prefix
        self.depth = 0
        self.cutoff_depth = sys.maxsize
        self.inside_modification = 0  # We do flatten component references in modifications
        self.iterators: list[str] = []
        super().__init__()

    def enterClassModificationArgument(self, tree: ast.ClassModificationArgument):
        if tree.scope is not None:
            self.inside_modification += 1

    def exitClassModificationArgument(self, tree: ast.ClassModificationArgument):
        if tree.scope is not None:
            self.inside_modification -= 1

    def exitForIndex(self, tree: ast.ForIndex):
        # Only after the range, which is not in scope of its own iterator (MLS 11.2.2).
        self.iterators.append(tree.name)

    def exitForArray(self, tree: ast.ForArray):
        del self.iterators[-len(tree.indices) :]

    def enterComponentRef(self, tree: ast.ComponentRef):
        self.depth += 1
        if self.depth > self.cutoff_depth:
            return

        if tree.resolved:
            return

        if tree.name in self.iterators and not tree.child:
            self.cutoff_depth = self.depth
            return

        # Compose flatted name
        new_name = self.instance_prefix + tree.name
        c = tree
        while len(c.child) > 0:
            c = c.child[0]
            new_name += "." + c.name

        # If the flattened name exists in the container, use it.
        # Otherwise, skip this reference.
        # We also do not want to modify any component references inside
        # modifications (that still need to be applied), as those have an
        # accompanying scope and will be handled by the modification applier.
        # Only when modifications have been applied, will they be picked up
        # below.
        if new_name in self.container.symbols and self.inside_modification == 0:
            tree.name = new_name
            c = tree
            while len(c.child) > 0:
                c = c.child[0]
                tree.indices += c.indices
            tree.child = []
            tree.resolved = True
        else:
            # The component was not found in the container.  We leave this
            # reference alone.
            self.cutoff_depth = self.depth

    def exitComponentRef(self, tree: ast.ComponentRef):
        self.depth -= 1
        if self.depth < self.cutoff_depth:
            self.cutoff_depth = sys.maxsize


def expand_connectors(node: ast.Class) -> None:
    # keep track of which flow variables have been connected to, and which ones haven't
    disconnected_flow_variables = OrderedDict()
    for sym in node.symbols.values():
        if "flow" in sym.prefixes:
            disconnected_flow_variables[sym.name] = sym

    # add flow equations
    # for all equations in original class
    flow_connections = OrderedDict()
    orig_equations = node.equations[:]
    node.equations = []
    for equation in orig_equations:
        if isinstance(equation, ast.ConnectClause):
            # expand connector
            if len(equation.left.child) != 0:
                raise Exception(
                    "Could not resolve {} in connect clause ({}*, {}*)".format(
                        equation.left, equation.left, equation.right
                    )
                )
            if len(equation.right.child) != 0:
                raise Exception(
                    "Could not resolve {} in connect clause ({}*, {}*)".format(
                        equation.right, equation.left, equation.right
                    )
                )

            sym_left = node.symbols[equation.left.name]
            sym_right = node.symbols[equation.right.name]

            class_left = getattr(sym_left, "_connector_type", None)
            class_right = getattr(sym_right, "_connector_type", None)
            if class_left is None or class_right is None:
                # Elementary connect (no connector type — e.g. Real): emit equation directly.
                primary_types = ["Real"]
                # TODO
                if (
                    sym_left.type.name not in primary_types
                    or sym_right.type.name not in primary_types
                ):
                    logger.warning(
                        "Connector class {} or {} not defined.  "
                        "Assuming it to be an elementary type.".format(
                            sym_left.type, sym_right.type
                        )
                    )
                connect_equation = ast.Equation(left=equation.left, right=equation.right)
                node.equations.append(connect_equation)
            else:
                # TODO: Add check about matching inputs and outputs

                for connector_variable in class_left.symbols.values():
                    left_name = equation.left.name + "." + connector_variable.name
                    right_name = equation.right.name + "." + connector_variable.name
                    left = ast.ComponentRef(
                        name=left_name,
                        indices=equation.left.indices + connector_variable.type.indices,
                    )
                    right = ast.ComponentRef(
                        name=right_name,
                        indices=equation.right.indices + connector_variable.type.indices,
                    )
                    if len(connector_variable.prefixes) == 0 or connector_variable.prefixes[0] in [
                        "input",
                        "output",
                    ]:
                        connect_equation = ast.Equation(left=left, right=right)
                        node.equations.append(connect_equation)
                    elif connector_variable.prefixes == ["flow"]:
                        # TODO generic way to get a tuple representation of a component ref, including indices.
                        left_key = (
                            left_name,
                            tuple(
                                i.value if isinstance(i, ast.Primary) else str(i)
                                for index_array in left.indices
                                for i in index_array
                                if i is not None
                            ),
                            getattr(equation, "_left_inner", False),
                        )
                        right_key = (
                            right_name,
                            tuple(
                                i.value if isinstance(i, ast.Primary) else str(i)
                                for index_array in right.indices
                                for i in index_array
                                if i is not None
                            ),
                            getattr(equation, "_right_inner", False),
                        )

                        left_connected_variables = flow_connections.get(left_key, OrderedDict())
                        right_connected_variables = flow_connections.get(right_key, OrderedDict())

                        left_connected_variables.update(right_connected_variables)
                        connected_variables = left_connected_variables
                        connected_variables[left_key] = (
                            left,
                            getattr(equation, "_left_inner", False),
                        )
                        connected_variables[right_key] = (
                            right,
                            getattr(equation, "_right_inner", False),
                        )

                        for connected_variable in connected_variables:
                            flow_connections[connected_variable] = connected_variables

                        # TODO When dealing with an array of connectors, we can lose
                        # disconnected flow variables in this way.  We don't initialize
                        # all components of vectors to zero in 'flow_connections' as we
                        # do not always know the length of vectors a priori.
                        disconnected_flow_variables.pop(left_name, None)
                        disconnected_flow_variables.pop(right_name, None)
                    elif connector_variable.prefixes[0] in ["constant", "parameter"]:
                        # Skip constants and parameters in connectors.
                        pass
                    else:
                        raise Exception(
                            "Unsupported connector variable prefixes {}".format(
                                connector_variable.prefixes
                            )
                        )
        else:
            node.equations.append(equation)

    processed = []  # OrderedDict is not hashable, so we cannot use sets.
    for connected_variables in flow_connections.values():
        if connected_variables not in processed:
            operand_specs = list(connected_variables.values())
            if np.all([not op_spec[1] for op_spec in operand_specs]):
                # All outer variables. Don't include unnecessary minus expressions.
                operands = [op_spec[0] for op_spec in operand_specs]
            else:
                operands = [
                    (
                        op_spec[0]
                        if op_spec[1]
                        else ast.Expression(operator="-", operands=[op_spec[0]])
                    )
                    for op_spec in operand_specs
                ]
            expr = operands[-1]
            for op in reversed(operands[:-1]):
                expr = ast.Expression(operator="+", operands=[op, expr])
            connect_equation = ast.Equation(left=expr, right=ast.Primary(value=0))
            node.equations.append(connect_equation)
            processed.append(connected_variables)

    # disconnected flow variables default to 0
    for sym in disconnected_flow_variables.values():
        connect_equation = ast.Equation(left=sym, right=ast.Primary(value=0))
        node.equations.append(connect_equation)

    # strip connector symbols
    for i, sym in list(node.symbols.items()):
        if getattr(sym, "_connector_type", None) is not None:
            del node.symbols[i]


def add_variable_value_statements(node: ast.Class, inputs: set[str]) -> None:
    """Turn the non-input bindings of a function into leading statements (MLS 12.4.4).

    Raises:
        ModelicaSemanticError: if the bindings depend on each other in a cycle
    """
    # An external function has no statements, so its bindings stay on the symbols
    if node.external is not None:
        return
    bound = {}
    for name, sym in node.symbols.items():
        # Bindings of inputs, including record input fields, are default arguments
        if "input" in sym.prefixes or name.split(".")[0] in inputs:
            continue
        # An external object is built by its binding, not assigned (MLS 12.9.7)
        if str(sym.type) in node.external_objects:
            continue
        if not (isinstance(sym.value, ast.Primary) and sym.value.value is None):
            bound[name] = sym
    deps = {
        name: {
            other
            for ref in _referenced_names(sym.value)
            for other in bound
            if other == ref or other.startswith(ref + ".")
        }
        for name, sym in bound.items()
    }
    bindings = []
    while deps:
        # Declaration order among the bindings whose dependencies have run
        ready = next((n for n, d in deps.items() if not d & deps.keys()), None)
        if ready is None:
            raise ModelicaSemanticError(
                f"Bindings of {', '.join(deps)} in function {node.name} depend on each other"
            )
        del deps[ready]
        sym = bound[ready]
        bindings.append(ast.AssignmentStatement(left=[sym], right=sym.value))
        sym.value = ast.Primary(value=None)
    node.statements[:0] = bindings


def _referenced_names(expr) -> set[str]:
    """Return the full names of the component references in *expr*."""
    names: set[str] = set()
    children: set[int] = set()

    class Collector(TreeListener):
        def enterComponentRef(self, tree: ast.ComponentRef) -> None:
            children.update(id(c) for c in tree.child)
            if id(tree) not in children:
                names.add(".".join(tree.to_tuple()))

    TreeWalker().walk(Collector(), expr)
    return names


def _input_formals(func: InstanceClass) -> set[str]:
    """Return the names of the input formals of a flat function, including inherited ones."""
    ref = func.ast_ref
    own = list(ref.symbols.values()) if isinstance(ref, ast.Class) else []
    inherited = [
        s for e in func.extends if isinstance(e, InstanceClass) for s in _declared_symbols(e)
    ]
    return {s.name for s in own + inherited if "input" in s.prefixes}


def _declared_symbols(cls: InstanceClass) -> list[InstanceSymbol]:
    """Return the components declared in *cls* in flat order, first name wins."""
    symbols: dict[str, InstanceSymbol] = dict(cls.symbols)  # type: ignore[arg-type]
    for base in (e for e in cls.extends if isinstance(e, InstanceClass)):
        for sym in _declared_symbols(base):
            symbols.setdefault(sym.name, sym)
    return list(symbols.values())


class StateAnnotator(TreeListener):
    """
    Finds all variables that are differentiated and annotates them with the state prefix
    """

    def __init__(self, node: ast.Class):
        self.node = node
        self.in_der = 0
        super().__init__()

    def enterExpression(self, tree: ast.Expression):
        """
        When entering an expression, check if it is a derivative, if it is
        put state prefix on contained symbols
        """
        if tree.operator == "der":
            self.in_der += 1

    def exitExpression(self, tree: ast.Expression):
        if tree.operator == "der":
            self.in_der -= 1

    def exitComponentRef(self, tree: ast.ComponentRef):
        if self.in_der > 0:
            assert len(tree.child) == 0

            try:
                s = self.node.symbols[tree.name]
            except KeyError:
                # Ignore index variables, parameters, and so forth.
                pass
            else:
                if "state" not in s.prefixes:
                    s.prefixes.append("state")


def annotate_states(node: ast.Class) -> None:
    """
    Finds all derivative expressions and annotates all differentiated
    symbols as states by adding state the prefix list
    :param node: node of tree to walk
    :return:
    """
    w = TreeWalker()
    w.walk(StateAnnotator(node), node)
