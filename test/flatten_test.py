#!/usr/bin/env python
"""
Tests for tree.flatten_instance() / tree.flatten().
"""

import copy
import logging
import os
import pickle
import re

from conftest_parse import (
    MSL4_DIR,
    _flush,
    parse_and_flatten_model,
    parse_and_instantiate_model,
    parse_model_files,
)

from pymoca import ast
from pymoca import parser
from pymoca import tree
from pymoca.tree._connection_sets import is_whole, part_subscripts, slice_values

import pytest


def test_aircraft():
    parse_and_flatten_model("Aircraft.mo", "Aircraft")
    _flush()


def test_bouncing_ball():
    parse_and_flatten_model("BouncingBall.mo", "BouncingBall")
    _flush()


def test_estimator():
    parse_and_flatten_model("Estimator.mo", "Estimator")
    _flush()


def test_spring():
    parse_and_flatten_model("Spring.mo", "Spring")
    _flush()


def test_duplicate_state():
    parse_and_flatten_model("DuplicateState.mo", "DuplicateState")
    _flush()


def test_flatten_tree_contains_only_model_and_functions():
    ast_tree = parse_model_files("Spring.mo")
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef(name="Spring"))
    assert list(flat_tree.classes) == ["Spring"]


def test_function_pull():
    ast_tree = parse_model_files("FunctionPull.mo")

    class_name = "Level1.Level2.Level3.Function5"
    comp_ref = ast.ComponentRef.from_string(class_name)

    flat_tree = tree.flatten(ast_tree, comp_ref)

    # Flat output holds only the model and its pulled functions, no builtin stubs
    assert all(c.startswith("Level1.") for c in flat_tree.classes)

    # Check if all referenced functions are pulled in
    assert "Level1.Level2.Level3.f" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.times2" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.square" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.not_called" not in flat_tree.classes

    # Check if the classes in the flattened tree have the right type
    assert flat_tree.classes["Level1.Level2.Level3.Function5"].type == "model"

    assert flat_tree.classes["Level1.Level2.Level3.f"].type == "function"
    assert flat_tree.classes["Level1.Level2.Level3.TestPackage.times2"].type == "function"
    assert flat_tree.classes["Level1.Level2.Level3.TestPackage.square"].type == "function"

    # Check whether input/output information of functions comes along properly
    func_t2 = flat_tree.classes["Level1.Level2.Level3.TestPackage.times2"]
    assert "input" in func_t2.symbols["x"].prefixes
    assert "output" in func_t2.symbols["y"].prefixes

    # Check if built-in function call statement comes along properly
    func_f = flat_tree.classes["Level1.Level2.Level3.f"]
    assert func_f.statements[0].right.operator == "*"
    # Check if user-specified function call statement comes along properly
    assert (
        func_f.statements[0].right.operands[0].operator == "Level1.Level2.Level3.TestPackage.times2"
    )


def test_flattening_inheritance_tree():
    """Test flattening multi-level class hierarchy with modifications but no equations"""
    flat_tree = parse_and_flatten_model("InstantiationTree.mo", "TreeModel.Tree")

    # Non-value attribute modifications stay on the symbol
    expect_attrs = (
        ("w", "nominal", 2.0),
        ("b.t", "nominal", 1.0),
        ("t", "nominal", 2.0),
    )
    for name, attr, value in expect_attrs:
        assert name in flat_tree.symbols
        symbol = flat_tree.symbols[name]
        assert getattr(symbol, attr) == value

    # Value modifications on plain variables (Integer l.c, l2.c) become equations;
    # the symbol .value is cleared to sentinel.
    for name in ("l.c", "l2.c"):
        assert name in flat_tree.symbols
        sym = flat_tree.symbols[name]
        assert isinstance(sym.value, ast.Primary) and sym.value.value is None

    # Equations contain l.c = 1 and l2.c = 2
    eq_map = {
        eq.left.name: eq.right
        for eq in flat_tree.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert isinstance(eq_map["l.c"], ast.Primary) and eq_map["l.c"].value == 1
    assert isinstance(eq_map["l2.c"], ast.Primary) and eq_map["l2.c"].value == 2


def test_flattening_spring_system():
    """Test flattening of a simple class hierarchy with equations"""
    flat_tree = parse_and_flatten_model("SpringSystemExample.mo", "Example.SpringSystem")
    for name in ("spring.x", "spring.f", "damper.v", "damper.f", "damper.c"):
        assert name in flat_tree.symbols, f"Name not flattened: {name}"

    # Verify equations were collected and refs resolved
    assert len(flat_tree.equations) > 0, "No equations collected"


def test_equation_ref_resolution_bouncing_ball():
    """Verify equation ComponentRefs are resolved to flat names"""
    flat_tree = parse_and_flatten_model("BouncingBall.mo", "BouncingBall")

    # BouncingBall has: der(height) = velocity; der(velocity) = -g;
    assert len(flat_tree.equations) >= 2

    # Collect all ComponentRef names from equations
    ref_names = set()
    _collect_component_ref_names(flat_tree.equations, ref_names)

    # All refs should be flat (no children) and match known symbols or builtins
    for name in ref_names:
        assert "." not in name or name in flat_tree.symbols, f"Unresolved hierarchical ref: {name}"
    # Known symbols should appear
    assert "height" in ref_names
    assert "velocity" in ref_names

    # All refs should have no children (fully flattened)
    _assert_no_child_refs(flat_tree.equations)


def test_equation_ref_resolution_spring_system():
    """Verify cross-component equation refs are resolved with prefixes"""
    flat_tree = parse_and_flatten_model("SpringSystemExample.mo", "Example.SpringSystem")

    ref_names = set()
    _collect_component_ref_names(flat_tree.equations, ref_names)

    # SpringSystem equations reference nested symbols: spring.x, damper.v, etc.
    assert "spring.x" in ref_names
    assert "damper.v" in ref_names
    assert "spring.f" in ref_names
    assert "damper.f" in ref_names
    # Spring's own equation f = -k*x should be resolved to spring.f, spring.k, spring.x
    assert "spring.k" in ref_names

    # All resolved refs should exist in flat_class.symbols
    for name in ref_names:
        if name not in ("time",):  # builtins are OK to not be in symbols
            assert name in flat_tree.symbols, f"Ref {name!r} not in flat symbols"

    # All refs should have no children (fully flattened)
    _assert_no_child_refs(flat_tree.equations)


def test_equation_ref_resolution_nested_component():
    """Verify equations from nested components get correct prefix"""
    flat_tree = parse_and_flatten_model("SpringSystemExample.mo", "Example.SpringSystem")

    # Spring's equation is f = -k*x. After flattening under prefix "spring",
    # this should become spring.f = -spring.k * spring.x
    # Find the equation that has spring.k (the spring constant equation)
    spring_eq_found = False
    for eq in flat_tree.equations:
        ref_names = set()
        _collect_component_ref_names([eq], ref_names)
        if "spring.k" in ref_names:
            spring_eq_found = True
            assert "spring.f" in ref_names or "spring.x" in ref_names
    assert spring_eq_found, "Spring's internal equation not found"


def _collect_component_ref_names(nodes, names):
    """Recursively collect all ComponentRef names from a list of AST nodes"""
    for node in nodes:
        if isinstance(node, ast.ComponentRef):
            names.add(node.name)
        if isinstance(node, ast.Node):
            for attr in node.__dict__:
                val = getattr(node, attr)
                if isinstance(val, ast.Node):
                    _collect_component_ref_names([val], names)
                elif isinstance(val, list):
                    _collect_component_ref_names(val, names)
                elif isinstance(val, dict):
                    _collect_component_ref_names(list(val.values()), names)


def _assert_no_child_refs(nodes):
    """Assert all ComponentRefs in the tree have no children (fully flattened)"""
    for node in nodes:
        if isinstance(node, ast.ComponentRef):
            assert (
                len(node.child) == 0
            ), f"ComponentRef {node.name!r} still has children: {node.child}"
        if isinstance(node, ast.Node):
            for attr in node.__dict__:
                val = getattr(node, attr)
                if isinstance(val, ast.Node):
                    _assert_no_child_refs([val])
                elif isinstance(val, list):
                    _assert_no_child_refs(val)
                elif isinstance(val, dict):
                    _assert_no_child_refs(list(val.values()))


def test_flattening_modification_rhs_evaluation():
    """Test for correct scope and evaluation of right-hand-side values"""
    flat_tree = parse_and_flatten_model("ModificationScopeFlatten.mo", "B")
    # Check that the symbol value set by modifications have the right value and scope
    expect = (  # symbol_name, value_type, value, value_parent_name
        ("R", "literal", 3.0, None),  # Literal has no value parent
        ("a.R", "literal", 4.0, "B"),
        ("b.R", "symbol", "R", "B"),  # Reparented to flat class
        ("c.R", "symbol", "R", "B"),
        ("d.R", "symbol", "d.R", "B"),  # Self-ref in LoadError: d.R=d.R; reparented to flat class
        ("d.c", "literal", 84.0, "B"),
        ("e.R", "symbol", "R", "B"),
        ("f.R", "symbol", "R", "B"),
        ("g.R", "symbol", "R", "B"),
        ("h.R", "literal", 42.0, "B"),
        ("i.R", "symbol", "R", "B"),
        ("j.R", "literal", 2.0, "B"),
    )
    for symbol_name, value_type, value, value_parent_name in expect:
        symbol_value = flat_tree.symbols[symbol_name].value
        if value_type == "literal":
            assert symbol_value == value, "Wrong value for symbol: " + symbol_name
        elif value_type == "symbol":
            # Check that we have the correct reference for symbolic values
            assert isinstance(symbol_value, ast.Symbol)
            assert symbol_value.name == value, "Wrong value for symbol: " + symbol_name
            # Check that we have the correct scope for symbolic values
            assert symbol_value.parent_instance.name == value_parent_name, (
                "Wrong value scope for symbol: " + symbol_name
            )
        else:
            raise AssertionError(f"Unexpected value type in test: {value_type}")


def test_flattening_modification_rhs_multiple_instances():
    """References to inherited symbols stay per-instance with multiple instances."""

    flat = parse_and_flatten_model("ModificationScopeFlatten.mo", "M")
    literals = {"a.R": 4.0, "d.c": 84.0, "h.R": 42.0, "j.R": 2.0}
    for instance in ("p", "q"):
        for member in ("b.R", "c.R", "e.R", "f.R", "g.R", "i.R"):
            value = flat.symbols[f"{instance}.{member}"].value
            assert isinstance(value, ast.Symbol), f"{instance}.{member} not symbolic: {value!r}"
            assert value.name == f"{instance}.R", f"Wrong value ref for {instance}.{member}"
        self_ref = flat.symbols[f"{instance}.d.R"].value
        assert isinstance(self_ref, ast.Symbol) and self_ref.name == f"{instance}.d.R"
        for member, expected in literals.items():
            assert flat.symbols[f"{instance}.{member}"].value == expected
    assert flat.symbols["p.R"].value == 5.0
    assert flat.symbols["q.R"].value == 7.0


def test_flattening_modification_rhs_omc_simulation():
    """Verify folded parameter values match OMC 1.22.0 simulation results."""
    flat = parse_and_flatten_model("ModificationScopeFlatten.mo", "B", evaluate_parameters=True)
    expected = {
        "R": 3.0,
        "a.R": 4.0,
        "b.R": 3.0,
        "c.R": 3.0,
        "d.c": 84.0,
        "e.R": 3.0,
        "f.R": 3.0,
        "g.R": 3.0,
        "h.R": 42.0,
        "i.R": 3.0,
        "j.R": 2.0,
    }
    for name, want in expected.items():
        v = flat.symbols[name].value
        assert isinstance(v, ast.Primary), f"{name} not folded: {v!r}"
        assert v.value == want, f"{name}: {v.value} != {want}"
    # d.R remains a symbolic self-reference even with evaluate_parameters=True
    d_R = flat.symbols["d.R"].value
    assert isinstance(d_R, ast.Symbol) and d_R.name == "d.R"


def test_evaluate_parameters_folds_expressions():
    """evaluate_parameters=True folds Expression values, not just direct references,
    regardless of forward/backward declaration order."""
    txt = """
    model M
      parameter Real q = 3*p;
      parameter Real p = 2;
    end M;
    """
    ast_tree = parser.parse(txt)
    flat = tree.flatten_class(ast_tree, "M", evaluate_parameters=True)
    q = flat.symbols["q"].value
    assert isinstance(q, ast.Primary) and q.value == 6


def test_flattening_typed_var_from_package_constant():
    """Flatten a component of a derived type initialized from a package constant"""
    txt = """
        package Package
            type Length = Real;
            constant Real KM_TO_M = 1000.0;
            model Test
                parameter Real distance_km = 5.0;
                Package.Length distance_m = Package.KM_TO_M * distance_km;
            end Test;
        end Package;
    """
    ast_tree = parser.parse(txt)
    flat = tree.flatten_class(ast_tree, "Package.Test")
    assert set(flat.symbols) == {"distance_km", "distance_m"}
    eq = flat.equations[0]
    assert isinstance(eq, ast.Equation)
    assert eq.left.name == "distance_m"
    assert eq.right.operator == "*"
    # Constants are inlined (MLS v3.5 section 5.6.2)
    assert isinstance(eq.right.operands[0], ast.Primary)
    assert eq.right.operands[0].value == 1000.0
    assert eq.right.operands[1].name == "distance_km"


def test_extends_order():
    flat_tree = parse_and_flatten_model("ExtendsOrder.mo", "P.M")

    assert flat_tree.symbols["at.m"].value == 0.0


def test_constant_references():
    instance = parse_and_instantiate_model("ConstantReferences.mo", "b")

    # Since b extends a and a has no symbols, new instantiation stops there
    # Instead we will check for the redeclare being applied correctly
    b_m_mod = instance.extends[0].classes["m"].modification_environment.arguments[0]
    assert b_m_mod.value.name == "m"
    assert b_m_mod.value.component.name == "m2"

    flat_tree = tree.flatten_instance(instance)

    # Constant package references are now folded to their literal values
    assert flat_tree.symbols["y"].value == 2
    assert flat_tree.symbols["z"].value.name == "P0.p"  # Array constant — not folded (subscript)
    # TODO: Uncomment after equation references and constant references are implemented
    # self.assertIn("M2.m.f", flat_tree.symbols)
    # self.assertEqual(flat_tree.symbols["M2.m.f"].value.name, "m.f")
    # self.assertEqual(flat_tree.symbols["M2.m.f"].value.parent.name, "M1")
    # self.assertEqual(flat_tree.symbols["M2.m.f"].value.value, 3.0)


def test_parameter_modification_scope():
    instance = parse_and_instantiate_model("ParameterScope.mo", "ScopeTest")

    p_sym = instance.symbols["p"].type.symbols["Real"]
    p_sym_mod = p_sym.modification_environment.arguments[0]
    assert p_sym_mod.value.component.name == "value"
    assert p_sym_mod.value.modifications[0].value == 1.0
    nc_p_sym = instance.symbols["nc"].type.symbols["p"].type.symbols["Real"]
    nc_p_mod = nc_p_sym.modification_environment.arguments[0]
    assert nc_p_mod.value.modifications[0].name == "p"

    flat_tree = tree.flatten_instance(instance)

    assert flat_tree.symbols["nc.p"].value.name == "p"


def test_extends_modification():
    instance = parse_and_instantiate_model("ExtendsModification.mo", "MainModel")

    e_HQ_H = instance.symbols["e"].type.extends[0].extends[0].symbols["HQ"].type.symbols["H"]
    H_mod = e_HQ_H.type.symbols["Real"].modification_environment.arguments[0].value
    assert H_mod.component.name == "min"
    min_mod = H_mod.modifications[0]
    assert min_mod.name == "H_b"

    flat_tree = tree.flatten_instance(instance)

    assert flat_tree.symbols["e.HQ.H"].min.name == "e.H_b"


def test_extends_modification_expression():
    """Cross-scope modification whose value is an Expression, not a bare ComponentRef.

    LinearExpr has `extends PartialStorage(HQ.H(min = 2 * H_b))`.  At flatten
    time the modification scope is PartialStorage (base class) but the flat-
    naming root is MainModelExpr.  The expression `2 * H_b` refers to H_b from
    LinearExpr; the flattened result on e.HQ.H.min should either be the
    evaluated scalar (2 * -2.0 = -4.0) or an ast.Expression whose inner
    ComponentRef names "e.H_b" relative to MainModelExpr.
    """
    flat_tree = parse_and_flatten_model("ExtendsModification.mo", "MainModelExpr")

    min_val = flat_tree.symbols["e.HQ.H"].min
    if isinstance(min_val, (int, float)):
        # Constant-folding path: -2.0 * 2 = -4.0
        assert min_val == pytest.approx(-4.0)
    else:
        # Symbolic path: the ComponentRef inside the Expression must be flat-named
        assert isinstance(min_val, ast.Expression)
        operand = min_val.operands[1]
        assert isinstance(operand, ast.ComponentRef)
        assert operand.name == "e.H_b"


def test_custom_units():
    instance = parse_and_instantiate_model("CustomUnits.mo", "A")

    dummy = instance.extends[0].symbols["dummy_parameter"].type.extends[0].symbols["Real"]
    dummy_value_mod = dummy.modification_environment.arguments[0]
    assert dummy_value_mod.value.component.name == "unit"
    assert dummy_value_mod.value.modifications[0].value == "m/s"
    dummy_value_mod = dummy.modification_environment.arguments[-1]
    assert dummy_value_mod.value.component.name == "value"
    assert dummy_value_mod.value.modifications[0].value == 10.0

    flat_tree = tree.flatten_instance(instance)

    assert flat_tree.symbols["dummy_parameter"].unit == "m/s"
    assert flat_tree.symbols["dummy_parameter"].value == 10.0


def test_modification_sub_attr_and_value():
    """Combined k(unit="V/A")=1 form sets both the sub-attribute and the value."""
    flat_tree = parse_and_flatten_model("ModificationSubAttrAndValue.mo", "M")
    assert flat_tree.symbols["k"].unit == "V/A"
    assert flat_tree.symbols["k"].value == 1.0

    flat_tree2 = parse_and_flatten_model("ModificationSubAttrAndValue.mo", "Outer")
    assert flat_tree2.symbols["m.k"].unit == "m/s"
    assert flat_tree2.symbols["m.k"].value == 2.0


def test_nested_modification_arg_scope_resolves_param():
    """Nested ClassModification args (k(unit=p_unit)=2) must resolve the inner
    param ref from the instance scope, not the raw parse-time AST class scope.
    """
    flat = parse_and_flatten_model("NestedModificationArgScope.mo", "NestedModificationArgScope")
    assert flat.symbols["m.k"].value == 2.0
    assert isinstance(
        flat.symbols["m.k"].unit, tree.InstanceSymbol
    ), "unit sub-attr must resolve to InstanceSymbol for p_unit, not stay as raw ComponentRef"


def test_flatten_to_tree_bouncing_ball():
    """flatten_to_tree returns ast.Tree with ast.Class/Symbol, not Instance types."""
    ast_tree = parse_model_files("BouncingBall.mo")
    comp_ref = ast.ComponentRef.from_string("BouncingBall")
    result = tree.flatten_to_tree(ast_tree, comp_ref)

    # Result is ast.Tree
    assert isinstance(result, ast.Tree)

    # Model class is ast.Class, not InstanceClass
    model = result.classes["BouncingBall"]
    assert isinstance(model, ast.Class)
    assert not isinstance(model, tree.InstanceClass)

    # All symbols are ast.Symbol, not InstanceSymbol
    for name, sym in model.symbols.items():
        assert isinstance(sym, ast.Symbol), f"{name} is {type(sym)}"
        assert not isinstance(sym, tree.InstanceSymbol), f"{name} is InstanceSymbol"
        # All .type fields are ComponentRef, not InstanceClass
        assert isinstance(sym.type, ast.ComponentRef), f"{name}.type is {type(sym.type)}"

    # Equations are non-empty
    assert len(model.equations) > 0

    # Expected symbols present
    assert "height" in model.symbols
    assert "velocity" in model.symbols


def test_flatten_to_tree_spring_system():
    """flatten_to_tree handles nested components and state annotation."""
    ast_tree = parse_model_files("SpringSystemExample.mo")
    comp_ref = ast.ComponentRef.from_string("Example.SpringSystem")
    result = tree.flatten_to_tree(ast_tree, comp_ref)

    model = result.classes["Example.SpringSystem"]
    assert isinstance(model, ast.Class)
    assert not isinstance(model, tree.InstanceClass)

    # Nested component symbols present
    for name in ("spring.x", "spring.f", "damper.v", "damper.f", "damper.c"):
        assert name in model.symbols, f"Missing nested symbol: {name}"
        sym = model.symbols[name]
        assert isinstance(sym, ast.Symbol)
        assert not isinstance(sym, tree.InstanceSymbol)

    # Equations collected
    assert len(model.equations) > 0


def test_flatten_to_tree_function_pull():
    ast_tree = parse_model_files("FunctionPull.mo")
    class_name = "Level1.Level2.Level3.Function5"
    comp_ref = ast.ComponentRef.from_string(class_name)

    flat_tree = tree.flatten_to_tree(ast_tree, comp_ref)

    # Functions pulled to top-level classes
    assert "Level1.Level2.Level3.f" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.times2" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.square" in flat_tree.classes
    assert "Level1.Level2.Level3.TestPackage.not_called" not in flat_tree.classes

    # Correct types
    assert flat_tree.classes[class_name].type == "model"
    assert flat_tree.classes["Level1.Level2.Level3.f"].type == "function"

    # Input/output prefixes preserved
    func_t2 = flat_tree.classes["Level1.Level2.Level3.TestPackage.times2"]
    assert "input" in func_t2.symbols["x"].prefixes
    assert "output" in func_t2.symbols["y"].prefixes

    # Function call operators are fully-scoped strings
    func_f = flat_tree.classes["Level1.Level2.Level3.f"]
    assert func_f.statements[0].right.operator == "*"
    assert (
        func_f.statements[0].right.operands[0].operator == "Level1.Level2.Level3.TestPackage.times2"
    )


def test_extend_from_self():
    txt = """
    model A
      extends A;
    end A;"""

    ast_tree = parser.parse(txt)

    with pytest.raises(tree.ModelicaSemanticError, match="Cannot extend class 'A' with itself"):
        instance = tree.instantiate(ast_tree, "A")  # noqa: F841

    class_name = "A"
    comp_ref = ast.ComponentRef.from_string(class_name)

    with pytest.raises(tree.ModelicaSemanticError, match="Cannot extend class 'A' with itself"):
        flat_tree = tree.flatten(ast_tree, comp_ref)  # noqa: F841


def test_connect_equations_hq():
    """Test connect equation generation with flow/non-flow connectors."""
    flat = parse_and_flatten_model("ConnectorHQ.mo", "System")

    # All connector sub-variables present
    for name in (
        "a.up.H",
        "a.up.Q",
        "a.down.H",
        "a.down.Q",
        "b.up.H",
        "b.up.Q",
        "b.down.H",
        "b.down.Q",
        "c.up.H",
        "c.up.Q",
        "c.down.H",
        "c.down.Q",
        "qa.down.H",
        "qa.down.Q",
        "p.H",
        "p.Q",
        "hb.up.H",
        "hb.up.Q",
        "zerotest.H",
        "zerotest.Q",
    ):
        assert name in flat.symbols, f"Missing symbol: {name}"

    # No ConnectClauses remain (all expanded)
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"

    # Non-flow equality equations: internal connects (up.H = down.H per Channel)
    eq_strs = _equation_strings(flat.equations)
    assert ("a.up.H", "=", "a.down.H") in eq_strs
    assert ("b.up.H", "=", "b.down.H") in eq_strs
    assert ("c.up.H", "=", "c.down.H") in eq_strs

    # Cross-connect equality equations
    assert ("qa.down.H", "=", "a.up.H") in eq_strs
    assert ("p.H", "=", "c.up.H") in eq_strs
    assert ("a.down.H", "=", "b.up.H") in eq_strs
    assert ("b.down.H", "=", "hb.up.H") in eq_strs

    # Flow sum-to-zero: 3-way junction at b.up (a.down + c.down + b.up)
    has_3way_flow = any(
        _is_flow_sum_equation(eq, {"a.down.Q", "c.down.Q", "b.up.Q"}) for eq in flat.equations
    )
    assert has_3way_flow, "Expected 3-way flow sum-to-zero for a.down.Q + c.down.Q + b.up.Q"

    # Flow sum-to-zero: qa.down connected to a.up
    has_qa_flow = any(_is_flow_sum_equation(eq, {"qa.down.Q", "a.up.Q"}) for eq in flat.equations)
    assert has_qa_flow, "Expected flow sum-to-zero for qa.down.Q + a.up.Q"

    # Disconnected flow variable (zerotest.Q) defaults to 0
    has_zerotest_q = any(_is_zero_equation(eq, "zerotest.Q") for eq in flat.equations)
    assert has_zerotest_q, "Disconnected flow variable zerotest.Q not set to 0"


def test_connect_equations_simple_circuit():
    """Test connect equation generation with nested connectors via extends."""
    flat = parse_and_flatten_model("SimpleCircuit.mo", "SimpleCircuit")

    # Connector sub-variables present (Pin has v and flow i)
    for comp in ("R1", "C", "R2", "L", "AC"):
        for port in ("p", "n"):
            assert f"{comp}.{port}.v" in flat.symbols
            assert f"{comp}.{port}.i" in flat.symbols
    assert "G.p.v" in flat.symbols
    assert "G.p.i" in flat.symbols

    # No ConnectClauses remain
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"

    # Equality equations for non-flow (v) connections
    eq_strs = _equation_strings(flat.equations)
    assert ("AC.p.v", "=", "R1.p.v") in eq_strs
    assert ("R1.n.v", "=", "C.p.v") in eq_strs


def test_connect_equations_channel():
    """Test connect in a simple two-connector model."""
    flat = parse_and_flatten_model("ConnectorHQ.mo", "Channel")

    # Symbols
    assert "up.H" in flat.symbols
    assert "up.Q" in flat.symbols
    assert "down.H" in flat.symbols
    assert "down.Q" in flat.symbols

    # Equality for non-flow
    eq_strs = _equation_strings(flat.equations)
    assert ("up.H", "=", "down.H") in eq_strs

    # Flow sum-to-zero
    has_flow_eq = any(_is_flow_sum_equation(eq, {"up.Q", "down.Q"}) for eq in flat.equations)
    assert has_flow_eq, "Expected flow sum-to-zero for up.Q + down.Q"


def test_connect_equations_param_index():
    """Test that connect with a parameter (non-literal) array index does not crash.

    Modelica allows connect(a[n], b) where n is a parameter.  The connector-equation
    generator must handle ComponentRef indices, not just Primary (literal) ones.
    """
    flat = parse_and_flatten_model("ArrayConnectParam.mo", "ArrayConnectParam")
    # Connector sub-variables exist
    assert "a.v" in flat.symbols
    assert "a.i" in flat.symbols
    assert "b.v" in flat.symbols
    assert "b.i" in flat.symbols
    # No unexpanded ConnectClauses remain
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"


def test_connect_equations_indexed_hierarchical():
    """Test that connect refs keep indices from every segment, not just the last.

    For connect(a[1].p, b[2].p) the generated potential and flow equations must
    retain the component indices 1 and 2 (MLS 9.1).
    """
    flat = parse_and_flatten_model("IndexedConnect.mo", "IndexedConnect")

    # No unexpanded ConnectClauses remain
    for eq in flat.equations:
        assert not isinstance(eq, ast.ConnectClause), f"Unexpanded ConnectClause: {eq!r}"

    def literal_indices(ref):
        return [
            i.value
            for index_array in ref.indices
            for i in index_array
            if isinstance(i, ast.Primary)
        ]

    # Potential (equality) equation keeps each side's component index
    potential = [
        eq
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
        and _ref_name(eq.left) == "a.p.v"
        and _ref_name(eq.right) == "b.p.v"
    ]
    assert len(potential) == 1, "Expected exactly one a.p.v = b.p.v equation"
    assert literal_indices(potential[0].left) == [1]
    assert literal_indices(potential[0].right) == [2]

    # Flow sum-to-zero equation operands keep their indices too
    flow = [eq for eq in flat.equations if _is_flow_sum_equation(eq, {"a.p.i", "b.p.i"})]
    assert len(flow) == 1, "Expected exactly one flow sum equation for a.p.i and b.p.i"
    refs = []
    _collect_component_refs([flow[0].left], refs)
    by_name = {ref.name: ref for ref in refs}
    assert literal_indices(by_name["a.p.i"]) == [1]
    assert literal_indices(by_name["b.p.i"]) == [2]


def test_connect_connector_array_elements():
    """Connect refs to connector array elements have one index group per name part."""
    txt = """
        connector Pin Real v; flow Real i; end Pin;
        connector C Real y; flow Real w; Pin p; end C;
        model M
            C c[2];
        equation
            connect(c[1], c[2]);
        end M;
    """
    flat = tree.flatten_class(parser.parse(txt), "M")

    def index_values(ref):
        return [[i.value if isinstance(i, ast.Primary) else i for i in g] for g in ref.indices]

    equalities = {
        eq.left.name: eq
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert index_values(equalities["c.y"].left) == [[1], [None]]
    assert index_values(equalities["c.y"].right) == [[2], [None]]
    assert index_values(equalities["c.p.v"].left) == [[1], [None], [None]]
    assert index_values(equalities["c.p.v"].right) == [[2], [None], [None]]

    flow = [eq for eq in flat.equations if _is_flow_sum_equation(eq, {"c.w"})]
    assert len(flow) == 1
    refs = []
    _collect_component_refs([flow[0].left], refs)
    assert sorted(index_values(r) for r in refs) == [[[1], [None]], [[2], [None]]]


def test_connect_connector_array_elements_quoted():
    """Quoted names with dots are single name parts in connector array refs (MLS 2.3.1)."""
    txt = """
        connector 'P.in' Real 'v.x'; flow Real i; end 'P.in';
        connector C Real 'y.z'; flow Real w; 'P.in' 'p.q'; end C;
        model M
            C 'c.c'[2];
        equation
            connect('c.c'[1], 'c.c'[2]);
        end M;
    """
    flat = tree.flatten_class(parser.parse(txt), "M")
    equalities = {
        eq.left.name: [
            [i.value if isinstance(i, ast.Primary) else i for i in g] for g in eq.left.indices
        ]
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert equalities["'c.c'.'y.z'"] == [[1], [None]]
    assert equalities["'c.c'.'p.q'.'v.x'"] == [[1], [None], [None]]


def test_connect_inherited_component_flow_sign():
    """Connect refs through inherited components are inside connectors (MLS 9.2).

    A component inherited via extends must classify the same as a locally declared
    one, so its connector's flow term enters the sum with a positive sign while the
    outside connector's term is negated.
    """
    txt = """
    connector C  Real e; flow Real f;  end C;
    model Inner1  C c;  equation  c.e = 1;  end Inner1;
    model Base0  Inner1 s;  end Base0;
    model Base  extends Base0;  C p, q;  equation  connect(s.c, p);  connect(s.c, q);  end Base;
    """
    flat = _flatten_inline(txt, "Base")
    names = {"s.c.f", "p.f", "q.f"}
    flow = [eq for eq in flat.equations if _is_flow_sum_equation(eq, names)]
    assert len(flow) == 1, "Expected exactly one flow sum equation for s.c.f, p.f and q.f"
    positive, negated = _flow_sum_signs(flow[0].left)
    assert positive == {"s.c.f"}
    assert negated == {"p.f", "q.f"}


def test_connect_subconnector_of_outside_connector_flow_sign():
    """Connector elements of outside connectors are outside connectors (MLS 9.1.2).

    A dotted ref whose head is a connector of the class itself (e.g. op.pin where op
    is a hierarchical connector) must classify as outside, so its flow term is negated
    like the bare connector's would be.
    """
    txt = """
    connector Pin  Real v; flow Real i;  end Pin;
    connector Plug  Pin pin;  end Plug;
    model Device  Plug plug;  equation  plug.pin.v = 0;  end Device;
    model M  Plug op;  Device d;  equation  connect(op.pin, d.plug.pin);  end M;
    """
    flat = _flatten_inline(txt, "M")
    flow = [eq for eq in flat.equations if _is_flow_sum_equation(eq, {"op.pin.i", "d.plug.pin.i"})]
    assert len(flow) == 1, "Expected exactly one flow sum equation for op.pin.i and d.plug.pin.i"
    positive, negated = _flow_sum_signs(flow[0].left)
    assert positive == {"d.plug.pin.i"}
    assert negated == {"op.pin.i"}


@pytest.mark.parametrize("record_kind", ["record", "operator record"])
def test_flow_record_variable(record_kind):
    """A flow record's non-parameter elements are flow variables summed to zero (MLS 4.4.2.2)."""
    flat = _flatten_inline(
        f"""
    {record_kind} R
        Real x;
        Real y;
        parameter Real p = 1;
        constant Real k = 2;
    end R;
    connector C
        Real e;
        flow R f;
    end C;
    model M
        C a, b;
    equation
        connect(a, b);
    end M;""",
        "M",
    )
    assert "flow" in flat.symbols["a.f.y"].prefixes
    assert "flow" not in flat.symbols["a.f.p"].prefixes
    assert any(_is_flow_sum_equation(eq, {"a.f.y", "b.f.y"}) for eq in flat.equations)
    refs = set()
    _collect_component_ref_names(flat.equations, refs)
    assert not {"a.f.p", "b.f.p", "a.f.k", "b.f.k"} & refs


def test_connection_sets_of_overlapping_connector_slices():
    """A connector in two connected slices of a nested connector array joins both sets."""
    flat = _flatten_inline(
        """
    connector Pin
        Real v;
        flow Real i;
    end Pin;
    model Sub
        Pin pins[2];
    end Sub;
    model Duo
        Pin c[2];
    end Duo;
    model M
        Sub s[2];
        Duo d, e;
    equation
        connect(d.c, s[1].pins);
        connect(e.c, s.pins[1]);
    end M;""",
        "M",
    )
    members = sorted(
        sorted((ref.name, part_subscripts(ref)) for ref in _sum_operands(eq.left))
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
        and isinstance(eq.left, ast.Expression)
        and eq.left.operator == "+"
    )
    assert members == [
        [("d.c.i", ((), (1,), ())), ("e.c.i", ((), (1,), ())), ("s.pins.i", ((1,), (1,), ()))],
        [("d.c.i", ((), (2,), ())), ("s.pins.i", ((1,), (2,), ()))],
        [("e.c.i", ((), (2,), ())), ("s.pins.i", ((2,), (1,), ()))],
    ]


def test_connection_sets_of_overlapping_connector_slices_quoted():
    """Quoted names with dots are single name parts in connection sets (MLS 2.3.1)."""
    flat = _flatten_inline(
        """
    connector 'P.in'
        Real v;
        flow Real 'i.x';
    end 'P.in';
    model Sub
        'P.in' 'pi.ns'[2];
    end Sub;
    model Duo
        'P.in' 'c.c'[2];
    end Duo;
    model M
        Sub 's.s'[2];
        Duo 'd.d';
    equation
        connect('d.d'.'c.c', 's.s'[1].'pi.ns');
    end M;""",
        "M",
    )
    members = sorted(
        sorted((ref.name, part_subscripts(ref)) for ref in _sum_operands(eq.left))
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
        and isinstance(eq.left, ast.Expression)
        and eq.left.operator == "+"
    )
    assert members == [
        [("'d.d'.'c.c'.'i.x'", ((), (), ())), ("'s.s'.'pi.ns'.'i.x'", ((1,), (), ()))]
    ]


def _sum_operands(expr):
    """Operands of a right-folded binary sum."""
    if isinstance(expr, ast.Expression) and expr.operator == "+":
        return [expr.operands[0], *_sum_operands(expr.operands[1])]
    return [expr]


def _flow_sum_signs(expr):
    """Split a flow sum expression's operand names into (positive, negated) sets."""
    positive = set()
    negated = set()
    for operand in _sum_operands(expr):
        if isinstance(operand, ast.ComponentRef):
            positive.add(operand.name)
        elif isinstance(operand, ast.Expression) and operand.operator == "-":
            negated.update(ref.name for ref in operand.operands)
    return positive, negated


def test_value_ref_names_not_cross_linked():
    """Attribute refs of same-type instances resolve to their own instance's symbols.

    The deferred inherited-ref rewrite matches on parsed-AST full names, which are
    shared by every instance of a type. Already-resolved references must be left
    alone or each instance's ref collapses onto the last-registered instance's symbol.
    """
    txt = """
    model Sub
      parameter Real k = 3.0;
      Real x(start = k);
    end Sub;
    model Top
      Sub a;  Sub b(k = 10.0);
    end Top;
    """
    flat = _flatten_inline(txt, "Top")
    assert flat.symbols["a.x"].start.name == "a.k"
    assert flat.symbols["b.x"].start.name == "b.k"


def test_type_cache_clone_per_instance_refs():
    """Cached type instantiation gives each instance its own member scope chain.

    The symbol type cache clones a fully instantiated type for the 2nd+ instance
    of the same type. A too-shallow clone shares members and modification scopes,
    so from the 3rd instance on, binding refs resolve to the 2nd instance's symbols.
    """
    txt = """
    model Sub
      Real m;
      parameter Real k = 3.0;
      Real n = k;
    end Sub;
    model Top
      Sub a;  Sub b;  Sub c;  Sub d;
    equation
      a.m = 1;  b.m = 2;  c.m = 3;  d.m = 4;
    end Top;
    """
    flat = _flatten_inline(txt, "Top")
    eq_strs = _equation_strings(flat.equations)
    for inst in ("a", "b", "c", "d"):
        assert (f"{inst}.n", "=", f"{inst}.k") in eq_strs


def _equation_strings(equations):
    """Extract (left_name, '=', right_name) tuples from simple equality equations."""
    result = set()
    for eq in equations:
        if isinstance(eq, ast.Equation):
            left = _ref_name(eq.left)
            right = _ref_name(eq.right)
            if left and right:
                result.add((left, "=", right))
    return result


def _ref_name(node):
    """Get the name from a ComponentRef or similar."""
    if isinstance(node, ast.ComponentRef):
        return node.name
    return None


def _is_zero_equation(eq, var_name):
    """Check if equation is var_name = 0."""
    if not isinstance(eq, ast.Equation):
        return False
    if not (isinstance(eq.right, ast.Primary) and eq.right.value == 0):
        return False
    return isinstance(eq.left, ast.ComponentRef) and eq.left.name == var_name


def _is_flow_sum_equation(eq, var_names):
    """Check if equation is a sum-to-zero of the given variable names."""
    if not isinstance(eq, ast.Equation):
        return False
    if not (isinstance(eq.right, ast.Primary) and eq.right.value == 0):
        return False
    refs = set()
    _collect_component_ref_names([eq.left], refs)
    return refs == var_names


def _collect_component_refs(nodes, refs):
    """Recursively collect all ComponentRef nodes from a list of AST nodes"""
    for node in nodes:
        if isinstance(node, ast.ComponentRef):
            refs.append(node)
        if isinstance(node, ast.Node):
            for attr in node.__dict__:
                val = getattr(node, attr)
                if isinstance(val, ast.Node):
                    _collect_component_refs([val], refs)
                elif isinstance(val, list):
                    _collect_component_refs(val, refs)
                elif isinstance(val, dict):
                    _collect_component_refs(list(val.values()), refs)


def _flatten_inline(txt, model_name):
    """Parse inline Modelica, instantiate, and flatten. Returns the flat InstanceClass."""
    ast_tree = parser.parse(txt)
    pickled_before = pickle.dumps(ast_tree)
    instance = tree.instantiate(ast_tree, model_name)
    flat = tree.flatten_instance(instance)
    pickled_after = pickle.dumps(ast_tree)
    assert pickled_before == pickled_after, "AST was modified during instantiation/flattening"
    return flat


def test_expression_evaluator_via_modifications_binary():
    """_resolve_modifications evaluates a binary literal expression and sets symbol value."""
    flat = _flatten_inline(
        """
    model M
        constant Real x = 3.0 * 4.0;
    end M;""",
        "M",
    )
    assert flat.symbols["x"].value == 12.0


def test_expression_evaluator_via_modifications_unary():
    """_resolve_modifications evaluates a unary literal expression and sets symbol value."""
    flat = _flatten_inline(
        """
    model M
        constant Real x = -5.0;
    end M;""",
        "M",
    )
    assert flat.symbols["x"].value == -5.0


def test_expression_evaluator_via_modifications_componentref():
    """Constant expressions referencing other constants are now fully folded.

    'n' is a constant whose value is resolved via its type's modification_environment
    even at modification time, so n * 2.0 folds to 6.0.
    """
    flat = _flatten_inline(
        """
    model M
        constant Real n = 3.0;
        constant Real x = n * 2.0;
    end M;""",
        "M",
    )
    assert flat.symbols["x"].value == 6.0


def test_expression_evaluator_via_modifications_error_kept():
    """_resolve_modifications swallows evaluation errors and keeps the expression as-is.

    Division by zero raises ZeroDivisionError → ModelicaSemanticError inside
    _resolve_expression, which _resolve_modifications catches and ignores.
    The symbol value should remain as ast.Expression.
    """
    flat = _flatten_inline(
        """
    model M
        constant Real x = 1.0 / 0.0;
    end M;""",
        "M",
    )
    assert isinstance(flat.symbols["x"].value, ast.Expression)


def test_expression_evaluator_via_dimensions_literal():
    """_resolve_dimensions evaluates a pure-literal expression dimension."""
    flat = _flatten_inline(
        """
    model M
        Real x[2 + 1];
    end M;""",
        "M",
    )
    dims = flat.symbols["x"].dimensions
    assert len(dims) == 1
    assert isinstance(dims[0][0], ast.Primary)
    assert dims[0][0].value == 3


def test_expression_evaluator_via_dimensions_componentref():
    """_resolve_dimensions resolves a ComponentRef operand then evaluates.

    Unlike _resolve_modifications, _resolve_dimensions processes dimensions after
    symbols are instantiated, so parameter values are available.
    """
    flat = _flatten_inline(
        """
    model M
        parameter Integer n = 3;
        Real x[n + 1];
    end M;""",
        "M",
    )
    dims = flat.symbols["x"].dimensions
    assert len(dims) == 1
    assert isinstance(dims[0][0], ast.Primary)
    assert dims[0][0].value == 4


def test_generate_value_equations_variable():
    """Value modification on a plain variable becomes an equation (MLS 5.6.2 step 1.4)."""
    flat = _flatten_inline(
        """
    model M
        Real x = 3.0;
    end M;""",
        "M",
    )
    # Symbol value cleared to sentinel
    assert isinstance(flat.symbols["x"].value, ast.Primary)
    assert flat.symbols["x"].value.value is None
    # Equation x = 3.0 emitted
    eq_map = {
        eq.left.name: eq.right
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "x" in eq_map, "Expected value equation for x"
    assert isinstance(eq_map["x"], ast.Primary) and eq_map["x"].value == 3.0


def test_generate_value_equations_parameter_retained():
    """Parameter value stays on the symbol — no equation emitted (MLS 5.6.2 step 1.4)."""
    flat = _flatten_inline(
        """
    model M
        parameter Real p = 1.0;
    end M;""",
        "M",
    )
    assert flat.symbols["p"].value == 1.0
    eq_names = {
        eq.left.name
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "p" not in eq_names, "Parameter should not get a value equation"


def test_generate_value_equations_constant_retained():
    """Constant value stays on the symbol — no equation emitted."""
    flat = _flatten_inline(
        """
    model M
        constant Real c = 2.0;
    end M;""",
        "M",
    )
    assert flat.symbols["c"].value == 2.0
    eq_names = {
        eq.left.name
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "c" not in eq_names, "Constant should not get a value equation"


def test_generate_value_equations_nested_component():
    """Value equation for a nested component uses the flat symbol name as LHS."""
    flat = _flatten_inline(
        """
    model Inner
        Real y = 2.0;
    end Inner;
    model Outer
        Inner sub;
    end Outer;""",
        "Outer",
    )
    eq_map = {
        eq.left.name: eq.right
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "sub.y" in eq_map, "Expected value equation for sub.y"
    assert isinstance(eq_map["sub.y"], ast.Primary) and eq_map["sub.y"].value == 2.0


def test_generate_value_equations_ref_rhs_flattened():
    """Value equation RHS ComponentRef is resolved to flat name."""
    flat = _flatten_inline(
        """
    model Inner
        Real a = 1.0;
        Real b = a;
    end Inner;
    model Outer
        Inner sub;
    end Outer;""",
        "Outer",
    )
    eq_map = {
        eq.left.name: eq.right
        for eq in flat.equations
        if isinstance(eq, ast.Equation) and isinstance(eq.left, ast.ComponentRef)
    }
    assert "sub.b" in eq_map, "Expected value equation for sub.b"
    rhs = eq_map["sub.b"]
    # RHS must be a ComponentRef with the flat name (sub.a), not the source-scope name (a)
    assert isinstance(rhs, ast.ComponentRef), f"Expected ComponentRef, got {rhs!r}"
    assert rhs.name == "sub.a", f"Expected flat ref 'sub.a', got {rhs.name!r}"


def test_generate_value_equations_not_skipped_when_explicit_equation_exists():
    """An inherited modification value equation coexists with an explicit equation for it.

    `extends SubTree(t = 2)` overrides SubTree's declaration equation (MLS "Declaration
    Equations"), giving `t = 2`. Modelica equations are simultaneous (MLS 8.1/4.4): an
    equation-section equation does not override a declaration/modification equation, it
    is just another equation of the flat system. So both `t = 2` and Tree's own explicit
    equation must be emitted, even though the resulting system is over-determined.
    """
    flat = _flatten_inline(
        """
    model SubTree
        Integer t = 1;
    end SubTree;
    model Tree
        extends SubTree(t = 2);
    equation
        t = 3;
    end Tree;""",
        "Tree",
    )
    t_eqs = [
        eq
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
        and (
            (isinstance(eq.left, ast.ComponentRef) and eq.left.name == "t")
            or (isinstance(eq.right, ast.ComponentRef) and eq.right.name == "t")
        )
    ]
    assert len(t_eqs) == 2, f"Expected both equations for t, got {t_eqs!r}"


def test_builtin_redeclare_replaceable_propagated():
    """replaceable on a builtin-type symbol survives the redeclare → flatten path."""
    flat = _flatten_inline(
        """
    model Base
        replaceable Real x = 0.0, y = 1.0;
    end Base;
    model Derived
        extends Base(replaceable Integer x = 3, redeclare Integer y = 4);
    end Derived;""",
        "Derived",
    )
    assert flat.symbols["x"].type.name == "Integer"
    assert flat.symbols["x"].replaceable is True
    assert flat.symbols["y"].type.name == "Integer"
    assert flat.symbols["y"].replaceable is False


def test_builtin_redeclare_replaceable_nested_component():
    """replaceable propagates for a builtin-type component inside a nested instance."""
    flat = _flatten_inline(
        """
    model Base
        replaceable Real x = 0.0;
    end Base;
    model Derived
        extends Base(replaceable Integer x = 3);
    end Derived;
    model Outer
        Derived d;
    end Outer;""",
        "Outer",
    )
    assert flat.symbols["d.x"].type.name == "Integer"
    assert flat.symbols["d.x"].replaceable is True


def test_builtin_alias_final_inner_outer_propagated():
    """prefixes declared on a type-alias component reach the flattened builtin symbol."""
    flat = _flatten_inline(
        """
    model M
        type MyReal = Real;
        MyReal a;
        final MyReal x;
        inner MyReal y;
        outer MyReal z;
    end M;""",
        "M",
    )
    assert flat.symbols["a"].type.name == "Real"
    assert flat.symbols["a"].final is False
    assert flat.symbols["a"].inner is False
    assert flat.symbols["a"].outer is False
    assert flat.symbols["x"].final is True
    assert flat.symbols["y"].inner is True
    assert flat.symbols["z"].outer is True


def test_parameter_record_elements_inherit_variability():
    """Elements of a parameter record become parameters; the most restrictive
    variability wins, so a constant element stays constant (MLS 4.4.4.1)."""
    flat = _flatten_inline(
        """
    record R
        Real x = 1;
        constant Real c = 2;
        discrete Real d;
    end R;
    model M
        parameter R r;
    end M;""",
        "M",
    )
    assert flat.symbols["r.x"].prefixes == ["parameter"]
    assert flat.symbols["r.x"].value == 1
    assert flat.symbols["r.c"].prefixes == ["constant"]
    assert flat.symbols["r.d"].prefixes == ["parameter"]
    # The binding stays a parameter binding, not an ordinary equation
    assert flat.equations == []


def test_constant_in_modification_scope():
    """Constant used as modification value in its declaring class resolves across extends.

    PartialFriction declares 'constant Integer Backward = -1' and uses it in
    'mode(final min = Backward)'.  BearingFriction extends PartialFriction.
    Flattening GearType1 (which has a BearingFriction component) must resolve
    Backward from the PartialFriction extends scope.
    """
    flat = parse_and_flatten_model("ConstantInModificationScope.mo", "GearType1")
    assert "bearingFriction.Backward" in flat.symbols
    assert flat.symbols["bearingFriction.Backward"].value == -1
    # mode.min must resolve to the Backward symbol (not stay as a raw ComponentRef)
    assert flat.symbols["bearingFriction.mode"].min is not None


def test_composite_lookup_via_extends():
    """Composite reference (component.attr) resolves attr through extends-of-extends.

    clutch.tau: 'tau' is not directly in Clutch — it lives in PartialCompliant,
    which is extended by PartialCompliantWithRelativeStates, which Clutch extends.
    The lookup must traverse the full extends chain to find tau.
    """
    flat = parse_and_flatten_model("CompositeLookupViaExtends.mo", "CompositeLookupViaExtends")
    assert "clutch.tau" in flat.symbols
    assert "tau_copy" in flat.symbols


def test_inherited_connector_connect_via_extends():
    """Connect of connectors inherited via extends resolves (MLS 9.1.3)."""
    ast_tree = parse_model_files("InheritedConnectorConnect.mo")
    flat = tree.flatten(ast_tree, ast.ComponentRef.from_string("P.System"))
    symbols = flat.classes["P.System"].symbols
    assert "m.flange_a.s" in symbols
    assert "m.flange_b.s" in symbols


def test_expandable_connector_bus_connect():
    """Whole-bus connect() of expandable connectors resolves (MLS 9.1.3)."""
    ast_tree = parse_model_files("ExpandableConnectorBus.mo")
    flat = tree.flatten(ast_tree, ast.ComponentRef.from_string("P.System"))
    ref_names = set()
    _collect_component_ref_names(flat.classes["P.System"].equations, ref_names)
    assert "s.bus.speed" in ref_names
    assert "bus.speed" in ref_names


def test_connect_memberless_connectors_skipped():
    """Connects of connectors without members give no equations, elementary ones do."""
    flat = _flatten_inline(
        """
    connector E
    end E;
    expandable connector Bus
    end Bus;
    connector RealInput = input Real;
    model M
        E e1, e2;
        Bus b1, b2;
        RealInput u1, u2;
    equation
        connect(e1, e2);
        connect(b1, b2);
        connect(u1, u2);
    end M;""",
        "M",
    )
    eqs = [(str(eq.left.name), str(eq.right.name)) for eq in flat.equations]
    assert eqs == [("u1", "u2")]


@pytest.mark.parametrize(
    "connect", ["connect(s.y, bus.sig)", "connect(bus.sig, s.y)"], ids=["right", "left"]
)
def test_connect_undeclared_expandable_member_raises(connect):
    """Connecting an undeclared member of an expandable connector is not supported (MLS 9.1.3)."""
    with pytest.raises(NotImplementedError, match="undeclared member sig"):
        _flatten_inline(
            f"""
        connector RealOutput = output Real;
        expandable connector Bus
        end Bus;
        model Src
            RealOutput y;
        end Src;
        model M
            Bus bus;
            Src s;
        equation
            {connect};
        end M;""",
            "M",
        )


def test_connect_unknown_component_raises():
    """A connect naming an unknown component raises."""
    with pytest.raises(tree.NameLookupError, match="s.z"):
        _flatten_inline(
            """
        connector RealOutput = output Real;
        model Src
            RealOutput y;
        end Src;
        model M
            Src s;
            RealOutput u;
        equation
            connect(s.z, u);
        end M;""",
            "M",
        )


def test_connect_ref_member_of_builtin_component_raises():
    """A connect ref to a member of a builtin-typed component raises."""
    with pytest.raises(tree.NameLookupError, match=r"Connect ref s\.y\.z not found in M"):
        _flatten_inline(
            """
        connector RealOutput = output Real;
        model Src
            RealOutput y;
        end Src;
        model M
            Src s;
            RealOutput u;
        equation
            connect(s.y.z, u);
        end M;""",
            "M",
        )


_NESTED_CONNECT = """
    connector Pin
        Real v;
        flow Real i;
    end Pin;
    connector Plug
        Pin pin;
    end Plug;
    model Part
        Pin p;
        Plug plug;
        Real y;
    end Part;
    model Sub
        Part q;
    end Sub;
"""


@pytest.mark.parametrize(
    "connect, bad",
    [
        ("connect(p, s.q.p)", "q"),
        ("connect(p.v, x)", "v"),
        ("connect(x, a.y)", "x"),
        ("connect(p, a.y)", "y"),
    ],
    ids=["component_of_component", "connector_element", "local_plain", "component_plain"],
)
def test_connect_ref_non_connector_raises(connect, bad):
    """A connect ref naming a non-connector is rejected (MLS 9.3)."""
    with pytest.raises(
        tree.ModelicaSemanticError, match=rf"Connect ref .* in M names non-connector {bad}:"
    ):
        _flatten_inline(
            _NESTED_CONNECT
            + f"""
        model M
            Sub s;
            Part a;
            Pin p;
            Real x;
        equation
            {connect};
        end M;""",
            "M",
        )


def test_connect_ref_declared_expandable_member():
    """A declared non-connector member of an expandable connector can be connected."""
    flat = _flatten_inline(
        """
    connector RealOutput = output Real;
    expandable connector Bus
        Real sig;
    end Bus;
    model Src
        RealOutput y;
    end Src;
    model M
        Bus bus;
        Src s;
    equation
        connect(s.y, bus.sig);
    end M;""",
        "M",
    )
    eqs = {
        f"{eq.left.name} = {eq.right.name}"
        for eq in flat.equations
        if isinstance(eq.left, ast.ComponentRef) and isinstance(eq.right, ast.ComponentRef)
    }
    assert "s.y = bus.sig" in eqs


def test_connect_ref_nested_connector_of_component():
    """A connector nested in a connector of a component can be connected."""
    flat = _flatten_inline(
        _NESTED_CONNECT
        + """
    model M
        Part a;
        Pin p;
    equation
        connect(p, a.plug.pin);
    end M;""",
        "M",
    )
    eqs = {
        f"{eq.left.name} = {eq.right.name}"
        for eq in flat.equations
        if isinstance(eq.left, ast.ComponentRef) and isinstance(eq.right, ast.ComponentRef)
    }
    assert "p.v = a.plug.pin.v" in eqs


@pytest.mark.parametrize(
    "block, error, match",
    [
        (
            "for i in 1:2 loop connect(x[i], y[i]); end for;",
            tree.ModelicaSemanticError,
            "names non-connector x",
        ),
        ("if b then connect(c, nosuch); end if;", tree.NameLookupError, "nosuch not found"),
    ],
    ids=["for_non_connector", "if_unknown"],
)
def test_connect_ref_checked_in_nested_connect(block, error, match):
    """Connect refs inside for- and if-equations are checked like top-level ones."""
    with pytest.raises(error, match=match):
        _flatten_inline(
            f"""
        connector C = Real;
        model M
            parameter Boolean b = true;
            Real x[2], y[2];
            C c;
        equation
            {block}
        end M;""",
            "M",
        )


def test_multiple_extends_array_dim():
    """Array dimension from a second unnamed extends resolves in the correct scope.

    When a class has multiple extends clauses, each is an unnamed instance (name='').
    The dimension parameter of the second extends must not be confused with the
    first extends instance due to the shared empty key in parent_instance.classes.
    """
    flat = parse_and_flatten_model("MultipleExtendsArrayDim.mo", "P.Both")

    assert "arr" in flat.symbols
    (dim,) = flat.symbols["arr"].dimensions[0]
    assert isinstance(dim, ast.Primary) and dim.value == 2


def test_element_inherited_twice_keeps_prefixes_and_dims():
    """An element inherited through two extends paths keeps its prefixes and dimensions."""
    flat = _flatten_inline(
        """
    type MassFlowRate = Real;
    connector Port
        flow MassFlowRate m_flow;
        MassFlowRate v[3];
    end Port;
    model Two
        Port ports[2];
        parameter MassFlowRate q[2] = {1, 2};
    end Two;
    model A extends Two; end A;
    model B extends Two; end B;
    model Pipe extends A; extends B; end Pipe;
    model M Pipe p; end M;""",
        "M",
    )

    def dims(name):
        return [[i.value for i in d] for d in flat.symbols[name].dimensions]

    assert flat.symbols["p.ports.m_flow"].prefixes == ["flow"]
    assert flat.symbols["p.q"].prefixes == ["parameter"]
    assert dims("p.ports.m_flow") == [[None], [2], [None]]
    assert dims("p.ports.v") == [[None], [2], [3]]
    assert dims("p.q") == [[None], [2]]


def test_components_inherited_thrice_get_dims_once():
    """Sibling components inherited through three extends paths get each enclosing dim once."""
    flat = _flatten_inline(
        """
    type E = enumeration(a, b);
    connector Port
        flow Real m_flow;
        E e;
    end Port;
    model Two
        Port a;
        Port b[2];
    end Two;
    model A extends Two; end A;
    model B extends Two; end B;
    model C extends Two; end C;
    model Pipe extends A; extends B; extends C; end Pipe;
    model M Pipe p[3]; Pipe s; end M;""",
        "M",
    )

    def dims(name):
        return [[i.value for i in d] for d in flat.symbols[name].dimensions]

    assert dims("p.a.m_flow") == [[3], [None], [None]]
    assert dims("p.a.e") == [[3], [None], [None]]
    assert dims("p.b.m_flow") == [[3], [2], [None]]
    assert dims("p.b.e") == [[3], [2], [None]]
    assert dims("s.a.m_flow") == [[None], [None], [None]]
    assert dims("s.b.e") == [[None], [2], [None]]
    assert flat.symbols["p.a.m_flow"].prefixes == ["flow"]
    assert flat.symbols["p.b.m_flow"].prefixes == ["flow"]
    assert flat.symbols["s.b.m_flow"].prefixes == ["flow"]


def test_redeclare_inherits_modification():
    """Redeclared replaceable whose subtype extends the original must accept
    the original modifier (e.g. 'final m=m').

    Bug: when _instantiate_class's early-return path synced instantiation_state
    onto a stub InstanceClass (no symbols, no extends), that stub was later used
    as 'from_class' for a new instantiation with modifications.  Because the stub
    had empty symbols, _check_modification_targets raised 'Trying to modify symbol
    m' even though m is a valid direct symbol of PartialPort.
    """
    flat = parse_and_flatten_model("RedeclareInheritsModification.mo", "P.Example")

    assert "mac.port.m" in flat.symbols
    assert "mac.port.v" in flat.symbols
    assert "mac.port.flag" in flat.symbols


def test_clock_builtin_type():
    """Clock is a predefined opaque type (MLS 16.2) and must be resolvable as a base type.

    connector ClockInput = input Clock triggers 'extends Clock' during instantiation.
    Before the fix, this raised ModelicaSemanticError('Extends name Clock not found').
    """
    ast_tree = ast.Tree()
    assert "Clock" in ast_tree.classes
    assert ast_tree.classes["Clock"].type == "type"

    assert parse_and_flatten_model("ClockBuiltin.mo", "ClockBuiltin.UsesClock") is not None


def test_inherited_equation_refs_resolved():
    """Equations referencing inherited (via extends) symbols flatten before resolution (MLS 5.6.2)."""
    flat = parse_and_flatten_model("InheritedEquationConnector.mo", "P.B")
    ref_names = set()
    _collect_component_ref_names(flat.equations, ref_names)
    assert "flange_a.phi" in ref_names
    _assert_no_child_refs(flat.equations)


def test_encapsulated_import_enclosing_package():
    """Encapsulated function that imports its enclosing package to type its inputs resolves.

    Before the fix, _get_common_parent returned (pkg, "") when the import target was an
    ancestor of the scope; _find_composite_name("", pkg) returned None, so the import
    silently failed and the input type raised NameLookupError.
    """
    flat = parse_and_flatten_model("EncapsulatedImportEnclosingPackage.mo", "UseOrientation")
    assert "R.T[1,1]" in flat.symbols or any(k.startswith("R") for k in flat.symbols)


def test_class_extends_redeclare_record():
    """Flatten a redeclared `class extends` record without infinite recursion (MLS 7.3.2)."""
    flat = parse_and_flatten_model("ClassExtendsRedeclare.mo", "P.M")
    assert "s.d" in flat.symbols
    assert "s.T" in flat.symbols


def test_inherited_type_in_enclosing_scope():
    """Resolve a record field type inherited via extends into an enclosing package (MLS 5.3)."""
    flat = parse_and_flatten_model("InheritedTypeEnclosingScope.mo", "P.M")
    assert "s.d" in flat.symbols


def test_user_defined_enum_flatten():
    """User-defined enumeration types parse and flatten like builtin StateSelect.

    ``type E = enumeration(one, two, three)`` should produce an enum type whose
    typed variables (``E e``) are treated as simple types in flattening — i.e. the
    literal symbols are *not* flattened into the model as child variables.
    """
    src = """
    model M
      type E = enumeration(one, two, three);
      E e(start = E.one);
    end M;
    """
    ast_tree = parser.parse(src)
    # Enum class parses correctly
    enum_cls = ast_tree.classes["M"].classes["E"]
    assert enum_cls.enumeration is True
    assert list(enum_cls.symbols.keys()) == ["one", "two", "three"]
    assert isinstance(enum_cls.symbols["two"], ast.EnumerationLiteral)
    assert enum_cls.symbols["two"].ordinal == 2

    # Flattening succeeds and treats 'e' as a simple type (no spurious child symbols)
    flat = tree.flatten_class(ast_tree, "M")
    assert "e" in flat.symbols
    # Enum literals must not leak into the flat model as child symbols
    assert not any(name.startswith("e.") for name in flat.symbols)


def test_builtin_enum_literals_are_enumeration_literals():
    """Builtin enum types (StateSelect) use EnumerationLiteral with ordinals."""
    ast_tree = ast.Tree()
    ss = ast_tree.classes["StateSelect"]
    assert ast.is_enumeration(ss)
    assert list(ss.symbols.keys()) == ["never", "avoid", "default", "prefer", "always"]
    for expected_ordinal, (name, sym) in enumerate(ss.symbols.items(), start=1):
        assert isinstance(sym, ast.EnumerationLiteral), f"{name!r} should be EnumerationLiteral"
        assert sym.ordinal == expected_ordinal


def test_replaceable_record_modification():
    """Modifications targeting symbols that only exist in the concrete redeclaration
    of a replaceable record must not raise a false 'symbol does not exist' error.

    Before the fix, _check_modification_targets ran against the abstract (empty) base
    class and rejected modifications that are valid for the concrete redeclared class.
    """
    flat = parse_and_flatten_model("ReplaceableModification.mo", "P.Example")
    assert "state.p" in flat.symbols
    assert "state.T" in flat.symbols


def test_time_in_modification():
    """'time' used as a modification value must not raise NameLookupError.

    'time' is a Modelica built-in variable (MLS §2.7) and must be left as-is
    during modification resolution rather than looked up in the instance tree.
    """
    flat = parse_and_flatten_model("TimeInModification.mo", "TimeInModification")
    assert "wz" in flat.symbols
    assert "x" in flat.symbols


def test_encapsulated_root_name_lookup():
    """Root-level names are not visible inside an encapsulated class (MLS 5.3.1);
    globally-rooted names (MLS 5.3.3) and imports (MLS 13.2.1) still resolve.

    Only predefined types, functions, and operators may be looked up past an
    encapsulated boundary, so P.Units.SI.Position must fail while
    .P.Units.SI.Position and an imported SI.Position succeed.
    """
    for model in ("P.GlobalName", "P.ImportedName"):
        instance = parse_and_instantiate_model("EncapsulatedFullyQualifiedType.mo", model)
        flat = tree.flatten_instance(instance)
        assert "x" in flat.symbols

    with pytest.raises(tree.ModelicaSemanticError):
        parse_and_instantiate_model("EncapsulatedFullyQualifiedType.mo", "P.LeakedRootName")


def test_div_builtin_in_dimension():
    """div() built-in used in a parameter dimension expression must evaluate correctly.

    Before the fix, div was absent from ExpressionEvaluator.binary_operator, so
    'n = div(shift, resolution)' stayed as an unevaluated Expression.  The downstream
    dimension 'buf[n+1]' then tried Python arithmetic on the Expression value and raised
    ModelicaSemanticError('Unable to evaluate expression: ...')
    """
    instance = parse_and_instantiate_model("DivInDimension.mo", "P.Example")
    flat = tree.flatten_instance(instance)
    # buf is a 2-element array: div(2,2)+1 = 2; flattened as b.buf[1] and b.buf[2]
    assert "b.buf[1]" in flat.symbols or "b.buf" in flat.symbols


@pytest.mark.library
@pytest.mark.msl
@pytest.mark.skipif(
    not os.path.isfile(os.path.join(MSL4_DIR, "Modelica", "package.mo")),
    reason="MSL-4.0.x submodule not present",
)
def test_idealgash2o_stale_stub_import():
    """Flatten Modelica.Media.Examples.IdealGasH2O through a stale root stub (MLS 5.3).

    Guards this commit's fix: Media.Common is fully instantiated while the root
    Modelica package is still a partial stub, so the enclosing
    ``import Modelica.Units.SI`` must resolve via the authoritative root instance
    (else ``Type SI.Area of symbol AMIN not found``).  Not minimally reproducible
    — it needs the real MSL Media hierarchy — so this is an ``msl``-marked test,
    deselected from the default fast run.  Run it with ``pytest -m msl``.
    """
    root = parser.modelicapath_to_tree([MSL4_DIR])
    flat = tree.flatten_class(root, "Modelica.Media.Examples.IdealGasH2O")
    assert "state.p" in flat.symbols
    assert "smoothState.T" in flat.symbols


@pytest.mark.xfail(reason="outer components are not yet merged with their inner match (MLS 5.4)")
def test_outer_component_resolves_to_inner():
    """An outer component is an alias for the matching inner declaration (MLS 5.4).

    Flattening must redirect references through the outer component to the
    inner one instead of keeping a separate flattened symbol for the outer.
    """
    flat = _flatten_inline(
        """
    model Comp
        outer Real T;
        Real u;
    equation
        u = T;
    end Comp;
    model M
        inner Real T = 25.0;
        Comp c;
    end M;""",
        "M",
    )
    assert "T" in flat.symbols
    assert "c.T" not in flat.symbols
    eq_map = {eq.left.name: eq.right for eq in flat.equations if hasattr(eq, "left")}
    assert eq_map["c.u"].name == "T"


def test_modification_referencing_outer_same_named_symbol():
    """A modification value naming an outer-scope symbol that shares the nested
    component's own local name resolves to the outer symbol, not itself."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Real theta;
    end Inner;
    model Outer
        parameter Real theta;
        Inner storage(theta = theta);
    end Outer;""",
        "Outer",
    )
    assert flat.symbols["storage.theta"].value.name == "theta"


def test_attribute_expr_prefers_own_member_over_outer_same_named_symbol():
    """A local name in a symbol's attribute expression binds to the component's
    own member, not to a same-named symbol of the enclosing model."""
    ast_tree = parser.parse(
        """
    model Inner
        Real a;
        Real b(start = 2 * a, fixed = false);
    end Inner;
    model Outer
        Real a;
        Inner c;
    end Outer;"""
    )
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("Outer"))
    start = flat_tree.classes["Outer"].symbols["c.b"].start
    assert start.operands[1].name == "c.a"


def test_sibling_modification_referencing_outer_same_named_symbol():
    """An outer-scope ref resolved into a sibling symbol's modification is not
    re-prefixed to the same-named sibling: `storage.b`'s value names the outer
    `theta`, and `storage.theta`'s value expression does too."""
    ast_tree = parser.parse(
        """
    model Inner
        parameter Real theta;
        parameter Real b;
    end Inner;
    model Outer
        parameter Real theta = 0.3;
        Inner storage(theta = 2 * theta, b = theta);
    end Outer;"""
    )
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("Outer"))
    symbols = flat_tree.classes["Outer"].symbols
    assert symbols["storage.b"].value.name == "theta"
    assert symbols["storage.theta"].value.operands[1].name == "theta"


def test_value_equation_keeps_resolved_outer_ref():
    """The value-equation pass (MLS 5.6.2 step 1.4) must not re-prefix an
    already-resolved outer-scope ref in a generated equation's right-hand
    side: `storage.b`'s modification names the outer `theta`, so the emitted
    equation is `storage.b = theta`, not `storage.b = storage.theta`."""
    ast_tree = parser.parse(
        """
    model Inner
        Real theta;
        Real b;
    end Inner;
    model Outer
        Real theta;
        Inner storage(b = theta);
    equation
        theta = 0.3;
        storage.theta = 1.0;
    end Outer;"""
    )
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("Outer"))
    eqs = {
        eq.left.name: getattr(eq.right, "name", getattr(eq.right, "value", None))
        for eq in flat_tree.classes["Outer"].equations
    }
    assert eqs == {"storage.b": "theta", "storage.theta": 1.0, "theta": 0.3}


def test_equation_ref_prefers_own_member_over_outer_same_named_symbol():
    """A bare name in a nested component's equation binds to that component's
    own member, not to a same-named symbol of the enclosing model (MLS 5.3.1)."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
    equation
        x = 1.0;
    end Inner;
    model Outer
        Real x;
        Inner c;
    equation
        x = 2.0;
    end Outer;""",
        "Outer",
    )
    eq_map = {eq.left.name: eq.right.value for eq in flat.equations}
    assert eq_map == {"c.x": 1.0, "x": 2.0}


def test_for_loop_index_not_shadowed_by_same_named_member():
    """A for-loop index wins over a same-named component member inside its own
    body (MLS 5.3.1 step 1, 11.2.2), while a reference to the member outside
    the loop still resolves to the member."""
    flat = _flatten_inline(
        """
    model Inner
        Real x[3];
        Real i;
    equation
        i = 1.0;
        for i in 1:3 loop
            x[i] = i;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    member_eq, for_eq = flat.equations
    assert member_eq.left.name == "c.i"
    inner_eq = for_eq.equations[0]
    assert inner_eq.left.indices[0][0].name == "i"
    assert inner_eq.right.name == "i"


def test_for_loop_index_not_shadowed_by_same_named_member_in_algorithm():
    """Statement-path counterpart of the equation collision test above: an
    algorithm's for-loop index must win over a same-named component member."""
    flat = _flatten_inline(
        """
    model Inner
        Real i;
        Real y[3];
    algorithm
        i := 1.0;
        for i in 1:3 loop
            y[i] := i;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    member_stmt, for_stmt = flat.statements
    assert member_stmt.left[0].name == "c.i"
    inner_stmt = for_stmt.statements[0]
    assert inner_stmt.left[0].indices[0][0].name == "i"
    assert inner_stmt.right.name == "i"


def test_for_loop_index_named_like_type_keeps_composite_lookup():
    """A for-loop index shadows only names written in the loop body (MLS 5.3.1
    step 1), not the internal type-name lookups that resolving a composite
    reference performs: with the index named like `c`'s record type, `Pkg.c.v`
    must still resolve (and inline, as a constant) inside the loop body."""
    flat = _flatten_inline(
        """
    package Pkg
      record R
        constant Real v = 1.5;
      end R;
      constant R c;
    end Pkg;
    model M
      Real z[3];
    equation
      for R in 1:3 loop
        z[R] = Pkg.c.v;
      end for;
    end M;""",
        "M",
    )
    inner_eq = flat.equations[0].equations[0]
    assert inner_eq.left.indices[0][0].name == "R"
    assert inner_eq.right.value == 1.5


def test_if_equation_condition_resolved_to_flat_name():
    """An if-equation's own conditions are ref-resolved like its branches."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
        Real y;
    equation
        x = 2.0;
        if x > 0 then
            y = 1.0;
        else
            y = 0.0;
        end if;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    if_eq = next(eq for eq in flat.equations if isinstance(eq, ast.IfEquation))
    cond = if_eq.conditions[0]
    assert cond.operands[0].name == "c.x"


def test_for_equation_range_bound_resolved_to_flat_name():
    """A for-equation's own range bounds are ref-resolved like its body."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer n = 3;
        Real y[3];
    equation
        for i in 1:n loop
            y[i] = i;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    for_eq = next(eq for eq in flat.equations if isinstance(eq, ast.ForEquation))
    assert for_eq.indices[0].expression.stop.name == "c.n"


def test_nested_connect_refs_get_instance_prefix():
    """A connect clause inside an if-equation body has its connector refs prefixed
    with the enclosing component's instance path, like a top-level connect."""
    flat = _flatten_inline(
        """
    connector C = Real;
    model Inner
        parameter Boolean use = true;
        C a;
        C b;
    equation
        if use then
            connect(a, b);
        end if;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    if_eq = next(eq for eq in flat.equations if isinstance(eq, ast.IfEquation))
    (connect,) = if_eq.blocks[0]
    assert (connect.left.name, connect.right.name) == ("c.a", "c.b")


def test_connect_subscript_function_call_registered():
    """A user function called in a top-level connect subscript is registered as a flat function."""
    flat = _flatten_inline(
        """
    package P
        function f
            input Integer i;
            output Integer o;
        algorithm
            o := i;
        end f;
        connector C = Real;
        model M
            C c[2];
            C d;
        equation
            connect(c[f(1)], d);
        end M;
    end P;""",
        "P.M",
    )
    assert list(flat.functions) == ["P.f"]


def test_function_call_arguments_resolved_to_flat_names():
    """Arguments of an equation-level function call inside a nested component
    resolve to the component's own members, like any other equation operand."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
        Real y;
    equation
        x = 1.0;
        assert(x > 0, "positive");
        when x > 2 then
            reinit(y, x);
        end when;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    assert_call, when_eq = [eq for eq in flat.equations if not isinstance(eq, ast.Equation)]
    assert assert_call.arguments[0].operands[0].name == "c.x"
    (reinit_call,) = when_eq.blocks[0]
    assert [arg.name for arg in reinit_call.arguments] == ["c.y", "c.x"]


def test_later_for_index_range_sees_earlier_index():
    """In `for i in ..., j in 1:i`, the later range binds to the earlier loop
    index, not to a same-named member of the component (MLS 11.2.2)."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer i = 5;
        Real z[3, 3];
    equation
        for i in 1:3, j in 1:i loop
            z[i, j] = 1.0;
        end for;
    end Inner;
    model Outer
        Inner c;
    end Outer;""",
        "Outer",
    )
    for_eq = next(eq for eq in flat.equations if isinstance(eq, ast.ForEquation))
    assert for_eq.indices[1].expression.stop.name == "i"


@pytest.mark.xfail(reason="conditional component declarations are not yet evaluated (MLS 4.4.5)")
def test_conditional_component_removed():
    """A component whose condition is false is removed from the flat model (MLS 4.4.5)."""
    flat = _flatten_inline(
        """
    model M
        parameter Boolean use_x = false;
        Real x if use_x;
        Real y;
    equation
        y = 1.0;
    end M;""",
        "M",
    )
    assert "x" not in flat.symbols
    assert "y" in flat.symbols


def _subscript_str(sub):
    if isinstance(sub, ast.Slice):
        bounds = [sub.start, sub.stop]
        if not (isinstance(sub.step, ast.Primary) and sub.step.value == 1):
            bounds.insert(1, sub.step)
        return ":".join("" if is_whole(b) else _subscript_str(b) for b in bounds)
    return str(sub.value) if isinstance(sub, ast.Primary) else _expr_str(sub)


def _expr_str(node):
    """Compact infix string of a flat expression, whole-dimension subscripts omitted."""
    if isinstance(node, ast.ComponentRef):
        idx = [_subscript_str(i) for g in node.indices for i in g if not is_whole(i)]
        return node.name + (f"[{', '.join(idx)}]" if idx else "")
    if isinstance(node, ast.Primary):
        return repr(node.value)
    if isinstance(node, ast.Array):
        return "{" + ", ".join(_expr_str(v) for v in node.values) + "}"
    if isinstance(node, ast.IfExpression):
        branches = " elseif ".join(
            f"{_expr_str(c)} then {_expr_str(e)}" for c, e in zip(node.conditions, node.expressions)
        )
        return f"if {branches} else {_expr_str(node.expressions[-1])}"
    if isinstance(node, ast.ForArray):
        names = ", ".join(i.name for i in node.indices)
        return f"{{{_expr_str(node.expression)} for {names}}}"
    op = node.operator.name if isinstance(node.operator, ast.ComponentRef) else node.operator
    if op in ("+", "-", "*", "/", "<", ">", "==") and len(node.operands) == 2:
        left, right = node.operands
        return f"({_expr_str(left)} {op} {_expr_str(right)})"
    return f"{op}({', '.join(_expr_str(o) for o in node.operands)})"


def _stream_equations(txt, model_name="M"):
    """Map of each flat equation's left side to its right side, as strings."""
    flat = _flatten_inline(_STREAM_CONNECTOR + txt, model_name)
    eqs = {}
    for eq in flat.equations:
        if isinstance(eq, ast.Equation):
            left = _expr_str(eq.left)
            # Potential variables legitimately repeat, stream variables must not
            assert "h_outflow" not in left or left not in eqs, f"Second equation for {left}"
            eqs[left] = _expr_str(eq.right)
    return eqs


_STREAM_CONNECTOR = """
    connector FluidPort
        Real p;
        flow Real m_flow;
        stream Real h_outflow;
    end FluidPort;
    model Pipe
        FluidPort a, b;
        Real h;
    equation
        a.h_outflow = h;
        b.h_outflow = inStream(a.h_outflow);
    end Pipe;
"""


def _pmax(x):
    return f"max({x}, 1e-15)"


def test_stream_connector_instream():
    """Stream variables of connected outside connectors get the N=0, M=2 equations (MLS 15.2)."""
    eqs = _stream_equations(
        """
    model M
        FluidPort a, b;
        Real h_mix;
    equation
        connect(a, b);
        h_mix = inStream(a.h_outflow);
    end M;"""
    )
    # inStream of an outside connector of the root model has no enclosing set
    assert eqs["h_mix"] == "a.h_outflow"
    assert eqs["a.h_outflow"] == "b.h_outflow"


def test_stream_unconnected_outside_pair_single_equation(caplog):
    """Outside connectors connected only to each other get one equality, not a mirrored pair."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model Sub
        FluidPort a, b;
    equation
        connect(a, b);
    end Sub;
    model M
        Sub s;
    end M;"""
        )
    assert eqs["s.a.h_outflow"] == "s.b.h_outflow"
    assert "s.b.h_outflow" not in eqs
    assert "nothing is connected to them from outside" in caplog.text


def test_stream_outside_pair_connected_from_outside(caplog):
    """Outside connectors connected to each other, one also from outside, get mixing equations."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model Sub
        FluidPort a, b;
    equation
        connect(a, b);
    end Sub;
    model M
        Sub s;
        Pipe q;
    equation
        connect(q.b, s.a);
    end M;"""
        )
    assert eqs["s.a.h_outflow"] == "s.b.h_outflow"
    assert eqs["s.b.h_outflow"] == "q.b.h_outflow"
    assert "nothing is connected" not in caplog.text


def test_stream_outside_pair_connected_in_if_equation(caplog):
    """Outside connectors connected from outside only in an if-equation keep both equations."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model Sub
        FluidPort a, b;
    equation
        connect(a, b);
    end Sub;
    model M
        parameter Boolean use = true;
        Sub s;
        Pipe q, r;
    equation
        if use then
            connect(q.b, s.a);
            connect(s.b, r.a);
        end if;
    end M;"""
        )
    assert eqs["s.a.h_outflow"] == "inStream(s.b.h_outflow)"
    assert eqs["s.b.h_outflow"] == "inStream(s.a.h_outflow)"
    assert "nothing is connected" not in caplog.text


def test_stream_inside_pair():
    """inStream of one of two connected inside connectors is the other's stream (MLS 15.2)."""
    eqs = _stream_equations(
        """
    model M
        Pipe p1, p2;
    equation
        connect(p1.b, p2.a);
    end M;"""
    )
    assert eqs["p1.b.h_outflow"] == "p1.a.h_outflow"
    assert eqs["p2.b.h_outflow"] == "p1.b.h_outflow"


def test_stream_inside_outside_one_to_one():
    """An inside-outside pair passes inStream up a level, the outside stream down (MLS 15.2)."""
    eqs = _stream_equations(
        """
    model Sub
        FluidPort port;
        Pipe p;
    equation
        connect(port, p.a);
    end Sub;
    model M
        Sub s;
        Pipe q;
    equation
        connect(q.b, s.port);
    end M;"""
    )
    assert eqs["s.p.b.h_outflow"] == "q.b.h_outflow"
    assert eqs["s.port.h_outflow"] == "s.p.a.h_outflow"


def test_stream_three_way_mixing():
    """Three connected inside connectors mix by their outgoing flows (MLS 15.2)."""
    eqs = _stream_equations(
        """
    model M
        Pipe p1, p2, p3;
    equation
        connect(p1.b, p2.a);
        connect(p1.b, p3.a);
    end M;"""
    )
    w1, w3 = _pmax("-(p1.b.m_flow)"), _pmax("-(p3.a.m_flow)")
    assert eqs["p2.b.h_outflow"] == (
        f"((({w1} * p1.b.h_outflow) + ({w3} * p3.a.h_outflow)) / ({w1} + {w3}))"
    )


def test_stream_mixing_with_outside_connector():
    """An outside connector enters the mix with inStream, and gets its own mix (MLS 15.2)."""
    eqs = _stream_equations(
        """
    model Sub
        FluidPort port;
        Pipe p1, p2;
    equation
        connect(port, p1.a);
        connect(port, p2.a);
    end Sub;
    model M
        Sub s;
        Pipe q;
    equation
        connect(q.b, s.port);
    end M;"""
    )
    w1, w2 = _pmax("-(s.p1.a.m_flow)"), _pmax("-(s.p2.a.m_flow)")
    wc = _pmax("s.port.m_flow")
    assert eqs["s.p1.b.h_outflow"] == (
        f"((({w2} * s.p2.a.h_outflow) + ({wc} * q.b.h_outflow)) / ({w2} + {wc}))"
    )
    assert eqs["s.port.h_outflow"] == (
        f"((({w1} * s.p1.a.h_outflow) + ({w2} * s.p2.a.h_outflow)) / ({w1} + {w2}))"
    )


_QUOTED_STREAM_CONNECTOR = """
    connector 'Fluid.Port'
        Real p;
        flow Real 'm.flow';
        stream Real 'h.out';
    end 'Fluid.Port';
    model 'Pi.pe'
        'Fluid.Port' 'a.x', b;
        Real h;
    equation
        'a.x'.'h.out' = h;
        b.'h.out' = inStream('a.x'.'h.out');
    end 'Pi.pe';
"""


def test_stream_quoted_names_with_dots():
    """Quoted names with dots are single name parts in stream connectors (MLS 2.3.1, 15.2)."""
    flat = _flatten_inline(
        _QUOTED_STREAM_CONNECTOR
        + """
    model Sub
        'Fluid.Port' 'po.rt';
        'Pi.pe' 'p.1', 'p.2';
    equation
        connect('po.rt', 'p.1'.'a.x');
        connect('po.rt', 'p.2'.'a.x');
    end Sub;
    model M
        Sub 's.s';
        'Pi.pe' q;
    equation
        connect(q.b, 's.s'.'po.rt');
    end M;""",
        "M",
    )
    eqs = {_expr_str(eq.left): _expr_str(eq.right) for eq in flat.equations}
    s = "'s.s'."
    w1, w2 = _pmax(f"-({s}'p.1'.'a.x'.'m.flow')"), _pmax(f"-({s}'p.2'.'a.x'.'m.flow')")
    wc = _pmax(f"{s}'po.rt'.'m.flow'")
    assert eqs[f"{s}'p.1'.b.'h.out'"] == (
        f"((({w2} * {s}'p.2'.'a.x'.'h.out') + ({wc} * q.b.'h.out')) / ({w2} + {wc}))"
    )
    assert eqs[f"{s}'po.rt'.'h.out'"] == (
        f"((({w1} * {s}'p.1'.'a.x'.'h.out') + ({w2} * {s}'p.2'.'a.x'.'h.out')) / ({w1} + {w2}))"
    )


def test_stream_quoted_connector_array_elementwise():
    """inStream on elements of a quoted connector array with dots expands per element."""
    flat = _flatten_inline(
        _QUOTED_STREAM_CONNECTOR
        + """
    model M
        'Pi.pe' 'p.p'[2];
        'Pi.pe' q;
        Real h1;
    equation
        connect(q.b, 'p.p'[1].'a.x');
        h1 = inStream('p.p'[2].'a.x'.'h.out');
    end M;""",
        "M",
    )
    eqs = {_expr_str(eq.left): _expr_str(eq.right) for eq in flat.equations}
    assert eqs["'p.p'.b.'h.out'"] == "{q.b.'h.out', 'p.p'.'a.x'.'h.out'[2]}"
    assert eqs["h1"] == "'p.p'.'a.x'.'h.out'[2]"


def test_stream_actual_stream():
    """actualStream selects inStream for flow into the connector (MLS 15.3)."""
    eqs = _stream_equations(
        """
    model M
        Pipe p1, p2;
        Real h;
    equation
        connect(p1.b, p2.a);
        h = actualStream(p2.a.h_outflow);
    end M;"""
    )
    assert eqs["h"] == "if (p2.a.m_flow > 0) then p1.b.h_outflow else p2.a.h_outflow"


def test_stream_record_variable():
    """A stream record's elements are stream variables mixed by the connector's flow (MLS 4.4.2.2)."""
    txt = """
    record R
        Real x;
        Real y;
    end R;
    connector RPort
        flow Real m_flow;
        stream R r;
    end RPort;
    model P
        RPort c;
    end P;
    model M
        P p1, p2, p3;
        Real x, y;
    equation
        connect(p1.c, p2.c);
        connect(p1.c, p3.c);
        x = inStream(p1.c.r.x);
        y = actualStream(p3.c.r.y);
    end M;"""
    flat = _flatten_inline(txt, "M")
    assert "stream" in flat.symbols["p1.c.r.x"].prefixes
    eqs = _stream_equations(txt)
    w1, w2 = _pmax("-(p1.c.m_flow)"), _pmax("-(p2.c.m_flow)")
    w3 = _pmax("-(p3.c.m_flow)")
    assert eqs["x"] == f"((({w2} * p2.c.r.x) + ({w3} * p3.c.r.x)) / ({w2} + {w3}))"
    mix_y = f"((({w1} * p1.c.r.y) + ({w2} * p2.c.r.y)) / ({w1} + {w2}))"
    assert eqs["y"] == f"if (p3.c.m_flow > 0) then {mix_y} else p3.c.r.y"


def test_stream_unconnected():
    """inStream of an unconnected inside connector is its own stream (MLS 15.2)."""
    eqs = _stream_equations(
        """
    model M
        Pipe p;
    end M;"""
    )
    assert eqs["p.b.h_outflow"] == "p.a.h_outflow"


def test_flatten_class_expand_connect_false():
    """expand_connect=False keeps connect clauses and inStream unexpanded, members present."""
    txt = (
        _STREAM_CONNECTOR
        + """
    model M
        Pipe p1, p2;
    equation
        connect(p1.b, p2.a);
    end M;"""
    )
    flat = tree.flatten_class(parser.parse(txt), "M", expand_connect=False)
    connects = [eq for eq in flat.equations if isinstance(eq, ast.ConnectClause)]
    assert len(connects) == 1
    assert {"p1.b.h_outflow", "p2.a.m_flow"} <= set(flat.symbols)
    rights = [_expr_str(eq.right) for eq in flat.equations if isinstance(eq, ast.Equation)]
    assert "inStream(p2.a.h_outflow)" in rights


def test_stream_connector_array_elements():
    """inStream finds the set of a connector array element by its literal subscript."""
    eqs = _stream_equations(
        """
    model M
        FluidPort c[2];
        Pipe p;
    equation
        connect(c[1], p.a);
    end M;"""
    )
    assert eqs["p.b.h_outflow"] == "c.h_outflow[1]"
    assert eqs["c.h_outflow[1]"] == "p.a.h_outflow"


def test_stream_array_variable():
    """Stream operators on an array stream variable keep its subscript off the set and flow."""
    flat = _flatten_inline(
        """
    connector XPort
        flow Real m_flow;
        stream Real X[2];
    end XPort;
    model XPipe
        XPort a, b;
    equation
        b.X = inStream(a.X);
    end XPipe;
    model M
        XPipe p1, p2, p3, q1, q2;
        Real x1, x2, x3;
    equation
        connect(p1.b, p2.a);
        connect(p1.b, p3.a);
        connect(q1.b, q2.a);
        x1 = inStream(q2.a.X[2]);
        x2 = actualStream(q2.a.X[1]);
        x3 = inStream(p2.a.X[1]);
    end M;""",
        "M",
    )
    eqs = {
        _expr_str(eq.left): _expr_str(eq.right)
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
    }
    assert eqs["q2.b.X"] == "q1.b.X"
    assert eqs["x1"] == "q1.b.X[2]"
    assert eqs["x2"] == "if (q2.a.m_flow > 0) then q1.b.X[1] else q2.a.X[1]"
    w1, w3 = _pmax("-(p1.b.m_flow)"), _pmax("-(p3.a.m_flow)")
    assert eqs["x3"] == f"((({w1} * p1.b.X[1]) + ({w3} * p3.a.X[1])) / ({w1} + {w3}))"


def _for_body_equations(txt, model_name="M"):
    """Equation strings in the bodies of the flat model's for-equations."""
    flat = _flatten_inline(_STREAM_CONNECTOR + txt, model_name)
    return [
        f"{_expr_str(eq.left)} = {_expr_str(eq.right)}"
        for for_eq in flat.equations
        if isinstance(for_eq, ast.ForEquation)
        for eq in for_eq.equations
    ]


def test_stream_connector_array_elementwise():
    """inStream on connector array elements expands per element, unconnected ones to themselves."""
    eqs = _stream_equations(
        """
    model M
        Pipe p[2];
        Pipe q;
        parameter Integer n = 1;
        Real h1, h2;
    equation
        connect(q.b, p[1].a);
        h1 = inStream(p[2].a.h_outflow);
        h2 = inStream(p[n].a.h_outflow);
    end M;"""
    )
    assert eqs["p.b.h_outflow"] == "{q.b.h_outflow, p.a.h_outflow[2]}"
    assert eqs["h1"] == "p.a.h_outflow[2]"
    assert eqs["h2"] == "if (n == 1) then q.b.h_outflow else p.a.h_outflow[2]"


def test_stream_operator_in_symbol_attribute():
    """inStream in a start attribute expands like in an equation, on both flatten paths."""
    txt = (
        _STREAM_CONNECTOR
        + """
    model Mon
        FluidPort a;
        Real y(start = 1 + inStream(a.h_outflow));
    equation
        y = 0;
    end Mon;
    model M
        Pipe p;
        Mon m;
    equation
        connect(p.b, m.a);
    end M;"""
    )
    ast_tree = parser.parse(txt)
    flat = tree.flatten_class(ast_tree, "M")
    assert _expr_str(flat.symbols["m.y"].start) == "(1 + p.b.h_outflow)"
    for _ in range(2):
        # Twice, so a mutated parsed AST would show up in the second run
        flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("M"))
        assert _expr_str(flat_tree.classes["M"].symbols["m.y"].start) == "(1 + p.b.h_outflow)"


def test_stream_connector_array_range():
    """inStream on a range of connector array elements expands to an array of the elements."""
    eqs = _stream_equations(
        """
    model M
        Pipe p[3];
        Pipe q;
        Real h2[2], h3[3];
    equation
        connect(q.b, p[1].a);
        h2 = inStream(p[2:3].a.h_outflow);
        h3 = inStream(p[:].a.h_outflow);
    end M;"""
    )
    assert eqs["h2"] == "{p.a.h_outflow[2], p.a.h_outflow[3]}"
    assert eqs["h3"] == "{q.b.h_outflow, p.a.h_outflow[2], p.a.h_outflow[3]}"


def test_stream_connector_array_range_non_literal_unexpanded(caplog):
    """inStream on a range with a non-literal bound stays unexpanded, with a warning."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model M
        Pipe p[3];
        parameter Integer n = 2;
        Real h[n];
    equation
        h = inStream(p[1:n].a.h_outflow);
    end M;"""
        )
    assert eqs["h"].startswith("inStream(")
    assert "Stream operator on p.a.h_outflow left unexpanded" in caplog.text


def test_stream_actual_stream_for_index():
    """actualStream with a for-loop connector subscript selects the element by the index."""
    body = _for_body_equations(
        """
    model M
        Pipe p[2];
        Pipe q;
        Real h[2];
    equation
        connect(q.b, p[1].a);
        for i in 1:2 loop
            h[i] = actualStream(p[i].a.h_outflow);
        end for;
    end M;"""
    )
    assert body == [
        "h[i] = if (i == 1) then"
        " if (p.a.m_flow[1] > 0) then q.b.h_outflow else p.a.h_outflow[1]"
        " else if (p.a.m_flow[2] > 0) then p.a.h_outflow[2] else p.a.h_outflow[2]"
    ]


def test_stream_connector_array_loop_subscript():
    """Stream operators with a for-loop subscript on the connector array select its connections."""
    body = _for_body_equations(
        """
    model Vessel
        FluidPort ports[2];
        Real hin[2];
        Real H[2];
    equation
        ports.h_outflow = {1.0, 2.0};
        for i in 1:2 loop
            hin[i] = inStream(ports[i].h_outflow);
            H[i] = ports[i].m_flow * actualStream(ports[i].h_outflow);
        end for;
    end Vessel;
    model M
        Vessel v;
        Pipe p1, p2;
    equation
        connect(p1.b, v.ports[1]);
        connect(p2.b, v.ports[2]);
    end M;"""
    )
    assert body == [
        "v.hin[i] = if (i == 1) then p1.b.h_outflow else p2.b.h_outflow",
        "v.H[i] = (v.ports.m_flow[i] * if (i == 1) then"
        " if (v.ports.m_flow[1] > 0) then p1.b.h_outflow else v.ports.h_outflow[1]"
        " else if (v.ports.m_flow[2] > 0) then p2.b.h_outflow else v.ports.h_outflow[2])",
    ]


def test_stream_zero_size_connector_array():
    """A stream operator on an element of a zero-size connector array expands to an empty array."""
    body = _for_body_equations(
        """
    model M
        Pipe p[0];
        Real h[0];
    equation
        for i in 1:0 loop
            h[i] = inStream(p[i].a.h_outflow);
        end for;
    end M;"""
    )
    assert body == ["h[i] = {}"]


@pytest.mark.parametrize(
    "start, stop, step, values",
    [(None, None, 1, [1, 2, 3]), (2, 3, 1, [2, 3]), (3, 1, -1, [3, 2, 1]), (1, 3, 2, [1, 3])],
)
def test_slice_values(start, stop, step, values):
    """Element values of a literal slice of a size-3 dimension, including negative steps."""
    subscript = ast.Slice(
        start=ast.Primary(value=start), stop=ast.Primary(value=stop), step=ast.Primary(value=step)
    )
    assert slice_values(subscript, 3) == values


def test_stream_array_connected_element(caplog):
    """inStream() of an element of a connector array connected as a whole is expanded."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model M
        FluidPort c[2];
        Pipe p[2];
        Real h;
    equation
        connect(c, p.a);
        h = inStream(p[1].a.h_outflow);
    end M;"""
        )
    assert eqs["p.b.h_outflow"] == "{c.h_outflow[1], c.h_outflow[2]}"
    assert eqs["h"] == "c.h_outflow[1]"
    assert eqs["c.h_outflow[2]"] == "p.a.h_outflow[2]"
    assert "left unexpanded" not in caplog.text


def test_stream_array_connected_whole_and_element(caplog):
    """inStream() of a connector in two connected slices mixes the members of both."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model Sub
        FluidPort ports[2];
        Real h1;
    equation
        h1 = inStream(ports[1].h_outflow);
        ports.h_outflow = {1, 2};
    end Sub;
    model M
        Sub s;
        Pipe q[2], r;
        Real hr;
    equation
        connect(q.b, s.ports);
        connect(r.b, s.ports[1]);
        hr = inStream(r.b.h_outflow);
    end M;"""
        )
    q1 = "(max(-(q.b.m_flow[1]), 1e-15) * q.b.h_outflow[1])"
    assert eqs["s.h1"] == (
        f"(({q1} + (max(-(r.b.m_flow), 1e-15) * r.b.h_outflow))"
        " / (max(-(q.b.m_flow[1]), 1e-15) + max(-(r.b.m_flow), 1e-15)))"
    )
    assert eqs["hr"] == (
        f"(({q1} + (max(-(s.ports.m_flow[1]), 1e-15) * s.ports.h_outflow[1]))"
        " / (max(-(q.b.m_flow[1]), 1e-15) + max(-(s.ports.m_flow[1]), 1e-15)))"
    )
    assert "left unexpanded" not in caplog.text


def test_stream_connector_array_slice_connect(caplog):
    """A connect of literal slices pairs the stream connectors element-wise (MLS 9.2, 15.2)."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model Vol
        FluidPort ports[1];
        Real hin;
    equation
        ports[1].h_outflow = 1.0;
        hin = inStream(ports[1].h_outflow);
    end Vol;
    model Str
        FluidPort fluidPort[3];
        Real h[3];
    equation
        fluidPort.h_outflow = {1.0, 2.0, 3.0};
        h = inStream(fluidPort.h_outflow);
    end Str;
    model M
        Vol vol[2];
        Str str;
        Pipe q;
    equation
        connect(vol[1:2].ports[1], str.fluidPort[2:3]);
        connect(q.b, str.fluidPort[1]);
    end M;"""
        )
    assert eqs["vol.hin"] == "{str.fluidPort.h_outflow[2], str.fluidPort.h_outflow[3]}"
    assert eqs["str.h"] == "{q.b.h_outflow, vol.ports.h_outflow[1, 1], vol.ports.h_outflow[2, 1]}"
    assert "left unexpanded" not in caplog.text


def test_stream_connect_in_for_equation_unexpanded():
    """Only stream operators on connectors in for-equation connects stay unexpanded."""
    eqs = _stream_equations(
        """
    model M
        Pipe p[2];
        Pipe q1, q2;
        Real h;
    equation
        connect(q1.b, q2.a);
        for i in 1:1 loop
            connect(p[i].b, p[i + 1].a);
        end for;
        h = inStream(p[1].b.h_outflow);
    end M;"""
    )
    assert eqs["h"] == "inStream(p.b.h_outflow[1])"
    assert eqs["q2.b.h_outflow"] == "q1.b.h_outflow"


def test_stream_connect_in_if_equation_unexpanded():
    """Stream operators on connectors in if-equation connects stay unexpanded."""
    eqs = _stream_equations(
        """
    model M
        parameter Boolean b = true;
        Pipe p1, p2;
        Pipe q1, q2;
    equation
        connect(q1.b, q2.a);
        if b then
            connect(p1.b, p2.a);
        end if;
    end M;"""
    )
    assert eqs["p2.b.h_outflow"] == "inStream(p2.a.h_outflow)"
    assert eqs["q2.b.h_outflow"] == "q1.b.h_outflow"


@pytest.mark.parametrize(
    "flows, found", [("", 0), ("flow Real m1, m2;", 2)], ids=["no_flow", "two_flows"]
)
def test_stream_connector_without_flow(flows, found):
    """A connector with a stream variable must have exactly one flow variable (MLS 15.1)."""
    with pytest.raises(
        tree.ModelicaSemanticError,
        match=f"Connector a1.c with a stream variable must have exactly one flow variable,"
        f" found {found}",
    ):
        _flatten_inline(
            f"""
        connector C
            Real p;
            {flows}
            stream Real h;
        end C;
        model A
            C c;
        end A;
        model M
            A a1, a2;
        equation
            connect(a1.c, a2.c);
        end M;""",
            "M",
        )


def test_stream_unconnected_connector_without_flow():
    """An unconnected connector with a stream variable but no flow variable raises (MLS 15.1)."""
    with pytest.raises(
        tree.ModelicaSemanticError,
        match="Connector a.c with a stream variable must have exactly one flow variable, found 0",
    ):
        _flatten_inline(
            """
        connector C
            Real p;
            stream Real h;
        end C;
        model A
            C c;
        end A;
        model M
            A a;
        end M;""",
            "M",
        )


@pytest.mark.parametrize("flows", ["", "flow Real f = 1.0;"], ids=["no_flow", "with_flow"])
def test_stream_outside_connector(flows):
    """The stream prefix is only allowed in a connector declaration (MLS 15.1)."""
    with pytest.raises(tree.ModelicaSemanticError, match="Stream variable h is not in a connector"):
        _flatten_inline(
            f"""
        model M
            {flows}
            stream Real h = 2.0;
            Real x = inStream(h);
        end M;""",
            "M",
        )


@pytest.mark.parametrize("flows", ["", "flow Real f;"], ids=["no_flow", "with_flow"])
def test_stream_in_model_component(flows):
    """A stream variable in a non-connector component is rejected (MLS 15.1)."""
    with pytest.raises(
        tree.ModelicaSemanticError, match="Stream variable a.h is not in a connector"
    ):
        _flatten_inline(
            f"""
        model A
            {flows}
            stream Real h;
        end A;
        model M
            A a;
        end M;""",
            "M",
        )


@pytest.mark.parametrize("dims", ["", "[3]"], ids=["scalar", "array"])
def test_stream_connector_with_nonscalar_flow(dims):
    """The flow variable of a connector with a stream variable must be a scalar (MLS 15.1)."""
    with pytest.raises(
        tree.ModelicaSemanticError,
        match="Flow variable a.c.m of a connector with a stream variable must be a scalar",
    ):
        _flatten_inline(
            f"""
        connector C
            Real p;
            flow Real m[2];
            stream Real h;
        end C;
        model A
            C c;
        end A;
        model M
            A a{dims};
        end M;""",
            "M",
        )


@pytest.mark.parametrize(
    "flow_type, stream_type, message",
    [
        (
            "Integer",
            "Real",
            "Flow variable c.m of a connector with a stream variable must be a scalar subtype",
        ),
        ("Real", "Integer", "Stream variable c.h must be a subtype of Real"),
    ],
    ids=["flow", "stream"],
)
def test_stream_connector_with_nonreal_variable(flow_type, stream_type, message):
    """Flow and stream variables of a stream connector must be subtypes of Real (MLS 15.1, 4.4.2.2)."""
    with pytest.raises(tree.ModelicaSemanticError, match=message):
        _flatten_inline(
            f"""
        connector C
            Real p;
            flow {flow_type} m;
            stream {stream_type} h;
        end C;
        model M
            C c;
        end M;""",
            "M",
        )


@pytest.mark.parametrize(
    "call, message",
    [
        ("inStream(x)", "Argument x of inStream() is not a stream variable"),
        ("actualStream(p.a.m_flow)", "Argument p.a.m_flow of actualStream() is not a stream"),
        ("inStream(2 * p.a.h_outflow)", "Argument of inStream() must be a component reference"),
        ("inStream()", "inStream() takes exactly one positional argument"),
        ("inStream(p.a.h_outflow, 1)", "inStream() takes exactly one positional argument"),
        ("actualStream(p.a.h_outflow, p.a.h_outflow)", "actualStream() takes exactly one"),
        ("inStream(v=p.a.h_outflow)", "inStream() takes exactly one positional argument"),
    ],
    ids=["not_connector", "flow_variable", "expression", "none", "two", "two_actual", "named"],
)
def test_stream_operator_invalid_argument(call, message):
    """inStream() and actualStream() take one stream variable argument (MLS 15.2, 15.3)."""
    with pytest.raises(tree.ModelicaSemanticError, match=re.escape(message)):
        _stream_equations(
            f"""
    model M
        Pipe p;
        Real x, h;
    equation
        x = 1;
        h = {call};
    end M;"""
        )


def test_stream_operator_argument_not_stream_variable_without_streams():
    """A stream operator in a model without stream variables still raises (MLS 15.2)."""
    with pytest.raises(tree.ModelicaSemanticError, match=re.escape("Argument x of inStream()")):
        _flatten_inline("model M Real x, y; equation x = 1; y = inStream(x); end M;", "M")


def test_stream_partial_subscript_of_matrix_unexpanded(caplog):
    """inStream on a row of a connector matrix stays unexpanded, with a warning."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model M
        Pipe p[2, 2];
        Pipe q;
        Real h[2];
    equation
        connect(q.b, p[1, 1].a);
        h = inStream(p[1].a.h_outflow);
    end M;"""
        )
    assert eqs["h"] == "inStream(p.a.h_outflow[1])"
    assert "Stream operator on p.a.h_outflow left unexpanded" in caplog.text


def test_stream_partial_subscript_in_connect_unexpanded(caplog):
    """inStream on an element of a connector matrix connected by row stays unexpanded."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model Sub
        FluidPort ports[2, 2];
        Real h;
    equation
        h = inStream(ports[1, 1].h_outflow);
        ports.h_outflow = {{1, 2}, {3, 4}};
    end Sub;
    model M
        Sub s;
        Pipe p[2];
    equation
        connect(s.ports[1], p.a);
    end M;"""
        )
    assert eqs["s.h"].startswith("inStream(")
    assert "Stream operator on s.ports.h_outflow left unexpanded" in caplog.text


def test_stream_expression_subscript_of_size_one_array():
    """An expression subscript of a size-one connector array selects the only element."""
    eqs = _stream_equations(
        """
    model M
        Pipe p[1];
        Pipe q;
        parameter Integer n = 1;
        Real h;
    equation
        connect(q.b, p[1].a);
        h = inStream(p[n].a.h_outflow);
    end M;"""
    )
    assert eqs["h"] == "q.b.h_outflow"


def test_stream_connector_connected_to_itself():
    """A connector connected only to itself mixes to its own stream, with no outside equation."""
    eqs = _stream_equations(
        """
    model M
        Pipe p;
        FluidPort c;
    equation
        connect(p.a, p.a);
        connect(c, c);
    end M;"""
    )
    assert eqs["p.b.h_outflow"] == "p.a.h_outflow"
    assert "c.h_outflow" not in eqs


def test_stream_incomplete_set_has_no_outside_equation(caplog):
    """An outside connector in a set with a for-equation connect gets no stream equation."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model M
        FluidPort c;
        Pipe p[2];
    equation
        connect(c, p[1].a);
        for i in 1:1 loop
            connect(p[i].b, p[i + 1].a);
        end for;
    end M;"""
        )
    assert "c.h_outflow" not in eqs
    assert "Stream equation for c.h_outflow not generated" in caplog.text


def test_stream_outside_connector_only_in_if_equation_connect(caplog):
    """An outside connector connected only in an if-equation gets a warning, not an equation.

    Its set as an inside connector one level up is complete (MLS 9.2).
    """
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model Sub
        parameter Boolean use = true;
        FluidPort port;
        Pipe pipe;
    equation
        if use then
            connect(port, pipe.a);
        end if;
    end Sub;
    model M
        Sub sub;
        Pipe src;
    equation
        connect(src.a, sub.port);
    end M;"""
        )
    assert "sub.port.h_outflow" not in eqs
    assert "Stream equation for sub.port.h_outflow not generated" in caplog.text
    assert eqs["src.b.h_outflow"] == "sub.port.h_outflow"
    assert eqs["sub.pipe.b.h_outflow"] == "inStream(sub.pipe.a.h_outflow)"
    assert "Stream operator on sub.pipe.a.h_outflow left unexpanded" in caplog.text
    assert "Stream operator on src.a.h_outflow" not in caplog.text


def test_stream_outside_hierarchical_connector_only_in_if_equation_connect(caplog):
    """A stream sub-connector of an outside connector connected in an if-equation gets a warning."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    connector Bus
        FluidPort f;
    end Bus;
    model BusPipe
        Bus a, b;
    equation
        a.f.h_outflow = 1;
        b.f.h_outflow = inStream(a.f.h_outflow);
    end BusPipe;
    model Sub
        parameter Boolean use = true;
        Bus port;
        FluidPort q;
        BusPipe pipe;
        Pipe r;
    equation
        if use then
            connect(port, pipe.a);
        end if;
        connect(q, r.a);
    end Sub;
    model M
        Sub sub;
        BusPipe src;
        Pipe s;
    equation
        connect(src.b, sub.port);
        connect(s.b, sub.q);
    end M;"""
        )
    assert "sub.port.f.h_outflow" not in eqs
    assert "Stream equation for sub.port.f.h_outflow not generated" in caplog.text
    assert eqs["sub.q.h_outflow"] == "sub.r.a.h_outflow"
    assert "Stream equation for sub.q.h_outflow" not in caplog.text
    assert "Stream equation for src.b.f.h_outflow" not in caplog.text


def test_stream_root_outside_connector_in_if_equation_connect(caplog):
    """A root connector also connected in an if-equation leaves its outside set incomplete."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model M
        parameter Boolean use = true;
        FluidPort port;
        Pipe pipe, r;
    equation
        connect(port, r.a);
        if use then
            connect(port, pipe.a);
        end if;
    end M;"""
        )
    assert eqs["r.b.h_outflow"] == "inStream(r.a.h_outflow)"
    assert "port.h_outflow" not in eqs
    assert "Stream operator on r.a.h_outflow left unexpanded" in caplog.text


def test_stream_outside_array_overlapping_connects(caplog):
    """Overlapping connects of a connector array of the model leave the sets incomplete."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            """
    model M
        FluidPort ports[2];
        Pipe p, r;
        parameter Integer k = 1;
    equation
        connect(ports[k], p.a);
        connect(ports[1], r.a);
    end M;"""
        )
    assert not [left for left in eqs if "ports.h_outflow" in left]
    assert eqs["p.b.h_outflow"] == "inStream(p.a.h_outflow)"
    assert "Stream operator on p.a.h_outflow left unexpanded" in caplog.text
    assert "Stream equation for ports.h_outflow not generated" in caplog.text


_SYMBOLIC_SIZE_PORTS = """
    model Sub
        parameter Integer m = 1;
        parameter Integer n = m + 1;
        FluidPort ports[n];
    end Sub;
"""


def test_stream_array_valued_members_mixing_unexpanded(caplog):
    """A set of 3 or more with a member not split into scalar connectors has no mix."""
    with caplog.at_level(logging.WARNING, logger="pymoca"):
        eqs = _stream_equations(
            _SYMBOLIC_SIZE_PORTS
            + """
    model M
        parameter Integer m = 1;
        parameter Integer n = m + 1;
        Sub s;
        Pipe p[n], q[n];
        Real hp[n];
    equation
        connect(s.ports, p.a);
        connect(s.ports, q.a);
        hp = inStream(p.a.h_outflow);
    end M;"""
        )
    assert eqs["hp"] == "inStream(p.a.h_outflow)"
    assert "Stream operator on p.a.h_outflow left unexpanded" in caplog.text


def test_stream_array_valued_members_pair():
    """A pair of members not split into scalar connectors still expands element-wise."""
    eqs = _stream_equations(
        _SYMBOLIC_SIZE_PORTS
        + """
    model M
        parameter Integer m = 1;
        parameter Integer n = m + 1;
        Sub s;
        Pipe p[n];
        Real hp[n];
    equation
        connect(s.ports, p.a);
        hp = inStream(p.a.h_outflow);
    end M;"""
    )
    assert eqs["hp"] == "s.ports.h_outflow"


def test_stream_operators_nested_in_equations_and_statements():
    """Stream operators expand in equation sides, if-equations, calls, and algorithm statements."""
    flat = _flatten_inline(
        _STREAM_CONNECTOR
        + """
    function f
        input Real u;
        output Real y;
    algorithm
        y := u;
    end f;
    model M
        Pipe p[2];
        Pipe q;
        parameter Boolean b = true;
        Real x(start = 1);
        Real h1, h2[2], h3[2], h4, h5, h6, h7, h8, h9;
    equation
        connect(q.b, p[1].a);
        der(x) = -x;
        inStream(p[2].a.h_outflow) = h7;
        if inStream(p[1].a.h_outflow) > 0 then
            h8 = inStream(p[1].a.h_outflow);
        else
            h8 = 2 * inStream(p[2].a.h_outflow);
        end if;
        h9 = if inStream(p[2].a.h_outflow) > 0 then 1 else 2;
        h6 = noEvent(f(inStream(p[1].a.h_outflow)));
        h1 = if b then inStream(p[1].a.h_outflow) else 0;
        h2 = {inStream(p[1].a.h_outflow), 0};
        h3 = {inStream(p[i].a.h_outflow) for i in 1:2};
        assert(inStream(p[2].a.h_outflow) > -1, "negative");
    algorithm
        h4 := 0;
        for i in 1:2 loop
            h4 := h4 + inStream(p[i].a.h_outflow);
        end for;
        h5 := 0;
        while h5 < inStream(p[1].a.h_outflow) loop
            h5 := h5 + 1;
        end while;
    end M;""",
        "M",
    )
    eqs = {
        _expr_str(eq.left): _expr_str(eq.right)
        for eq in flat.equations
        if isinstance(eq, ast.Equation)
    }
    assert eqs["der(x)"] == "-(x)"
    assert eqs["p.a.h_outflow[2]"] == "h7"
    (if_eq,) = [eq for eq in flat.equations if isinstance(eq, ast.IfEquation)]
    assert [_expr_str(c) for c in if_eq.conditions[:-1]] == ["(q.b.h_outflow > 0)"]
    assert [[_expr_str(eq.right) for eq in block] for block in if_eq.blocks] == [
        ["q.b.h_outflow"],
        ["(2 * p.a.h_outflow[2])"],
    ]
    assert eqs["h9"] == "if (p.a.h_outflow[2] > 0) then 1 else 2"
    assert eqs["h6"] == "noEvent(f(q.b.h_outflow))"
    assert eqs["h1"] == "if b then q.b.h_outflow else 0"
    assert eqs["h2"] == "{q.b.h_outflow, 0}"
    assert eqs["h3"] == "{if (i == 1) then q.b.h_outflow else p.a.h_outflow[2] for i}"
    (assertion,) = [eq for eq in flat.equations if isinstance(eq, ast.Function)]
    assert _expr_str(assertion.arguments[0]) == "(p.a.h_outflow[2] > -(1))"
    for_stmt, while_stmt = flat.statements[1], flat.statements[3]
    assert isinstance(for_stmt, ast.ForStatement)
    assert isinstance(while_stmt, ast.WhileStatement)
    assert _expr_str(for_stmt.statements[0].right) == (
        "(h4 + if (i == 1) then q.b.h_outflow else p.a.h_outflow[2])"
    )
    assert _expr_str(while_stmt.condition) == "(h5 < q.b.h_outflow)"


def test_stream_operators_nested_in_symbol_attributes():
    """Stream operators expand inside expressions, arrays, and array constructors in attributes."""
    flat = _flatten_inline(
        _STREAM_CONNECTOR
        + """
    model M
        Pipe p[2];
        Pipe q;
        Real y1(start = 1 + inStream(p[1].a.h_outflow));
        Real y2[2](start = {inStream(p[1].a.h_outflow), 0});
        Real y3[2](start = {inStream(p[i].a.h_outflow) for i in 1:2});
    equation
        connect(q.b, p[1].a);
        y1 = 0;
        y2 = {0, 0};
        y3 = {0, 0};
    end M;""",
        "M",
    )
    assert _expr_str(flat.symbols["y1"].start) == "(1 + q.b.h_outflow)"
    assert _expr_str(flat.symbols["y2"].start) == "{q.b.h_outflow, 0}"
    assert _expr_str(flat.symbols["y3"].start) == (
        "{if (i == 1) then q.b.h_outflow else p.a.h_outflow[2] for i}"
    )


@pytest.mark.xfail(reason="operator record overload resolution is not yet implemented (MLS 14)")
def test_operator_record_overload():
    """Binary '+' on operator record operands resolves to the '+' operator function (MLS 14.4)."""
    flat = _flatten_inline(
        """
    operator record Complex
        Real re;
        Real im;
        encapsulated operator function '+'
            import Complex;
            input Complex c1;
            input Complex c2;
            output Complex result;
        algorithm
            result := Complex(re=c1.re + c2.re, im=c1.im + c2.im);
        end '+';
    end Complex;
    model M
        Complex a, b, c;
    equation
        c = a + b;
    end M;""",
        "M",
    )
    eq_map = {eq.left.name: eq.right for eq in flat.equations if hasattr(eq, "left")}
    # The builtin '+' must be replaced by a call to the Complex.'+' overload
    assert eq_map["c"].operator != "+"


@pytest.mark.xfail(reason="state machine transitions are not yet processed (MLS 17)")
def test_state_machine_transitions_processed():
    """transition() and initialState() define state machine semantics (MLS 17.1).

    Flattening must consume them into a state machine representation instead of
    leaving them behind as ordinary function-call equations.
    """
    flat = _flatten_inline(
        """
    model M
        inner Integer i(start = 0);
        block State1
            outer output Integer i;
        equation
            i = previous(i) + 2;
        end State1;
        State1 state1;
        block State2
            outer output Integer i;
        equation
            i = previous(i) - 1;
        end State2;
        State2 state2;
    equation
        initialState(state1);
        transition(state1, state2, i > 10, immediate = false);
        transition(state2, state1, i < 1, immediate = false);
    end M;""",
        "M",
    )
    leftover = [
        eq
        for eq in flat.equations
        if isinstance(eq, ast.Function) and eq.name in ("initialState", "transition")
    ]
    assert not leftover


def test_modelica_error_pickle_roundtrip():
    """ModelicaError must pickle and deepcopy for multiprocessing error marshalling."""
    err = tree.ModelicaSemanticError("some message")
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, tree.ModelicaSemanticError)
    assert str(restored) == "some message"
    assert str(copy.deepcopy(err)) == "some message"


def test_alias_type_input_output_prefix_preserved():
    """input/output prefixes on an alias-typed variable reach its flattened
    builtin leaf (MLS 5.6.2 step 1.3)."""
    flat = _flatten_inline(
        """
    model M
        type Flow = Real;
        input Flow u;
        output Flow y;
    equation
        y = u;
    end M;""",
        "M",
    )
    assert "input" in flat.symbols["u"].prefixes
    assert "output" in flat.symbols["y"].prefixes


def test_alias_type_array_dimensions_propagated():
    """Array dims on an alias-typed variable reach its flattened builtin leaf
    (MLS 5.6.2 step 1.3), including n=0, which must give a zero-length array."""
    flat = _flatten_inline(
        """
    model M
        type Flow = Real;
        input Flow u[3];
        parameter Integer n = 0;
        input Flow v[n];
    end M;""",
        "M",
    )
    (dim_u,) = flat.symbols["u"].dimensions
    assert dim_u[0].value == 3
    (dim_v,) = flat.symbols["v"].dimensions
    assert dim_v[0].value == 0


def test_modification_expression_rescopes_array_index():
    """A ComponentRef used as an array index inside an unfoldable modification
    expression is rescoped to its flat name too, not just the ref it indexes
    into (MLS 5.6.2 point B)."""
    flat = _flatten_inline(
        """
    model Inner
        Real x;
    end Inner;
    model Holder
        parameter Integer n = 2;
        Real b[3](min = 0);
        Inner c(x = max(b[1], b[n]));
    end Holder;
    model M
        Holder h;
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "h.c.x"]
    b_1, b_n = eq.right.operands  # max(b[1], b[n])
    assert b_1.name == "h.b"
    assert b_n.name == "h.b"
    (index,) = b_n.indices[0]
    assert index.name == "h.n"


def test_modification_array_literal_resolves_in_modification_scope():
    """Names in an array literal modification value resolve in the scope where
    the modification appears, not in the modified component (MLS 7.2.4)."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer n = 3;
        parameter Real x[3];
        parameter Real p[2];
        Real y[2];
    end Inner;
    model Holder
        parameter Real x[3];
        Inner c(y = {x[1], x[n]}, p = {x[2], n});
        parameter Integer n = 3;
    end Holder;
    model M
        Holder h;
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "h.c.y"]
    x_1, x_n = eq.right.values
    assert x_1.name == "h.x"
    assert x_n.name == "h.x"
    (index,) = x_n.indices[0]
    assert index.name == "h.n"
    x_2, n = flat.symbols["h.c.p"].value.values
    assert x_2.name == "h.x"
    assert n.name == "h.n"


def test_binding_equation_keeps_array_subscript():
    """A declaration binding equation whose value is a subscripted reference
    binds that array element, not the whole array (MLS 5.6.2 step 1.4)."""
    flat = _flatten_inline(
        """
    model Inner
        parameter Integer n = 4;
        Real H[n];
    end Inner;
    model M
        Inner s(n = 4);
        Real y = s.H[s.n];
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "y"]
    assert eq.right.name == "s.H"
    (index,) = eq.right.indices[-1]
    assert index.name == "s.n"


def test_binding_equation_subscript_function_call_discovered():
    """A function called inside a binding equation's subscript is discovered like
    one called in the binding expression itself."""
    flat = _flatten_inline(
        """
    function idx
        input Real u;
        output Integer i;
    algorithm
        i := 1;
    end idx;
    model M
        Real a[2];
        Real y = a[idx(1)];
    equation
        a = {1, 2};
    end M;""",
        "M",
    )
    assert list(flat.functions) == ["idx"]


def test_constant_via_composite_name_lookup_resolves_dimension():
    """A constant reached through a nested package (composite name lookup,
    instantiated by _resolve_name rather than the normal flatten walk) resolves
    its declared value when used as an array dimension, e.g. a fill()/ones()
    size argument."""
    flat = _flatten_inline(
        """
    package Lib
        package Sub
            constant Integer k = 3;
        end Sub;
    end Lib;
    model M
        Real x[Lib.Sub.k];
    end M;""",
        "M",
    )
    (dim,) = flat.symbols["x"].dimensions
    assert dim[0].value == 3


def test_modification_expression_inlines_constant_operand():
    """A constant operand (never itself instantiated as a component) in an
    unfoldable modification expression is inlined as a literal, not just
    renamed like a regular ComponentRef operand (MLS 5.6.2)."""
    flat = _flatten_inline(
        """
    package Constants
        constant Real D2R = 0.017453292519943295;
    end Constants;
    model Inner
        Real x;
    end Inner;
    model Holder
        Real rotation_deg;
        Inner c(x = Constants.D2R * rotation_deg);
    end Holder;
    model M
        Holder h;
    end M;""",
        "M",
    )
    (eq,) = [eq for eq in flat.equations if _ref_name(eq.left) == "h.c.x"]
    d2r, rotation_deg = eq.right.operands
    assert isinstance(d2r, ast.Primary)
    assert d2r.value == 0.017453292519943295
    assert rotation_deg.name == "h.rotation_deg"


def test_constant_resolved_through_type_alias_extends_chain():
    """A constant whose type is an alias one level removed from a builtin
    (e.g. Modelica.Units.SI.Acceleration-style types) has its declared value
    threaded through the alias's own unnamed extends, not just direct-builtin
    typed constants."""
    flat = _flatten_inline(
        """
    package Constants
        type Accel = Real(unit="m/s2");
        constant Accel g_n = 9.80665;
    end Constants;
    model M
        Real y = Constants.g_n * 2;
    end M;""",
        "M",
    )
    (eq,) = flat.equations
    assert isinstance(eq.right, ast.Primary)
    assert eq.right.value == pytest.approx(19.6133)


def test_equation_inlines_constant_never_instantiated():
    """A global library constant referenced directly in an equation body (not
    a modification) is inlined even though it is never itself instantiated as
    a component and so has no flat symbol to rename to (MLS 5.6.2)."""
    flat = _flatten_inline(
        """
    package Constants
        constant Real g_n = 9.80665;
    end Constants;
    model M
        Real theta;
        Real y;
    equation
        y = theta * Constants.g_n;
    end M;""",
        "M",
    )
    (eq,) = flat.equations
    theta, g_n = eq.right.operands
    assert theta.name == "theta"
    assert isinstance(g_n, ast.Primary)
    assert g_n.value == 9.80665


def _subscript(cref):
    """Return the single subscript of a one-dimensional ComponentRef."""
    (index,) = cref.indices[0]
    return index


def test_for_array_in_modification_kept():
    """A constructor in a modification stays one, with its names resolved (MLS 10.4.1)."""
    flat = parse_and_flatten_model("ForArrayModification.mo", "ForArrayModification")

    # min = cat(1, {..}, {max(H_b[i], max(H_b[i + 1], H_b[i + 2])) for i in 1:n - 2}, {..})
    cat = flat.symbols["H"].min
    assert cat.operator.to_tuple() == ("cat",)
    for_array = cat.operands[2]
    assert isinstance(for_array, ast.ForArray)
    assert _ref_names(for_array) == {"max", "H_b", "i", "n"}

    # Literal array neighbors in the same cat() are left untouched.
    assert [_subscript(o).value for o in cat.operands[1].values[0].operands] == [1, 2]


@pytest.mark.parametrize(
    "body",
    ["i", "k * i", "x[i]", "sum(x[i:i + 1])", "if x[i] > 0 then 1 else 0", "{j for j in 1:i}"],
    ids=["iterator", "scalar", "element", "slice", "condition", "nested"],
)
def test_for_array_kept(body):
    """Flattening does not unroll a constructor, whatever its body (MLS 10.4.1)."""
    flat = _flatten_inline(
        f"""
    model M
        parameter Real k = 2;
        parameter Real x[4] = {{1, 2, 3, 4}};
        Real a[3](min = {{{body} for i in 1:3}});
    end M;""",
        "M",
    )
    for_array = flat.symbols["a"].min
    assert isinstance(for_array, ast.ForArray)
    assert _ref_names(for_array) <= {"i", "j", "k", "x", "sum"}


def test_for_array_function_calls_discovered():
    """The functions that a constructor calls are found, so that they are flattened too."""
    ast_tree = parser.parse(
        """
    model M
        function f
            input Real u;
            output Real y;
        algorithm
            y := 2 * u;
        end f;
        parameter Real x[:] = {1, 2, 3};
        parameter Integer n = size(x, 1);
        Real a[3](min = {f(i) for i in 1:n});
    end M;"""
    )
    # Not _flatten_inline: resolving a function call in a modification rewrites the
    # parsed AST, for an array without iterators just as much as for one with.
    flat = tree.flatten_class(ast_tree, "M")
    assert isinstance(flat.symbols["a"].min, ast.ForArray)
    assert "M.f" in flat.functions


@pytest.mark.parametrize("op", ["sum", "product", "min", "max"])
def test_reduction_in_modification_kept(op):
    """A reduction in a modification stays a reduction (MLS 10.3.4.1)."""
    flat = _flatten_inline(
        f"""
    model M
        parameter Real x[3] = {{1, 2, 3}};
        Real y(min = {op}(x[i] for i in 1:3));
    end M;""",
        "M",
    )
    reduction = flat.symbols["y"].min
    assert reduction.operator.to_tuple() == (op,)
    (for_array,) = reduction.operands
    assert isinstance(for_array, ast.ForArray) and for_array.reduction


@pytest.mark.parametrize(
    "outer_declarations",
    ["", "parameter Real lo[2] = {-1, -2}; parameter Integer m = 2;"],
    ids=["no_outer_names", "same_names_outside"],
)
def test_for_array_unknown_range_names_resolved_where_written(outer_declarations):
    """A constructor resolves its names in the class of the modification (MLS 7.2.4)."""
    flat = _flatten_inline(
        f"""
    model A
        parameter Integer n = 2;
        Real x[n];
    end A;
    model B
        A a(n = 2, x(min = {{lo[i] for i in 1:m}}, max = 2 * {{lo[i] for i in 1:m}}));
        parameter Real lo[2] = {{5, 6}};
        parameter Integer m = 2;
    end B;
    model C
        {outer_declarations}
        B b;
    end C;""",
        "C",
    )
    x = flat.symbols["b.a.x"]
    assert isinstance(x.min, ast.ForArray)
    assert _ref_names(x.min) == {"b.lo", "b.m", "i"}
    assert _ref_names(x.max) == {"b.lo", "b.m", "i"}


def _ref_names(node):
    """Return the names of all ComponentRefs under node, including those in subscripts."""
    if isinstance(node, (list, tuple)):
        return {name for n in node for name in _ref_names(n)}
    if not isinstance(node, ast.Node):
        return set()
    names = {node.name} if isinstance(node, ast.ComponentRef) else set()
    return names | _ref_names(list(vars(node).values()))


@pytest.mark.parametrize(
    "declaration, equation, expected",
    [
        ("Real y[3]", "y = {2 * x[i] for i in 1:3}", {"c.x", "c.y", "i"}),
        (
            "parameter Integer n = 3; Real y[n]",
            "y = {x[i] for i in 1:n}",
            {"c.n", "c.x", "c.y", "i"},
        ),
        ("parameter Integer i = 7; Real y[3]", "y = {x[i] for i in 1:3}", {"c.x", "c.y", "i"}),
        ("Real y", "y = sum(x[i] * i for i in 1:3)", {"c.x", "c.y", "i", "sum"}),
        (
            "Real y",
            "y = sum(sum(x[j] * i for j in 1:3) for i in 1:2)",
            {"c.x", "c.y", "i", "j", "sum"},
        ),
    ],
    ids=["constructor", "range_parameter", "iterator_shadows_parameter", "reduction", "nested"],
)
def test_for_array_in_component_equation(declaration, equation, expected):
    """Names in a constructor in a component equation flatten, except the iterator."""
    flat = _flatten_inline(
        f"""
    model M
        model C
            parameter Real x[3];
            {declaration};
        equation
            {equation};
        end C;
        C c;
    end M;""",
        "M",
    )
    assert _ref_names(flat.equations) == expected


def test_for_array_in_nested_and_inherited_equation():
    """A constructor flattens through several levels of nesting and through extends."""
    flat = _flatten_inline(
        """
    model M
        partial model P
            parameter Real x[2];
            Real y[2];
        equation
            y = {x[i] for i in 1:2};
        end P;
        model B
            extends P;
        end B;
        model A
            B b;
        end A;
        A a;
    end M;""",
        "M",
    )
    assert _ref_names(flat.equations) == {"a.b.x", "a.b.y", "i"}


@pytest.mark.parametrize(
    "declarations, expected",
    [
        ("parameter Integer i = 7; Real y[3](min = {2 * x[i] for i in 1:n});", {"c.n", "c.x", "i"}),
        ("Integer i; Real y[3](min = {2 * i for i in 1:n});", {"c.n", "i"}),
        (
            "parameter Integer i = 2; Real y[2](min = {2 * i for i in 1:i + n - 3});",
            {"c.i", "c.n", "i"},
        ),
    ],
    ids=["parameter", "variable", "range_reads_member"],
)
def test_for_array_iterator_shadows_member_in_modification(declarations, expected):
    """An iterator hides a same-named member in a modification, but not in its own range."""
    txt = f"""
    model M
        model C
            parameter Real x[3];
            {declarations}
            parameter Integer n = 3;
        end C;
        C c;
    end M;"""
    flat_tree = tree.flatten(parser.parse(txt), "M")
    assert _ref_names(flat_tree.classes["M"].symbols["c.y"].min) == expected


@pytest.mark.parametrize(
    "declarations",
    [
        "parameter Integer i = 7; Real y[3] = {x[i] for i in 1:n};",
        "Real i; Real y[3] = {1.0 * i for i in 1:n};",
        "parameter Integer i = 7; Real y = sum(x[i] for i in 1:n);",
        "parameter Integer i = 7; parameter Real y[3] = {x[i] for i in 1:n};",
    ],
    ids=["parameter", "variable", "reduction", "parameter_declaration"],
)
def test_for_array_iterator_shadows_member_in_declaration_equation(declarations):
    """An iterator hides a same-named member in a declaration equation (MLS 10.4.1)."""
    flat = _flatten_inline(
        f"""
    model M
        model C
            parameter Real x[3];
            {declarations}
            parameter Integer n = 3;
        end C;
        C c;
    end M;""",
        "M",
    )
    names = _ref_names([flat.equations, flat.symbols["c.y"].value])
    assert "i" in names
    assert "c.i" not in names


@pytest.mark.parametrize(
    "start, step, stop, expected",
    [
        (1, 2, 5, [1, 3, 5]),
        (1, 2, 4, [1, 3]),
        (3, -1, 1, [3, 2, 1]),
        (1, 1, 0, []),
        (1, -1, 2, []),
        # (0.3 - 0.0) / 0.1 is just below 3
        (0.0, 0.1, 0.3, [0.0, 0.1, 0.2]),
        (0.0, 1.0, 1.0 - 2**-41, [0.0]),
        (1e-308, 1e308, 0.0, []),
        (1e308, 1e-308, 0.0, []),
    ],
)
def test_range_values(start, step, stop, expected):
    """The elements of start:step:stop are those of MLS 3.7, 10.4.3, without a tolerance."""
    assert tree.range_values(start, step, stop) == expected


def test_range_values_zero_step():
    with pytest.raises(tree.ModelicaSemanticError, match="step must not be zero"):
        tree.range_values(1, 0, 3)


def test_tree_walker_extends_cycle():
    """The walker skips the extends clause's back-reference to its enclosing class."""

    class Collector(tree.TreeListener):
        def __init__(self):
            super().__init__()
            self.extends = []

        def enterExtendsClause(self, node):
            self.extends.append(node)

    ast_tree = parser.parse("model A Real x; end A; model B extends A; end B; model C B b; end C;")
    listener = Collector()
    tree.TreeWalker().walk(listener, ast_tree)
    assert [e.component.name for e in listener.extends] == ["A"]

    # Reaches the extends clause through the instance's AST reference
    instance = tree.instantiate(ast_tree, "C")
    listener = Collector()
    tree.TreeWalker().walk(listener, instance.symbols["b"])
    assert [e.component.name for e in listener.extends] == ["A"]


if __name__ == "__main__":
    import pytest as _pytest

    _pytest.main([__file__])
