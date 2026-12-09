#!/usr/bin/env python
"""
Modelica parse Tree to AST tree.
"""

import gc
import glob
import math
import os
import pickle
import re
import shutil
import sys
import tempfile

import casadi as ca

import numpy as np

import pymoca.backends.casadi.generator as gen_casadi
from pymoca import ast, parser, tree
from pymoca.backends.casadi._options import _merge_default_options
from pymoca.backends.casadi.alias_relation import AliasRelation
from pymoca.backends.casadi.api import CachedModel, InvalidCacheError, load_model, transfer_model
from pymoca.backends.casadi.model import (
    CASADI_ATTRIBUTES,
    DelayArgument,
    Model,
    StringVariable,
    Variable,
)
from pymoca.tree import ModelicaSemanticError

import pytest

needs_compiler = pytest.mark.skipif(
    os.name == "nt" or shutil.which(os.environ.get("CC") or "cc") is None,
    reason="needs a C compiler (Windows compilers are not detected yet)",
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "models")


def assert_model_equivalent(A, B):
    def sstr(a):
        return {str(e) for e in a}

    for vgroup in [
        "alg_states",
        "states",
        "der_states",
        "inputs",
        "outputs",
        "constants",
        "parameters",
        "string_parameters",
    ]:
        assert sstr(getattr(A, vgroup)) == sstr(getattr(B, vgroup))


def assert_model_variables_equivalant(A, B):
    for vgroup in [
        "states",
        "der_states",
        "alg_states",
        "inputs",
        "outputs",
        "constants",
        "parameters",
    ]:
        variables_this = getattr(A, vgroup)
        variables_that = getattr(B, vgroup)

        for variable_this, variable_that in zip(variables_this, variables_that):
            assert variable_this.symbol.name() == variable_that.symbol.name()

            for attr in CASADI_ATTRIBUTES:
                val_this = getattr(variable_this, attr)
                val_that = getattr(variable_that, attr)

                assert isinstance(val_this, type(val_that)), "{}: '{}' ({})".format(
                    vgroup, variable_this.symbol.name(), attr
                )
                np.testing.assert_equal(val_this, val_that)

    assert A.delay_states == B.delay_states


def assert_model_string_parameters_constants_equivalent(A, B):
    assert len(A.string_constants) == len(B.string_constants)
    for variable_this, variable_that in zip(A.string_constants, B.string_constants):
        assert variable_this.to_dict() == variable_that.to_dict()

    assert len(A.string_parameters) == len(B.string_parameters)
    for variable_this, variable_that in zip(A.string_parameters, B.string_parameters):
        assert variable_this.to_dict() == variable_that.to_dict()


def assert_model_equivalent_numeric(A, B, tol=1e-9):
    assert len(A.states) == len(B.states)
    assert len(A.der_states) == len(B.der_states)
    assert len(A.alg_states) == len(B.alg_states)
    assert len(A.inputs) == len(B.inputs)
    assert len(A.outputs) == len(B.outputs)
    assert len(A.constants) == len(B.constants)
    assert len(A.parameters) == len(B.parameters)
    assert len(A.string_parameters) == len(B.string_parameters)
    assert len(A.delay_states) == len(B.delay_states)

    if not isinstance(A, CachedModel) and not isinstance(B, CachedModel):
        assert len(A.equations) == len(B.equations)
        assert len(A.initial_equations) == len(B.initial_equations)
        assert len(A.delay_arguments) == len(B.delay_arguments)

    for f_name in ["dae_residual", "initial_residual", "variable_metadata", "delay_arguments"]:
        this = getattr(A, f_name + "_function")
        that = getattr(B, f_name + "_function")

        np.random.seed(0)

        args_in = []
        for i in range(this.n_in()):
            sp = this.sparsity_in(i)
            r = ca.DM(sp, np.random.random(sp.nnz()))
            args_in.append(r)

        this_out = this.call(args_in)
        that_out = that.call(args_in)

        # Collect regular (non-structurally-zero) values from each output,
        # sort them, and compare — equation order may differ between models.
        for i, (a, b) in enumerate(zip(this_out, that_out)):
            a_vals = sorted(
                float(a[j, k])
                for j in range(a.size1())
                for k in range(a.size2())
                if a[j, k].is_regular()
            )
            b_vals = sorted(
                float(b[j, k])
                for j in range(b.size1())
                for k in range(b.size2())
                if b[j, k].is_regular()
            )
            assert len(a_vals) == len(
                b_vals
            ), f"Different number of regular values in output {i} of {f_name}"
            for idx, (va, vb) in enumerate(zip(a_vals, b_vals)):
                test = abs(va - vb) <= tol
                if not test:
                    print(i, idx, va, vb, f_name)
                assert test

    return True


def test_spring():
    with open(os.path.join(MODEL_DIR, "Spring.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Spring")
    ref_model = Model()
    print(casadi_model)
    x = ca.MX.sym("x")
    v_x = ca.MX.sym("v_x")
    der_x = ca.MX.sym("der(x)")
    der_v_x = ca.MX.sym("der(v_x)")
    k = ca.MX.sym("k")
    c = ca.MX.sym("c")
    ref_model.states = list(map(Variable, [x, v_x]))
    ref_model.der_states = list(map(Variable, [der_x, der_v_x]))
    ref_model.parameters = list(map(Variable, [c, k]))
    ref_model.parameters[0].value = 0.1
    ref_model.parameters[1].value = 2
    ref_model.equations = [der_x - v_x, der_v_x - (-k * x - c * v_x)]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_estimator():
    with open(os.path.join(MODEL_DIR, "Estimator.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Estimator")
    ref_model = Model()
    print(casadi_model)

    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    y = ca.MX.sym("y")

    ref_model.states = list(map(Variable, [x]))
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [y]))
    ref_model.outputs = list(map(Variable, [y]))
    ref_model.equations = [der_x + x, y - x]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_aircraft():
    with open(os.path.join(MODEL_DIR, "Aircraft.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Aircraft")  # noqa: F841
    ref_model = Model()  # noqa: F841
    assert True


def test_connector_hq():
    with open(os.path.join(MODEL_DIR, "ConnectorHQ.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "System")
    ref_model = Model()
    print(casadi_model)

    a__up__H = ca.MX.sym("a.up.H")
    a__up__Q = ca.MX.sym("a.up.Q")
    a__down__H = ca.MX.sym("a.down.H")
    a__down__Q = ca.MX.sym("a.down.Q")

    b__up__H = ca.MX.sym("b.up.H")
    b__up__Q = ca.MX.sym("b.up.Q")
    b__down__H = ca.MX.sym("b.down.H")
    b__down__Q = ca.MX.sym("b.down.Q")

    c__up__H = ca.MX.sym("c.up.H")
    c__up__Q = ca.MX.sym("c.up.Q")
    c__down__H = ca.MX.sym("c.down.H")
    c__down__Q = ca.MX.sym("c.down.Q")

    qa__down__H = ca.MX.sym("qa.down.H")
    qa__down__Q = ca.MX.sym("qa.down.Q")

    p__H = ca.MX.sym("p.H")
    p__Q = ca.MX.sym("p.Q")

    hb__up__H = ca.MX.sym("hb.up.H")
    hb__up__Q = ca.MX.sym("hb.up.Q")

    zerotest__H = ca.MX.sym("zerotest.H")
    zerotest__Q = ca.MX.sym("zerotest.Q")

    ref_model.alg_states = list(
        map(
            Variable,
            [
                a__up__H,
                a__down__H,
                b__up__H,
                b__down__H,
                c__up__H,
                c__down__H,
                qa__down__H,
                p__H,
                hb__up__H,
                zerotest__H,
                a__up__Q,
                a__down__Q,
                b__up__Q,
                b__down__Q,
                c__up__Q,
                c__down__Q,
                qa__down__Q,
                p__Q,
                hb__up__Q,
                zerotest__Q,
            ],
        )
    )
    ref_model.equations = [
        a__up__H - a__down__H,
        b__up__H - b__down__H,
        c__up__H - c__down__H,
        qa__down__Q,
        hb__up__H,
        p__Q,
        qa__down__H - a__up__H,
        p__H - c__up__H,
        a__down__H - b__up__H,
        c__down__H - b__up__H,
        b__down__H - hb__up__H,
        a__up__Q + a__down__Q,
        b__up__Q + b__down__Q,
        c__up__Q + c__down__Q,
        qa__down__Q + a__up__Q,
        -p__Q + c__up__Q,
        a__down__Q + (b__up__Q + c__down__Q),
        b__down__Q + hb__up__Q,
        zerotest__Q,
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_connector_hqz():
    with open(os.path.join(MODEL_DIR, "ConnectorHQZ.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "SystemZ")
    ref_model = Model()
    print(casadi_model)

    a__up__H = ca.MX.sym("a.up.H")
    a__up__Q = ca.MX.sym("a.up.Q")
    a__up__Z = ca.MX.sym("a.up.Z")
    a__down__H = ca.MX.sym("a.down.H")
    a__down__Q = ca.MX.sym("a.down.Q")
    a__down__Z = ca.MX.sym("a.down.Z")

    b__up__H = ca.MX.sym("b.up.H")
    b__up__Q = ca.MX.sym("b.up.Q")
    b__up__Z = ca.MX.sym("b.up.Z")
    b__down__H = ca.MX.sym("b.down.H")
    b__down__Q = ca.MX.sym("b.down.Q")
    b__down__Z = ca.MX.sym("b.down.Z")

    c__up__H = ca.MX.sym("c.up.H")
    c__up__Q = ca.MX.sym("c.up.Q")
    c__up__Z = ca.MX.sym("c.up.Z")
    c__down__H = ca.MX.sym("c.down.H")
    c__down__Q = ca.MX.sym("c.down.Q")
    c__down__Z = ca.MX.sym("c.down.Z")

    d__up__H = ca.MX.sym("d.up.H")
    d__up__Q = ca.MX.sym("d.up.Q")
    d__down__H = ca.MX.sym("d.down.H")
    d__down__Q = ca.MX.sym("d.down.Q")
    d__down__Z = ca.MX.sym("d.down.Z")

    qa__down__H = ca.MX.sym("qa.down.H")
    qa__down__Q = ca.MX.sym("qa.down.Q")
    qa__down__Z = ca.MX.sym("qa.down.Z")
    qc__down__H = ca.MX.sym("qc.down.H")
    qc__down__Q = ca.MX.sym("qc.down.Q")
    qc__down__Z = ca.MX.sym("qc.down.Z")

    hb__up__H = ca.MX.sym("hb.up.H")
    hb__up__Q = ca.MX.sym("hb.up.Q")
    hb__up__Z = ca.MX.sym("hb.up.Z")

    ref_model.alg_states = list(
        map(
            Variable,
            [
                a__up__H,
                a__down__H,
                b__up__H,
                b__down__H,
                c__up__H,
                c__down__H,
                d__up__H,
                d__down__H,
                qa__down__H,
                qc__down__H,
                hb__up__H,
                a__up__Q,
                a__down__Q,
                b__up__Q,
                b__down__Q,
                c__up__Q,
                c__down__Q,
                d__up__Q,
                d__down__Q,
                qa__down__Q,
                qc__down__Q,
                hb__up__Q,
                a__up__Z,
                a__down__Z,
                b__up__Z,
                b__down__Z,
                c__up__Z,
                c__down__Z,
                d__down__Z,
                qa__down__Z,
                qc__down__Z,
                hb__up__Z,
            ],
        )
    )

    ref_model.equations = [
        a__up__H - a__down__H,
        a__up__Q + a__down__Q,
        b__up__H - b__down__H,
        b__up__Q + b__down__Q,
        c__up__H - c__down__H,
        c__up__Q + c__down__Q,
        d__up__H - d__down__H,
        d__up__Q + d__down__Q,
        qa__down__Q,
        qc__down__Q,
        hb__up__H,
        qa__down__H - a__up__H,
        qa__down__Z - a__up__Z,
        qc__down__H - c__up__H,
        qc__down__Z - c__up__Z,
        a__down__H - b__up__H,
        a__down__Z - b__up__Z,
        c__down__H - b__up__H,
        c__down__Z - b__up__Z,
        b__down__H - hb__up__H,
        b__down__Z - hb__up__Z,
        qa__down__Q + a__up__Q,
        qc__down__Q + c__up__Q,
        a__down__Q + (b__up__Q + c__down__Q),
        b__down__Q + hb__up__Q,
        d__up__Q,
        d__down__Q,
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_tree_lookup():
    with open(os.path.join(MODEL_DIR, "TreeLookup.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)

    casadi_model = gen_casadi.generate(ast_tree, "Level1.Level2.Level3.Test")
    ref_model = Model()
    print(casadi_model)

    elem__tc__i = ca.MX.sym("elem.tc.i")
    elem__tc__a = ca.MX.sym("elem.tc.a")
    b = ca.MX.sym("b")

    ref_model.alg_states = list(map(Variable, [elem__tc__i, elem__tc__a, b]))

    ref_model.equations = [elem__tc__i - 1, elem__tc__a - b]

    print(ref_model)
    assert_model_equivalent(ref_model, casadi_model)


def test_duplicate():
    with open(os.path.join(MODEL_DIR, "DuplicateState.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "DuplicateState")
    print(casadi_model)
    ref_model = Model()

    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    y = ca.MX.sym("y")
    der_y = ca.MX.sym("der(y)")

    ref_model.states = list(map(Variable, [x, y]))
    ref_model.der_states = list(map(Variable, [der_x, der_y]))
    ref_model.equations = [der_x + der_y - 1, der_x - 2]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_if_else():
    with open(os.path.join(MODEL_DIR, "IfElse.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "IfElse")
    ref_model = Model()

    x = ca.MX.sym("x")
    y1 = ca.MX.sym("y1")
    y2 = ca.MX.sym("y2")
    y3 = ca.MX.sym("y3")
    y_max = ca.MX.sym("y_max")

    ref_model.inputs = list(map(Variable, [x]))
    ref_model.outputs = list(map(Variable, [y1, y2, y3]))
    ref_model.alg_states = list(map(Variable, [y1, y2, y3]))
    ref_model.parameters = list(map(Variable, [y_max]))
    ref_model.parameters[0].value = 10
    ref_model.equations = [
        y1 - ca.if_else(x > 0, 1, 0) * y_max,
        ca.if_else(
            x > 1,
            ca.vertcat(y2 - y_max, y3 - 100),
            ca.if_else(x > 2, ca.vertcat(y2 - y_max - 1, y3 - 1000), ca.vertcat(y2, y3 - 10000)),
        ),
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_inheritance():
    with open(os.path.join(MODEL_DIR, "Inheritance.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Sub")
    ref_model = Model()

    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    y = ca.MX.sym("y")
    k = ca.MX.sym("k")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].max = 30.0
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [y]))
    ref_model.parameters = list(map(Variable, [k]))
    ref_model.parameters[0].value = -1.0
    ref_model.equations = [der_x - k * x, x + y - 3]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_inheritance_instantiation():
    with open(os.path.join(MODEL_DIR, "InheritanceInstantiation.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "C2")
    ref_model = Model()
    print(casadi_model)

    bcomp1_a = ca.MX.sym("bcomp1.a")
    bcomp1_b = ca.MX.sym("bcomp1.b")
    bcomp2_a = ca.MX.sym("bcomp2.a")
    bcomp2_b = ca.MX.sym("bcomp2.b")
    bcomp3_a = ca.MX.sym("bcomp3.a")
    bcomp3_b = ca.MX.sym("bcomp3.b")

    bcomp1_v = ca.MX.sym("bcomp1.v", 3)
    bcomp2_v = ca.MX.sym("bcomp2.v", 4)
    bcomp3_v = ca.MX.sym("bcomp3.v", 2)

    ref_model.states = []
    ref_model.der_states = []
    ref_model.alg_states = list(map(Variable, [bcomp1_v, bcomp2_v, bcomp3_v]))
    ref_model.parameters = list(
        map(Variable, [bcomp1_a, bcomp2_a, bcomp3_a, bcomp1_b, bcomp2_b, bcomp3_b])
    )
    ref_model.parameters[0].value = 0
    ref_model.parameters[1].value = 0
    ref_model.parameters[2].value = 1
    ref_model.parameters[3].value = 3
    ref_model.parameters[4].value = 4
    ref_model.parameters[5].value = 2
    ref_model.equations = []

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_nested_classes():
    with open(os.path.join(MODEL_DIR, "NestedClasses.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "C2")
    ref_model = Model()
    print(casadi_model)

    v1 = ca.MX.sym("v1")
    v2 = ca.MX.sym("v2")

    ref_model.states = []
    ref_model.der_states = []
    ref_model.alg_states = list(map(Variable, [v1, v2]))
    ref_model.equations = []
    ref_model.alg_states[0].nominal = 1000.0
    ref_model.alg_states[1].nominal = 1000.0

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_builtin():
    with open(os.path.join(MODEL_DIR, "BuiltinFunctions.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "BuiltinFunctions")
    print("BuiltinFunctions", casadi_model)
    ref_model = Model()

    x = ca.MX.sym("x")
    y = ca.MX.sym("y")
    z = ca.MX.sym("z")
    w = ca.MX.sym("w")
    u = ca.MX.sym("u")

    ref_model.inputs = list(map(Variable, [x]))
    ref_model.outputs = list(map(Variable, [y, z, w, u]))
    ref_model.alg_states = list(map(Variable, [y, z, w, u]))
    ref_model.equations = [
        y - ca.sin(ref_model.time),
        z - ca.cos(x),
        w - ca.fmin(y, z),
        u - ca.fabs(w),
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_interpolate():
    with open(os.path.join(MODEL_DIR, "Interpolate.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Interpolate")
    ref_model = Model()

    x = ca.MX.sym("x")
    y = ca.MX.sym("y")
    z = ca.MX.sym("z")
    xp = ca.MX.sym("xp", 3)
    yp = ca.MX.sym("yp", 3)
    zp = ca.MX.sym("zp", 3, 3)

    ref_model.alg_states = list(map(Variable, [x, y, z]))
    ref_model.parameters = list(map(Variable, [xp, yp, zp]))
    parameter_values = [
        np.array([0, 1, 2]),
        np.array([0, 1, 4]),
        np.array([[0, 0, 0], [0, 1, 4], [0, 2, 8]]),
    ]
    for par, val in zip(ref_model.parameters, parameter_values):
        par.value = val

    ref_model.equations = [
        y - ca.interpolant("interpolant", "linear", [parameter_values[0]], parameter_values[1])(x),
        z
        - ca.interpolant(
            "interpolant",
            "linear",
            [parameter_values[0], parameter_values[1]],
            parameter_values[2].ravel(order="F"),
        )(ca.vertcat(x, y)),
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_function_binding():
    ast_tree = parser.parse_file(os.path.join(MODEL_DIR, "FunctionBinding.mo"))
    casadi_model = gen_casadi.generate(ast_tree, "FunctionBindingTest.M")
    (residual,) = casadi_model.equations
    y = casadi_model.alg_states[0].symbol
    assert float(ca.evalf(ca.substitute(residual, y, 0))) == -10.0


def _residual_function(casadi_model):
    """Return the equations as a function of the inputs, parameters and algebraic states."""
    symbols = [v.symbol for v in casadi_model.inputs + casadi_model.alg_states]
    return ca.Function("residual", symbols, [ca.vertcat(*casadi_model.equations)])


@needs_compiler
def test_external_function_callbacks(caplog):
    """External function calls are CasADi callbacks into the native code (MLS 12.9)."""
    ast_tree = parser.parse_file(os.path.join(MODEL_DIR, "ExternalCasadi.mo"))
    with caplog.at_level("WARNING", logger="pymoca"):
        casadi_model = gen_casadi.generate(ast_tree, "ExternalCasadi.Numeric")
    # Impure external functions are called like pure ones (MLS 12.3)
    assert "lookupScale is impure, but called in ExternalCasadi.Numeric" in caplog.text
    assert "checkedSqrt is declared neither pure nor impure" in caplog.text
    assert "weightedSum is" not in caplog.text
    names = [v.symbol.name() for v in casadi_model.alg_states]
    assert names == ["y", "z", "m", "r", "w", "d", "q"]

    # With zero algebraic states, the residuals are minus the right-hand sides
    residual = _residual_function(casadi_model)
    zeros = [ca.DM.zeros(*v.symbol.shape) for v in casadi_model.alg_states]
    values = -np.array(residual(4.0, *zeros)).ravel()
    # (z, m), then y, r, w, d (key is bound from its string parameter) and q
    np.testing.assert_allclose(values, [-8, 5, 12, 34, 2, 17, 8, 4])

    with pytest.raises(RuntimeError, match="checkedSqrt: negative input -1"):
        residual(-1.0, *zeros)


_EXTERNAL_OBJECT_SOURCE = os.path.join(MODEL_DIR, "Resources", "Include", "ExternalObjectCasadi.c")


def _generate_external_object_model(model_name):
    ast_tree = parser.parse_file(os.path.join(MODEL_DIR, "ExternalObjectCasadi.mo"))
    options = {"external_library_paths": [_EXTERNAL_OBJECT_SOURCE]}
    return gen_casadi.generate(ast_tree, "ExternalObjectCasadi." + model_name, options)


@needs_compiler
def test_external_object_dependencies():
    """An object is constructed before the object whose constructor takes it (MLS 12.9.7)."""
    casadi_model = _generate_external_object_model("DependentObjects")
    y = casadi_model.alg_states[0].symbol
    assert float(ca.evalf(ca.substitute(casadi_model.equations[0], y, 0))) == -2.5
    library = casadi_model._external_objects[0].destructor.library
    assert library.cdll.countMyTables() == 1
    del casadi_model
    gc.collect()
    assert library.cdll.countMyTables() == 0

    with pytest.raises(NotImplementedError, match="t is constructed from itself"):
        _generate_external_object_model("CyclicObject")


@needs_compiler
def test_external_objects():
    """A model's external objects live as long as the Model (MLS 12.9.7)."""
    casadi_model = _generate_external_object_model("Table")
    assert [p.symbol.name() for p in casadi_model.parameters] == ["vals", "scaled"]
    residual = _residual_function(casadi_model)
    # A parameter and a variable are both bound by a constructor call
    np.testing.assert_allclose(-np.array(residual(0.7, 0, 0, 0)).ravel(), [3.6, 7.5, 8.1])
    with pytest.raises(RuntimeError, match="4.5 is outside of the table"):
        residual(4.5, 0, 0, 0)

    library = casadi_model._external_objects[0].destructor.library
    assert library.cdll.countMyTables() == 2
    del casadi_model, residual
    gc.collect()
    assert library.cdll.countMyTables() == 0

    # Constructor arguments may call functions, here an algorithm with an external call
    casadi_model = _generate_external_object_model("ScaledTable")
    residual = _residual_function(casadi_model)
    np.testing.assert_allclose(-np.array(residual(0.7, 0, 0, 0)).ravel(), [7.2, 15.0, 8.1])

    with pytest.raises(NotImplementedError, match="myTable must evaluate at generation time"):
        _generate_external_object_model("FreeTable")


@needs_compiler
def test_external_function_sensitivities(caplog):
    """Sensitivities use derivative functions, or else finite differences (MLS 12.7.1)."""
    ast_tree = parser.parse_file(os.path.join(MODEL_DIR, "ExternalCasadi.mo"))
    with caplog.at_level("WARNING", logger="pymoca"):
        casadi_model = gen_casadi.generate(ast_tree, "ExternalCasadi.Smooth")
    u = casadi_model.inputs[0].symbol
    (p,) = (v.symbol for v in casadi_model.parameters)
    c, r, s, k, kp = (
        -ca.substitute(eq, v.symbol, 0)
        for eq, v in zip(casadi_model.equations, casadi_model.alg_states)
    )
    derivatives = ca.Function(
        "derivatives",
        [u, p],
        [ca.jacobian(c, u), ca.hessian(c, u)[0], ca.jacobian(r, u), ca.jacobian(s, u)]
        + [ca.jacobian(k, u), ca.jacobian(kp, u), ca.jacobian(kp, p)],
    )
    dc, d2c, dr, ds, dk, dkp_du, dkp_dp = (float(v) for v in derivatives(2.0, 3.0))
    # c = 2 u^3: exact from cubeDer and, by its order 2 annotation, cubeDer2
    assert (dc, d2c) == (24.0, 24.0)
    assert dr == pytest.approx(0.25 / np.sqrt(0.5), rel=1e-6)
    assert "checkedSqrt has no derivative function" in caplog.text
    assert "cubeDer2" not in caplog.text
    # The derivative function of square is a Modelica function
    assert ds == 4.0
    assert "square has no derivative function" not in caplog.text
    # A zeroDerivative annotation is only used where its input is constant
    assert (dk, dkp_du, dkp_dp) == (2.0, 3.0, 2.0)
    used = {
        c.derivative.function
        for c in casadi_model._external_callbacks
        if getattr(c, "function", None) is not None and c.function.name == "ExternalCasadi.scaled"
    }
    assert used == {"ExternalCasadi.scaledDerK", "ExternalCasadi.scaledDer"}

    casadi_model = _generate_external_object_model("Table")
    u = casadi_model.inputs[0].symbol
    y = -ca.substitute(casadi_model.equations[0], casadi_model.alg_states[0].symbol, 0)
    assert float(ca.Function("dy", [u], [ca.jacobian(y, u)])(0.7)) == -2.0


@needs_compiler
def test_external_functions_cache_and_codegen(tmp_path, caplog):
    """Models calling external functions are neither cached nor code generated."""
    shutil.copy(os.path.join(MODEL_DIR, "ExternalObjectCasadi.mo"), tmp_path)
    options = {"external_library_paths": [_EXTERNAL_OBJECT_SOURCE], "cache": True}
    with caplog.at_level("WARNING", logger="pymoca"):
        casadi_model = transfer_model(str(tmp_path), "ExternalObjectCasadi.Table", options)
    assert "cannot be expanded to SX" in caplog.text
    assert not list(tmp_path.glob("*.pymoca_cache"))
    residual = _residual_function(casadi_model)
    np.testing.assert_allclose(-np.array(residual(0.7, 0, 0, 0)).ravel(), [3.6, 7.5, 8.1])

    options = {"external_library_paths": [_EXTERNAL_OBJECT_SOURCE], "codegen": True}
    with pytest.raises(NotImplementedError, match="do not support codegen"):
        transfer_model(str(tmp_path), "ExternalObjectCasadi.Table", options)


@needs_compiler
def test_external_objects_in_function():
    """A protected external object of a function lives for one call (MLS 12.9.7)."""
    casadi_model = _generate_external_object_model("TableInFunction")
    symbols = [casadi_model.inputs[0].symbol, casadi_model.parameters[0].symbol]
    symbols += [v.symbol for v in casadi_model.alg_states]
    residual = ca.Function("residual", symbols, casadi_model.equations)
    vals = [5, 3, 1, 9, 6]
    assert float(residual(0.7, vals, 0)) == pytest.approx(-3.6)
    assert float(residual(3.5, vals, 0)) == pytest.approx(-7.5)

    (callback,) = [c for c in casadi_model._external_callbacks if hasattr(c, "constructors")]
    (constructor, destructor, _, _) = callback.constructors[0]
    assert destructor.library.cdll.countMyTables() == 0


@needs_compiler
def test_external_function_unsupported():
    """A call of an external function with an unsupported argument fails (MLS 12.9.1.3)."""
    ast_tree = parser.parse(
        """
        package P
          record R Real x; Real z; end R;
          function f input R r; input Real s; output Real y; external "C"; end f;
          model M R r; Real y = f(r, 1.0); end M;
        end P;
        """
    )
    with pytest.raises(NotImplementedError, match="record argument r"):
        gen_casadi.generate(ast_tree, "P.M")


@needs_compiler
def test_external_string_arguments():
    """String arguments must be known at generation time, and may be arrays."""
    ast_tree = parser.parse_file(os.path.join(MODEL_DIR, "ExternalCasadi.mo"))
    casadi_model = gen_casadi.generate(ast_tree, "ExternalCasadi.StringArray")
    residual = _residual_function(casadi_model)
    # Escape sequences reach C as the characters they denote (MLS 2.4.6)
    np.testing.assert_array_equal(-np.array(residual(0.0, [0, 0, 0])).ravel(), [2, 1, 3])

    with pytest.raises(NotImplementedError, match="String input names of external function"):
        gen_casadi.generate(ast_tree, "ExternalCasadi.ForwardedString")


@needs_compiler
def test_external_object_arguments():
    """Constructor arguments may be Integers and other external objects (MLS 12.9.7)."""
    casadi_model = _generate_external_object_model("ShiftedInFunction")
    symbols = [casadi_model.inputs[0].symbol] + [p.symbol for p in casadi_model.parameters]
    symbols += [v.symbol for v in casadi_model.alg_states]
    residual = ca.Function("residual", symbols, casadi_model.equations)
    vals = [5, 3, 1, 9, 6]
    assert float(residual(0.7, vals, 2, 0)) == pytest.approx(-5.6)
    assert float(residual(4.5, vals, 3, 0)) == pytest.approx(-9.0)
    # Shifted holds the MyTable, so it is destroyed first
    (callback,) = [c for c in casadi_model._external_callbacks if hasattr(c, "constructors")]
    library = callback.constructors[0][1].library
    assert library.cdll.lastClosed() == 1

    # Defaults of inputs depend on the other inputs, not on the model (MLS 12.4.1)
    casadi_model = _generate_external_object_model("DefaultArgument")
    y = casadi_model.alg_states[0].symbol
    assert float(ca.evalf(ca.substitute(casadi_model.equations[0], y, 0))) == -2.0

    with pytest.raises(NotImplementedError, match="assignment to an element of y"):
        _generate_external_object_model("ElementArgument")


def test_function_in_for_equation():
    """A function generated for a call in a for-equation does not see its index."""
    ast_tree = parser.parse(
        """
        model ForFunction
          function twice
            input Real i;
            output Real y;
          algorithm
            y := 2 * i;
          end twice;
          Real x[3];
        equation
          for i in 1:3 loop
            x[i] = twice(10.0 * i);
          end for;
        end ForFunction;
        """
    )
    casadi_model = gen_casadi.generate(ast_tree, "ForFunction")
    x = casadi_model.alg_states[0].symbol
    residual = ca.vertcat(*casadi_model.equations)
    np.testing.assert_array_equal(
        -np.array(ca.evalf(ca.substitute(residual, x, 0))).ravel(), [20, 40, 60]
    )


def test_pure_function():
    ast_tree = parser.parse(
        """
        model PureFunction
          pure function f
            input Real x;
            output Real y;
          algorithm
            y := 2 * x;
          end f;
          Real y = f(3.0);
        end PureFunction;
        """
    )
    casadi_model = gen_casadi.generate(ast_tree, "PureFunction")
    (residual,) = casadi_model.equations
    y = casadi_model.alg_states[0].symbol
    assert float(ca.evalf(ca.substitute(residual, y, 0))) == -6.0


def test_enumeration_literals():
    """Enumeration literals are their ordinals (MLS 4.8.5)."""
    ast_tree = parser.parse(
        """
        model EnumerationLiterals
          type Mode = enumeration(Off, Slow, Fast);
          parameter Mode mode = Mode.Fast;
          Real y = if mode == Mode.Slow then 3.0 else 1.0;
          Real z = if Mode.Fast > Mode.Slow then 2.0 else 0.0;
        end EnumerationLiterals;
        """
    )
    casadi_model = gen_casadi.generate(ast_tree, "EnumerationLiterals")
    (mode,) = casadi_model.parameters
    assert mode.value == 3
    symbols = [mode.symbol] + [v.symbol for v in casadi_model.alg_states]
    residual = ca.Function("residual", symbols, [ca.vertcat(*casadi_model.equations)])
    np.testing.assert_array_equal(np.array(residual(2, 0, 0)).ravel(), [-3, -2])
    np.testing.assert_array_equal(np.array(residual(3, 0, 0)).ravel(), [-1, -2])


def test_enumeration_literal_scope():
    """An enumeration literal is found where it is written, not in the model (MLS 5.3.1)."""
    ast_tree = parser.parse(
        """
        package P
          type E = enumeration(a, b, c);
          function f
            input Real x;
            output Real y;
          algorithm
            y := if E.b > E.a then x else -x;
          end f;
          model C
            Real y = if E.b > E.a then 1.0 else 0.0;
            Real z = f(2.0);
          end C;
        end P;
        package Q
          type E = enumeration(c, b, a);
          model M
            P.C c;
          end M;
        end Q;
        """
    )
    casadi_model = gen_casadi.generate(ast_tree, "Q.M")
    symbols = [v.symbol for v in casadi_model.alg_states]
    residual = ca.Function("residual", symbols, [ca.vertcat(*casadi_model.equations)])
    np.testing.assert_array_equal(np.array(residual(0, 0)).ravel(), [-1, -2])


_ENUMERATION_IN_FUNCTION = """
package Lib
  package A package Types type E = enumeration(x, y); end Types; end A;
  package B package Types
    function f
      input Real u; output Real v;
    algorithm
      v := if Lib.A.Types.E.y > Lib.A.Types.E.x then u else -u;
    end f;
  end Types; end B;
  DECOY
  model M Real z = B.Types.f(time); end M;
end Lib;
"""


@pytest.mark.parametrize(
    "src, model",
    [
        (
            """
            package A
              type E = enumeration(a, b);
              package X
                function b
                  input Real u; output Real y;
                algorithm
                  y := if E.b > E.a then u else -u;
                end b;
              end X;
              model M Real x = X.b(time); end M;
            end A;
            """,
            "A.M",
        ),
        (_ENUMERATION_IN_FUNCTION.replace("DECOY", ""), "Lib.M"),
        (
            _ENUMERATION_IN_FUNCTION.replace(
                "DECOY", "package Types type E = enumeration(y, x); end Types;"
            ),
            "Lib.M",
        ),
    ],
)
def test_enumeration_literal_in_function(src, model):
    """A literal in a function body names its class from the function's scope (MLS 5.3.1)."""
    casadi_model = gen_casadi.generate(parser.parse(src), model)
    (v,) = casadi_model.alg_states
    residual = ca.Function("residual", [casadi_model.time, v.symbol], casadi_model.equations)
    assert float(residual(1.0, 0.0)) == -1.0


def test_function_call():
    with open(os.path.join(MODEL_DIR, "FunctionCall.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "FunctionCall")
    print("FunctionCall", casadi_model)
    ref_model = Model()

    radius = ca.MX.sym("radius")
    diameter = radius * 2
    circle_properties = ca.Function(
        "circle_properties",
        [radius],
        [
            3.14159 * diameter,
            3.14159 * radius**2,
            ca.if_else(3.14159 * radius**2 > 10, 1, 2),
            ca.if_else(3.14159 * radius**2 > 10, 10, 3.14159 * radius**2),
            8,
            3,
            12,
        ],
    )

    c = ca.MX.sym("c")
    a = ca.MX.sym("a")
    d = ca.MX.sym("d")
    e = ca.MX.sym("e")
    S1 = ca.MX.sym("S1")
    S2 = ca.MX.sym("S2")
    r = ca.MX.sym("r")
    ref_model.alg_states = list(map(Variable, [r, c, a, d, e, S1, S2]))
    ref_model.outputs = list(map(Variable, [c, a, d, e, S1, S2]))
    ref_model.equations = [
        ca.vertcat(c, a, d, e, S1, S2) - ca.vertcat(*circle_properties.call([r])[0:-1])
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


@pytest.mark.skip
def test_double_function_call():
    with open(os.path.join(MODEL_DIR, "DoubleFunctionCall.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "FunctionCall")
    print("FunctionCall", casadi_model)
    ref_model = Model()  # noqa: F841

    # Check that both instances of the function call refer to the same node in the tree
    func_a = casadi_model.equations[0].dep(1).dep(0).dep(0).dep(0).getFunction().__hash__()
    func_b = casadi_model.equations[1].dep(1).dep(0).dep(0).dep(0).getFunction().__hash__()

    assert func_a == func_b


def test_forloop():
    with open(os.path.join(MODEL_DIR, "ForLoop.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ForLoop")
    print(casadi_model)
    ref_model = Model()

    x = ca.MX.sym("x", 10)
    y = ca.MX.sym("y", 10)
    z = ca.MX.sym("z", 10)
    u = ca.MX.sym("u", 10, 2)
    v = ca.MX.sym("v", 2, 10)
    w = ca.MX.sym("w", 2, 10)
    b = ca.MX.sym("b")
    n = ca.MX.sym("n")
    s = ca.MX.sym("s", 10)
    Arr = ca.MX.sym("Arr", 2, 2)
    der_s = ca.MX.sym("der(s)", 10)

    ref_model.states = list(map(Variable, [s]))
    ref_model.der_states = list(map(Variable, [der_s]))
    ref_model.alg_states = list(map(Variable, [x, y, z, u, v, w, b, Arr]))
    ref_model.parameters = list(map(Variable, [n]))
    ref_model.parameters[0].value = 10
    ref_model.equations = [
        ca.horzcat(
            x - (np.arange(1, 11) + b),
            w[0, :].T - np.arange(1, 11),
            w[1, :].T - np.arange(2, 21, 2),
            u - np.ones((10, 2)),
            v.T - np.ones((10, 2)),
        ),
        y[0:5] - np.zeros(5),
        y[5:] - np.ones(5),
        ca.horzcat(z[0:5] - np.array([2, 2, 2, 2, 2]), z[5:10] - np.array([1, 1, 1, 1, 1])),
        der_s - np.ones(10),
        ca.horzcat(Arr[:, 1], Arr[:, 0]) - np.array([[2, 1], [2, 1]]),
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_arrayexpressions():
    with open(os.path.join(MODEL_DIR, "ArrayExpressions.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ArrayExpressions")
    print(casadi_model)
    ref_model = Model()

    a = ca.MX.sym("a", 3)
    b = ca.MX.sym("b", 4)
    c = ca.MX.sym("c", 3)
    d = ca.MX.sym("d", 3)
    e = ca.MX.sym("e", 3)
    g = ca.MX.sym("g", 1)
    h = ca.MX.sym("h", 1)
    i = ca.MX.sym("i", 2, 3)
    B = ca.MX.sym("B", 3)
    C = ca.MX.sym("C", 2)
    D = ca.MX.sym("D", 3)
    E = ca.MX.sym("E", 2)
    arx = ca.MX.sym("ar.x", 3)
    arcy = ca.MX.sym("arc.y", 2)
    arcw = ca.MX.sym("arc.w", 2)
    nested1z = ca.MX.sym("nested1.z", 3)
    nested2z = ca.MX.sym("nested2.z", 2, 3)
    nested1n = ca.MX.sym("nested1.n", 1)
    nested2n = ca.MX.sym("nested2.n", 2)

    scalar_f = ca.MX.sym("scalar_f")
    c_dim = ca.MX.sym("c_dim")
    d_dim = ca.MX.sym("d_dim")

    ref_model.alg_states = list(
        map(Variable, [arx, arcy, arcw, nested1z, nested2z, a, c, d, e, scalar_f, g, h, i])
    )
    ref_model.alg_states[6].min = [0, 0, 0]
    ref_model.parameters = list(map(Variable, [nested2n, nested1n, d_dim]))
    parameter_values = [np.array([3, 3]), 3, 3]
    for const, val in zip(ref_model.parameters, parameter_values):
        const.value = val
    ref_model.outputs = list(map(Variable, [h]))
    ref_model.constants = list(map(Variable, [b, c_dim, B, C, D, E]))
    constant_values = [
        np.array([2.7, 3.7, 4.7, 5.7]),
        2,
        ca.linspace(1.0, 2.0, 3),
        1.7 * ca.DM.ones(2),
        ca.DM.zeros(3),
        ca.DM.ones(2),
    ]
    for const, val in zip(ref_model.constants, constant_values):
        const.value = val
    ref_model.equations = [
        c - (a + b[0:3] * e),
        d - (ca.sin(a / b[1:4])),
        e - (d + scalar_f),
        g - ca.sum1(c),
        h - B[1],
        arx[1] - scalar_f,
        nested1z - ca.DM.ones(3),
        nested2z[0, :].T - np.array([4, 5, 6]),
        nested2z[1, 0] - 3,
        nested2z[1, 1] - 2,
        nested2z[1, 2] - 1,
        i[0, :] - ca.transpose(ca.DM.ones(3)),
        i[1, :] - ca.transpose(ca.DM.ones(3)),
        arcy[0] - arcy[1],
        arcw[0] + arcw[1],
        a - np.array([1, 2, 3]),
        scalar_f - 1.3,
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_matrixexpressions():
    with open(os.path.join(MODEL_DIR, "MatrixExpressions.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "MatrixExpressions")
    print(casadi_model)
    ref_model = Model()

    A = ca.MX.sym("A", 3, 3)
    b = ca.MX.sym("b", 3)
    c = ca.MX.sym("c", 3)
    d = ca.MX.sym("d", 3)
    C = ca.MX.sym("C", 2, 3)
    D = ca.MX.sym("D", 3, 2)
    E = ca.MX.sym("E", 2, 3)
    I = ca.MX.sym("I", 5, 5)  # noqa: E741
    F = ca.MX.sym("F", 3, 3)
    G = ca.MX.sym("G", 3, 3)

    ref_model.alg_states = list(map(Variable, [A, b, c, d]))
    ref_model.constants = list(map(Variable, [C, D, E, I, F, G]))
    constant_values = [
        1.7 * ca.DM.ones(2, 3),
        ca.DM.zeros(3, 2),
        ca.DM.ones(2, 3),
        ca.DM.eye(5),
        ca.DM.triplet([0, 1, 2], [0, 1, 2], [1, 2, 3], 3, 3),
        ca.DM.zeros(3, 3),
    ]
    for const, val in zip(ref_model.constants, constant_values):
        const.value = val
    ref_model.equations = [ca.mtimes(A, b) - c, ca.mtimes(A.T, b) - d, F[1, 2]]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_delay():
    with open(os.path.join(MODEL_DIR, "Delay.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)

    casadi_model = gen_casadi.generate(ast_tree, "Delay")
    # Important to also test expansion of delay expressions of scalar size
    ast_tree = parser.parse(txt)
    casadi_model_expanded = gen_casadi.generate(ast_tree, "Delay")
    casadi_model_expanded.simplify({"expand_vectors": True})

    ref_model = Model()

    x = ca.MX.sym("x")
    x_delayed = ca.MX.sym("_pymoca_delay_0")
    x_delayed_constant = ca.MX.sym("_pymoca_delay_1")
    x_delayed_max = ca.MX.sym("_pymoca_delay_2")
    y = ca.MX.sym("y")
    z = ca.MX.sym("z")
    w = ca.MX.sym("w")
    hour = ca.MX.sym("hour")

    ref_model.alg_states = list(map(Variable, [x, y, z, w]))
    ref_model.parameters = list(map(Variable, [hour]))
    ref_model.inputs = list(map(Variable, [x_delayed, x_delayed_constant, x_delayed_max]))
    ref_model.parameters[0].value = 3600
    ref_model.equations = [y - x_delayed, z - x_delayed_constant, w - x_delayed_max]
    ref_model.delay_states = [x_delayed, x_delayed_constant, x_delayed_max]
    # delayMax only bounds delayTime, so the third delay has the same arguments as the first
    ref_model.delay_arguments = [
        DelayArgument(x, 6 * hour),
        DelayArgument(x, 3600.0),
        DelayArgument(x, 6 * hour),
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)
    assert_model_equivalent_numeric(ref_model, casadi_model_expanded)


def test_delay_for_loop():
    with open(os.path.join(MODEL_DIR, "DelayForLoop.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "DelayForLoop")
    casadi_model.simplify({"detect_aliases": True})
    print(casadi_model)

    ref_model = Model()

    x = ca.MX.sym("x", 3)
    y = ca.MX.sym("y", 3)
    z = ca.MX.sym("z", 3)
    at3_delayed = ca.MX.sym("_pymoca_delay_0", 2)
    delay_time = ca.MX.sym("delay_time")
    eps = ca.MX.sym("eps")

    ref_model.alg_states = list(map(Variable, [x, y]))
    ref_model.parameters = list(map(Variable, [eps]))
    ref_model.inputs = list(map(Variable, [at3_delayed, z, delay_time]))
    ref_model.inputs[-1].fixed = True
    ref_model.equations = [ca.horzcat(x[1:3] - 5 * z[1:3] * eps, y[1:3] - at3_delayed)]
    ref_model.delay_states = [at3_delayed]
    ref_model.delay_arguments = [DelayArgument(3 * x[1:3] * eps, delay_time)]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_delay_for_loop_with_expand_vectors():
    # There are two ways in which expansion of vectors happens; one with
    # and one without expand_mx. We test both code paths.
    for expand_mx in (True, False):
        with open(os.path.join(MODEL_DIR, "DelayForLoop.mo"), "r") as f:
            txt = f.read()
        ast_tree = parser.parse(txt)
        casadi_model = gen_casadi.generate(ast_tree, "DelayForLoop")
        casadi_model.simplify(
            {"expand_vectors": True, "detect_aliases": True, "expand_mx": expand_mx}
        )

        print(casadi_model)

        ref_model = Model()

        def _array_mx(name, n):
            arr = np.empty(n, dtype=object)
            for i in range(n):
                arr[i] = ca.MX.sym("{}[{}]".format(name, i + 1))
            return arr

        x = _array_mx("x", 3)
        y = _array_mx("y", 3)
        a = _array_mx("a", 3)  # noqa: F841
        z = _array_mx("z", 3)
        at3_delayed = _array_mx("_pymoca_delay_0", 2)
        delay_time = ca.MX.sym("delay_time")
        eps = _array_mx("eps", 1)

        ref_model.alg_states = list(map(Variable, [*x, y[0]]))
        ref_model.parameters = list(map(Variable, [*eps]))
        ref_model.inputs = list(map(Variable, [*at3_delayed, *z, delay_time]))
        ref_model.inputs[-1].fixed = True
        ref_model.equations = [*(x[1:] - 5 * z[1:] * eps)]
        ref_model.delay_states = [*at3_delayed]
        ref_model.delay_arguments = [DelayArgument(3 * x_i * eps[0], delay_time) for x_i in x[1:]]

        assert_model_equivalent_numeric(ref_model, casadi_model)


def test_array_3d():
    casadi_model = transfer_model(MODEL_DIR, "Array3D", {"expand_vectors": True})

    target_param_values = np.array(
        [
            [[-5.326999, 54.050758, 0.000000], [-1.0, 0.0, 0.0]],
            [[0.000426, -0.001241, 2.564056], [-1.0, 0.0, 0.0]],
            [[2.577975, -5.203480, 0.000000], [-1.0, 0.0, 0.0]],
            [[13.219650, -3.097600, -7.551339], [-1.0, 0.0, 0.0]],
        ]
    )

    param_symbols = [x.symbol for x in casadi_model.parameters]

    for ind in np.ndindex(target_param_values.shape):
        flat_index = np.ravel_multi_index(ind, target_param_values.shape)
        assert param_symbols[flat_index].name() == "x[{}]".format(
            ",".join((str(x + 1) for x in ind))
        )
        assert casadi_model.parameters[flat_index].value == target_param_values[ind]


def test_array_expand():
    casadi_model = transfer_model(MODEL_DIR, "ArrayExpand", {"expand_vectors": True})

    target_values = {}
    target_values["x"] = np.array([[-5.326999, 54.050758, 0.000000], [-1.0, 0.0, 0.0]], dtype=float)
    target_values["y"] = np.full((2, 2), -999, dtype=int)
    target_values["z"] = np.full((2, 2), -999.0, dtype=float)

    types = {"x": float, "y": int, "z": float}

    param_symbols = {}

    for x in casadi_model.parameters:
        param_symbols.setdefault(x.symbol.name()[0], []).append(x)

    for v, target_param_values in target_values.items():
        for ind in np.ndindex(target_param_values.shape):
            flat_index = np.ravel_multi_index(ind, target_param_values.shape)
            variable = param_symbols[v][flat_index]
            val = variable.value
            assert val == target_param_values[ind], variable.symbol.name()
            assert isinstance(val, types[v]), variable.symbol.name()


def test_attributes():
    with open(os.path.join(MODEL_DIR, "Attributes.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Attributes")
    print(casadi_model)
    ref_model = Model()

    nested_p1 = ca.MX.sym("nested.p1")
    nested_p = ca.MX.sym("nested.p")
    nested_s = ca.MX.sym("nested.s")
    i = ca.MX.sym("int")
    b = ca.MX.sym("bool")
    r = ca.MX.sym("real")
    der_r = ca.MX.sym("der(real)")
    test_state = ca.MX.sym("test_state")
    i1 = ca.MX.sym("i1")
    i2 = ca.MX.sym("i2")
    i3 = ca.MX.sym("i3")
    i4 = ca.MX.sym("i4")
    cst = ca.MX.sym("cst")
    prm = ca.MX.sym("prm")
    protected_variable = ca.MX.sym("protected_variable")

    ref_model.states = list(map(Variable, [r]))
    ref_model.states[0].start = 20
    ref_model.der_states = list(map(Variable, [der_r]))
    ref_model.alg_states = list(map(Variable, [nested_s, i, b, i4, test_state, protected_variable]))
    ref_model.alg_states[1].min = -5
    ref_model.alg_states[1].max = 10
    ref_model.inputs = list(map(Variable, [i1, i2, i3]))
    ref_model.inputs[0].fixed = True
    ref_model.outputs = list(map(Variable, [i4, protected_variable]))
    ref_model.constants = list(map(Variable, [cst]))
    constant_values = [1]
    for c, v in zip(ref_model.constants, constant_values):
        c.value = v
    ref_model.parameters = list(map(Variable, [nested_p1, nested_p, prm]))
    parameter_values = [1, 2 * nested_p1, 2]
    for c, v in zip(ref_model.parameters, parameter_values):
        c.value = v
    ref_model.equations = [
        i4 - ((i1 + i2) + i3),
        der_r - (i1 + ca.if_else(b, 1, 0, True) * i),
        protected_variable - (i1 + i2),
        nested_s - 3 * nested_p,
        test_state - r,
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_type():
    with open(os.path.join(MODEL_DIR, "Type.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)  # noqa: F841
    assert True


def test_cache_metadata():
    # Clear cache
    db_file = os.path.join(MODEL_DIR, "ParameterAttributes.pymoca_cache")
    try:
        os.remove(db_file)
    except FileNotFoundError:
        pass

    # Alias detection results in fmin/fmax function calls in the attributes
    compiler_options = {"cache": True, "detect_aliases": True, "expand_vectors": True}

    ref_model = transfer_model(MODEL_DIR, "ParameterAttributes", compiler_options)
    assert isinstance(ref_model, Model)
    assert not isinstance(ref_model, CachedModel)

    cached_model = transfer_model(MODEL_DIR, "ParameterAttributes", compiler_options)
    assert isinstance(cached_model, Model)
    assert isinstance(cached_model, CachedModel)

    in_var = ca.veccat(*ref_model._symbols(ref_model.parameters))
    function_metadata = ref_model.variable_metadata_function(in_var)

    cached_in_var = ca.veccat(*cached_model._symbols(cached_model.parameters))

    orig_metadata = []
    cached_metadata = []

    variables_with_metadata = ["states", "alg_states", "inputs", "parameters", "constants"]

    # First check if string parameters have the same value
    assert_model_string_parameters_constants_equivalent(ref_model, cached_model)

    # Check all numeric symbols
    for model, metadata in [(ref_model, orig_metadata), (cached_model, cached_metadata)]:
        for variable_list in variables_with_metadata:
            attribute_lists = [[] for i in range(len(CASADI_ATTRIBUTES))]
            for variable in getattr(model, variable_list):
                for attribute_list_index, attribute in enumerate(CASADI_ATTRIBUTES):
                    value = ca.MX(getattr(variable, attribute))
                    value = (
                        value if value.numel() != 1 else ca.repmat(value, *variable.symbol.size())
                    )
                    attribute_lists[attribute_list_index].append(value)
            expr = ca.horzcat(*[ca.veccat(*attribute_list) for attribute_list in attribute_lists])
            metadata.append(expr)

    # Check that the output of the variable metadata function matches the
    # original metadata and cached metadata
    for a, b, c in zip(orig_metadata, function_metadata, cached_metadata):
        f_a = ca.Function("tmp", [in_var], [a])
        f_b = ca.Function("tmp", [in_var], [b])
        f_c = ca.Function("tmp", [cached_in_var], [c])

        args_in = ca.DM([2, 11])

        a_out = np.array(f_a(args_in))
        b_out = np.array(f_b(args_in))
        c_out = np.array(f_c(args_in))

        assert np.allclose(a_out, b_out, 0, 0, True)
        assert np.allclose(a_out, c_out, 0, 0, True)


def test_cache():
    # Clear cache
    db_file = os.path.join(MODEL_DIR, "Aircraft.pymoca_cache")
    try:
        os.remove(db_file)
    except FileNotFoundError:
        pass

    # Create model, cache it, and load the cache
    compiler_options = {"cache": True}

    ref_model = transfer_model(MODEL_DIR, "Aircraft", compiler_options)
    assert isinstance(ref_model, Model)
    assert not isinstance(ref_model, CachedModel)

    cached_model = transfer_model(MODEL_DIR, "Aircraft", compiler_options)
    assert isinstance(cached_model, Model)
    assert isinstance(cached_model, CachedModel)

    # Compare
    assert_model_equivalent_numeric(ref_model, cached_model)
    assert_model_variables_equivalant(ref_model, cached_model)


def test_cache_delay_arguments():
    # Clear cache
    db_file = os.path.join(MODEL_DIR, "Delay.pymoca_cache")
    try:
        os.remove(db_file)
    except FileNotFoundError:
        pass

    compiler_options = {"cache": True}

    ref_model = transfer_model(MODEL_DIR, "Delay", compiler_options)
    assert isinstance(ref_model, Model)
    assert not isinstance(ref_model, CachedModel)

    cached_model = transfer_model(MODEL_DIR, "Delay", compiler_options)
    assert isinstance(cached_model, Model)
    assert isinstance(cached_model, CachedModel)

    assert_model_equivalent_numeric(ref_model, cached_model)
    assert_model_variables_equivalant(ref_model, cached_model)


def _build_spring_cache(tmpdir):
    """Copy Spring.mo into tmpdir and build its cache. Returns (db path, options)."""
    shutil.copy(os.path.join(MODEL_DIR, "Spring.mo"), tmpdir)
    options = {"cache": True, "expand_mx": True}
    model = transfer_model(tmpdir, "Spring", dict(options))
    assert not isinstance(model, CachedModel)
    return os.path.join(tmpdir, "Spring.pymoca_cache"), options


def _tamper_cache(db_file, **fields):
    with open(db_file, "rb") as f:
        db = pickle.load(f)
    db.update(fields)
    with open(db_file, "wb") as f:
        pickle.dump(db, f, protocol=-1)
    return db


def test_cache_invalid_mtime():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file, options = _build_spring_cache(tmpdir)
        newer = os.path.getmtime(db_file) + 10
        os.utime(os.path.join(tmpdir, "Spring.mo"), (newer, newer))
        with pytest.raises(InvalidCacheError, match="out of date"):
            load_model(tmpdir, "Spring", dict(options))


def test_cache_invalid_pymoca_version():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file, options = _build_spring_cache(tmpdir)
        _tamper_cache(db_file, version="invalid-version")
        with pytest.raises(InvalidCacheError, match="different version of pymoca"):
            load_model(tmpdir, "Spring", dict(options))
        # transfer_model falls back to recompiling and refreshes the cache
        model = transfer_model(tmpdir, "Spring", dict(options))
        assert not isinstance(model, CachedModel)
        assert isinstance(transfer_model(tmpdir, "Spring", dict(options)), CachedModel)


def test_cache_invalid_options():
    with tempfile.TemporaryDirectory() as tmpdir:
        _db_file, options = _build_spring_cache(tmpdir)
        with pytest.raises(InvalidCacheError, match="different compiler options"):
            load_model(tmpdir, "Spring", dict(options, detect_aliases=True))


def test_cache_invalid_os():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file, options = _build_spring_cache(tmpdir)
        with open(db_file, "rb") as f:
            saved_options = pickle.load(f)["options"]
        # The OS check only runs for codegen caches, so flag the cache as one
        _tamper_cache(db_file, library_os="unknown_os", options=dict(saved_options, codegen=True))
        with pytest.raises(InvalidCacheError, match="incompatible OS"):
            load_model(tmpdir, "Spring", dict(options, codegen=True))


def test_codegen():
    # Clear cache
    db_file = os.path.join(MODEL_DIR, "Aircraft.pymoca_cache")
    try:
        os.remove(db_file)
    except FileNotFoundError:
        pass

    for f in glob.glob(os.path.join(MODEL_DIR, "Aircraft*.so")):
        os.remove(f)
    for f in glob.glob(os.path.join(MODEL_DIR, "Aircraft*.dll")):
        os.remove(f)
    for f in glob.glob(os.path.join(MODEL_DIR, "Aircraft*.dylib")):
        os.remove(f)

    # Create model, cache it, and load the cache
    compiler_options = {"codegen": True}

    ref_model = transfer_model(MODEL_DIR, "Aircraft", compiler_options)
    assert isinstance(ref_model, Model)
    assert not isinstance(ref_model, CachedModel)

    cached_model = transfer_model(MODEL_DIR, "Aircraft", compiler_options)
    assert isinstance(cached_model, Model)
    assert isinstance(cached_model, CachedModel)

    # Compare
    assert_model_equivalent_numeric(ref_model, cached_model)
    assert_model_variables_equivalant(ref_model, cached_model)


def test_simplify_replace_constant_values():
    # Create model, cache it, and load the cache
    compiler_options = {"replace_constant_values": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    p1 = ca.MX.sym("p1")
    p2 = ca.MX.sym("p2")
    p3 = ca.MX.sym("p3")
    p4 = ca.MX.sym("p4")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, _tmp, cst]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, []))
    constant_values = []
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p1, p2, p3, p4]))
    parameter_values = [2.0, 2 * p1, np.nan, 2 * p3]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - p1 - p2 - p3 - p4,
        alias - x,
        y - x - 3 - _tmp - cst,
        _tmp - 0.1 * x,
        cst - 4,
    ]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_replace_parameter_expressions():
    # Create model, cache it, and load the cache
    compiler_options = {"replace_parameter_expressions": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p1 = ca.MX.sym("p1")
    p3 = ca.MX.sym("p3")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, _tmp, cst]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c]))
    constant_values = [3]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p1, p3]))
    parameter_values = [2.0, np.nan]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - 3 * p1 - 3 * p3,
        alias - x,
        y - x - c - _tmp - cst,
        _tmp - 0.1 * x,
        cst - 4,
    ]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_replace_parameter_values():
    # Create model, cache it, and load the cache
    compiler_options = {"replace_parameter_values": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p2 = ca.MX.sym("p2")
    p3 = ca.MX.sym("p3")
    p4 = ca.MX.sym("p4")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, _tmp, cst]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c]))
    constant_values = [3]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p2, p3, p4]))
    parameter_values = [4, np.nan, 2 * p3]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - 2 - p2 - p3 - p4,
        alias - x,
        y - x - c - _tmp - cst,
        _tmp - 0.1 * x,
        cst - 4,
    ]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_replace_parameter_values_and_expressions():
    # Create model, cache it, and load the cache
    compiler_options = {"replace_parameter_values": True, "replace_parameter_expressions": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p3 = ca.MX.sym("p3")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, _tmp, cst]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c]))
    constant_values = [3]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p3]))
    parameter_values = [np.nan]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - 6 - 3 * p3,
        alias - x,
        y - x - c - _tmp - cst,
        _tmp - 0.1 * x,
        cst - 4,
    ]

    print(casadi_model)
    print(ref_model)
    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_eliminate_constant_assignments():
    # Create model, cache it, and load the cache
    compiler_options = {"eliminate_constant_assignments": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p1 = ca.MX.sym("p1")
    p2 = ca.MX.sym("p2")
    p3 = ca.MX.sym("p3")
    p4 = ca.MX.sym("p4")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, _tmp]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c, cst]))
    constant_values = [3, 4]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p1, p2, p3, p4]))
    parameter_values = [2.0, 2 * p1, np.nan, 2 * p3]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - p1 - p2 - p3 - p4,
        alias - x,
        y - x - c - _tmp - cst,
        _tmp - 0.1 * x,
    ]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_eliminable_variable_expression():
    # Create model, cache it, and load the cache
    compiler_options = {"eliminable_variable_expression": r"_\w+", "expand_mx": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p1 = ca.MX.sym("p1")
    p2 = ca.MX.sym("p2")
    p3 = ca.MX.sym("p3")
    p4 = ca.MX.sym("p4")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, cst]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c]))
    constant_values = [3]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p1, p2, p3, p4]))
    parameter_values = [2.0, 2 * p1, np.nan, 2 * p3]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - p1 - p2 - p3 - p4,
        alias - x,
        y - x - c - 0.1 * x - cst,
        cst - 4,
    ]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_eliminable_variable_expression_if_else():
    # Create model, cache it, and load the cache
    compiler_options = {
        "eliminable_variable_expression": r"_\w+",
        "expand_vectors": True,
        "expand_mx": True,
    }

    casadi_model = transfer_model(MODEL_DIR, "SimplifyIfElse", compiler_options)

    ref_model = Model()

    b = ca.MX.sym("b")
    y = ca.MX.sym("y")

    ref_model.states = []
    ref_model.der_states = []
    ref_model.alg_states = list(map(Variable, [y]))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = []
    ref_model.parameters = list(map(Variable, [b]))
    parameter_values = [True]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.equations = [
        y - (1 + ca.if_else(b != 0, 2, 0, True) + ca.if_else(b == 0, 3, 0, True))
    ]

    # Compare
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_detect_aliases():
    # Create model, cache it, and load the cache
    compiler_options = {"detect_aliases": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p1 = ca.MX.sym("p1")
    p2 = ca.MX.sym("p2")
    p3 = ca.MX.sym("p3")
    p4 = ca.MX.sym("p4")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 1
    ref_model.states[0].max = 2
    ref_model.states[0].nominal = 10
    ref_model.states[0].start = p3
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [y, _tmp, cst]))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c]))
    constant_values = [3]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p1, p2, p3, p4]))
    parameter_values = [2.0, 2 * p1, np.nan, 2 * p3]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - p1 - p2 - p3 - p4,
        y - x - c - _tmp - cst,
        _tmp - 0.1 * x,
        cst - 4,
    ]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)
    assert casadi_model.states[0].aliases == {"alias"}


def test_simplify_alias_small_nominal():
    # Create model, cache it, and load the cache
    compiler_options = {"detect_aliases": True}

    casadi_model = transfer_model(MODEL_DIR, "SmallNominal", compiler_options)

    ref_model = Model()

    x = ca.MX.sym("x")

    ref_model.alg_states = list(map(Variable, [x]))
    ref_model.alg_states[0].nominal = 0.1

    # Compare
    assert_model_equivalent_numeric(casadi_model, ref_model)
    assert casadi_model.alg_states[0].aliases == {"alias"}


def test_simplify_detect_negative_alias():
    # Create model, cache it, and load the cache
    compiler_options = {"detect_aliases": True}

    casadi_model = transfer_model(MODEL_DIR, "NegativeAlias", compiler_options)

    ref_model = Model()

    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 1
    ref_model.states[0].max = 2
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, []))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.equations = [der_x - x]

    # Compare
    assert_model_equivalent_numeric(casadi_model, ref_model)
    assert casadi_model.states[0].aliases == {"-alias"}


def test_simplify_detect_alias_conflicting_start():
    # Create model, cache it, and load the cache
    compiler_options = {"detect_aliases": True}

    with __import__("unittest").TestCase().assertLogs("pymoca", level="WARNING") as cm:
        casadi_model = transfer_model(MODEL_DIR, "ConflictingAliasStart", compiler_options)

    assert "Current start attribute of canonical variable 'x' (p1) conflicts" in str(cm.output)
    assert (
        str(cm.output).count("Current start attribute of canonical variable 'x' (p1) conflicts")
        == 2
    )

    ref_model = Model()

    p1 = ca.MX.sym("p1")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 1
    ref_model.states[0].max = 2
    ref_model.states[0].nominal = 10
    ref_model.states[0].start = p1
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, []))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.parameters = list(map(Variable, [p1]))
    ref_model.equations = [der_x - x]

    # Compare
    assert_model_equivalent_numeric(casadi_model, ref_model)
    assert casadi_model.states[0].aliases == {"-alias_neg", "alias_pos"}


def test_constant_aliases():
    txt = """
        model ConstantAlias

          Real x;
          Real z;
          constant Real c = 0;

          equation

          der(x) = c;
          z = c;

        end ConstantAlias;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ConstantAlias")
    casadi_model.simplify({"detect_aliases": True})

    c = casadi_model.constants[0]
    assert c.aliases == {"z"}
    assert len(casadi_model.alg_states) == 0


def test_parameter_aliases():
    txt = """
        model ParameterAlias

          Real x;
          Real z;
          parameter Real c = 0;

          equation

          der(x) = c;
          z = c;

        end ParameterAlias;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ParameterAlias")
    casadi_model.simplify({"detect_aliases": True})

    p = casadi_model.parameters[0]
    assert p.aliases == {"z"}
    assert len(casadi_model.alg_states) == 0


def test_resolve_parameters():
    txt = """
        model ResolveParameters

          parameter Real x = 1.0;
          parameter Real z = x;

        end ResolveParameters;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ResolveParameters")

    parameter_names = {p.symbol.name() for p in casadi_model.parameters}
    assert parameter_names == {"x", "z"}
    z = next(p for p in casadi_model.parameters if p.symbol.name() == "z")
    assert isinstance(z.value, ca.MX)
    assert not z.value.is_constant()
    assert z.value.name() == "x"

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ResolveParameters")
    casadi_model.simplify({"resolve_parameter_values": True})

    parameter_names = {p.symbol.name() for p in casadi_model.parameters}
    assert parameter_names == {"x", "z"}
    z = next(p for p in casadi_model.parameters if p.symbol.name() == "z")
    assert z.value == 1.0


def test_resolve_parameters_expression_result_type():
    txt = """
        model ResolveParametersExprType

          parameter Real diameter = 1.0;
          parameter Real area = 0.25 * 3.14159265 * diameter ^ 2;

          parameter Integer n = 2;
          parameter Integer n_squared = n ^ 2;
        end ResolveParametersExprType;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ResolveParametersExprType")

    parameter_names = {p.symbol.name() for p in casadi_model.parameters}
    assert parameter_names == {"diameter", "area", "n", "n_squared"}

    area = next(p for p in casadi_model.parameters if p.symbol.name() == "area")
    assert isinstance(area.value, ca.MX)
    assert not area.value.is_constant()

    n_squared = next(p for p in casadi_model.parameters if p.symbol.name() == "n_squared")
    assert isinstance(n_squared.value, ca.MX)
    assert not n_squared.value.is_constant()

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ResolveParametersExprType")
    casadi_model.simplify({"resolve_parameter_values": True})

    parameter_names = {p.symbol.name() for p in casadi_model.parameters}
    assert parameter_names == {"diameter", "area", "n", "n_squared"}

    area = next(p for p in casadi_model.parameters if p.symbol.name() == "area")
    assert not isinstance(area.value, ca.MX)
    assert isinstance(area.value, float)
    assert area.value == 0.25 * 3.14159265

    n_squared = next(p for p in casadi_model.parameters if p.symbol.name() == "n_squared")
    assert not isinstance(n_squared.value, ca.MX)
    assert isinstance(n_squared.value, int)
    assert n_squared.value == 4


def test_deleted_canonical_variable():
    txt = """
        model DeletedCanonicalVariable
          Real A(min=1.0, max=4.0);
          Real B(min=2.0, max=5.0, nominal=10.0);
          Real x(min=3.0, max=6.0);
          constant Real c = 0;
        equation
          der(x) = 1;
          A = B;
          x = B + c;
        end DeletedCanonicalVariable;
    """
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "DeletedCanonicalVariable")

    # A is aliased to B and A is deleted
    casadi_model.simplify({"detect_aliases": True})

    # B is aliased to x, the canonical variable of A is then x
    casadi_model.simplify({"replace_constant_values": True})
    casadi_model.simplify({"detect_aliases": True})

    ref_model = Model()

    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 3.0
    ref_model.states[0].max = 4.0
    ref_model.states[0].nominal = 10.0
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.equations = [der_x - 1]

    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_expand_vectors():
    # Create model, cache it, and load the cache
    compiler_options = {"expand_vectors": True}

    casadi_model = transfer_model(MODEL_DIR, "SimplifyVector", compiler_options)

    ref_model = Model()

    x1 = ca.MX.sym("x[1]")
    x2 = ca.MX.sym("x[2]")
    y1 = ca.MX.sym("y[1]")
    y2 = ca.MX.sym("y[2]")
    der_x1 = ca.MX.sym("der(x)[1]")
    der_x2 = ca.MX.sym("der(x)[2]")

    ref_model.states = list(map(Variable, [x1, x2]))
    ref_model.der_states = list(map(Variable, [der_x1, der_x2]))
    ref_model.alg_states = list(map(Variable, [y1, y2]))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = ["y[1]", "y[2]"]
    ref_model.equations = [der_x1 - x1, der_x2 - x2, y1 - x1, y2 - x2]

    # Compare
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_reduce_affine_expression_loop():
    # Create model, cache it, and load the cache
    compiler_options = {
        "expand_vectors": True,
        "detect_aliases": True,
        "reduce_affine_expression": True,
        "replace_constant_expressions": True,
        "replace_constant_values": True,
        "replace_parameter_expressions": True,
        "replace_parameter_values": True,
        "expand_mx": True,
    }

    casadi_model = transfer_model(MODEL_DIR, "SimplifyLoop", compiler_options)

    ref_model = Model()

    x = ca.MX.sym("x")
    # NOTE: y[1] is detected as an alias of x
    y2 = ca.MX.sym("y[2]")
    y3 = ca.MX.sym("y[3]")

    A = ca.MX(2, 3)
    A[0, 0] = -2
    A[0, 1] = 1
    A[0, 2] = 0
    A[1, 0] = -3
    A[1, 1] = 0
    A[1, 2] = 1
    b = ca.MX(2, 1)
    b[0, 0] = 0
    b[1, 0] = 0

    ref_model.states = list(map(Variable, []))
    ref_model.der_states = list(map(Variable, []))
    ref_model.alg_states = list(map(Variable, [x, y2, y3]))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    x = ca.vertcat(x, y2, y3)
    ref_model.equations = [ca.mtimes(A, x) + b]

    # y[0] should be detected as an alias of x
    assert "y[1]" in casadi_model.alg_states[0].aliases

    # Compare
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_derivative_aliases():
    txt = """
        model DerivativeAlias
          Real x;
          Real z;
        equation
          der(x) = z;
        end DerivativeAlias;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "DerivativeAlias")
    casadi_model.simplify({"detect_aliases": True})

    ref_model = Model()

    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")

    ref_model.states = list(map(Variable, [x]))
    ref_model.der_states = list(map(Variable, [der_x]))

    assert casadi_model.der_states[0].aliases == {"z"}
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_no_derivative_aliases():
    txt = """
        model NoDerivativeAlias
          Real x;
          Real z;
        equation
          der(x) = z;
        end NoDerivativeAlias;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "NoDerivativeAlias")
    casadi_model.simplify({"detect_aliases": True, "allow_derivative_aliases": False})

    ref_model = Model()

    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    z = ca.MX.sym("z")

    ref_model.states = list(map(Variable, [x]))
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [z]))
    ref_model.equations = [der_x - z]

    assert casadi_model.der_states[0].aliases == set()
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_divide_constant_parameter_aliases():
    txt = """
        model DivideConstantParameterAlias
          Real x;
          Real y;
          Real z;
          parameter Real a;
          constant Real b;
        equation
          (x - y) / (a + b) = 0;
          (x + z) / a = 0;
        end DivideConstantParameterAlias;
    """

    # There are no vectors, so even with expand_vectors and expand_mx the
    # alias detection should find the exact same aliases.
    for expand_vectors in [False, True]:
        for expand_mx in [False, True]:
            ast_tree = parser.parse(txt)
            casadi_model = gen_casadi.generate(ast_tree, "DivideConstantParameterAlias")
            casadi_model.simplify(
                {
                    "detect_aliases": True,
                    "expand_vectors": expand_vectors,
                    "expand_mx": expand_mx,
                }
            )

            ref_model = Model()

            x = ca.MX.sym("x")
            a = ca.MX.sym("a")
            b = ca.MX.sym("b")

            ref_model.alg_states = list(map(Variable, [x]))
            ref_model.parameters = list(map(Variable, [a]))
            ref_model.constants = list(map(Variable, [b]))

            assert casadi_model.alias_relation.aliases("x") == {"x", "y", "-z"}
            assert_model_equivalent_numeric(casadi_model, ref_model)


def test_divide_constant_parameter_vector_aliases():
    txt = """
        model DivideConstantParameterVectorAlias
          Real x[3];
          Real y[3];
          Real z[3];
          parameter Real a;
          constant Real b;
        equation
          (x - y) / (a + b) = 0;
          (x + z) / a = 0;
        end DivideConstantParameterVectorAlias;
    """

    # If we have vectors but do not expand them, we should still find aliases
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "DivideConstantParameterVectorAlias")
    casadi_model.simplify({"detect_aliases": True})

    ref_model = Model()

    x = ca.MX.sym("x", 3)
    a = ca.MX.sym("a")
    b = ca.MX.sym("b")

    ref_model.alg_states = list(map(Variable, [x]))
    ref_model.parameters = list(map(Variable, [a]))
    ref_model.constants = list(map(Variable, [b]))

    assert casadi_model.alias_relation.aliases("x") == {"x", "y", "-z"}
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_reduce_affine_expression():
    # Create model, cache it, and load the cache
    compiler_options = {"reduce_affine_expression": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p1 = ca.MX.sym("p1")
    p2 = ca.MX.sym("p2")
    p3 = ca.MX.sym("p3")
    p4 = ca.MX.sym("p4")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, _tmp, cst]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c]))
    constant_values = [3]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p1, p2, p3, p4]))
    parameter_values = [2.0, 2 * p1, np.nan, 2 * p3]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"

    A = ca.MX(5, 6)
    A[0, 0] = -1.0
    A[0, 1] = 1.0
    A[1, 2] = 1.0
    A[1, 0] = -1.0
    A[2, 0] = -1.0
    A[2, 3] = 1.0
    A[2, 4] = -1.0
    A[2, 5] = -1.0
    A[3, 0] = -0.1
    A[3, 4] = 1.0
    A[4, 5] = 1.0
    b = ca.MX(5, 1)
    b[0] = -p1 - p2 - p3 - p4
    b[2] = -c
    b[4] = -4
    x = ca.vertcat(x, der_x, alias, y, _tmp, cst)
    ref_model.equations = [ca.mtimes(A, x) + b]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_all():
    # Create model, cache it, and load the cache
    compiler_options = {
        "expand_vectors": True,
        "replace_constant_values": True,
        "replace_constant_expressions": True,
        "replace_parameter_values": True,
        "replace_parameter_expressions": True,
        "eliminate_constant_assignments": True,
        "detect_aliases": True,
        "eliminable_variable_expression": r"_\w+",
        "reduce_affine_expression": True,
        "expand_mx": True,
    }

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    p3 = ca.MX.sym("p3")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    y = ca.MX.sym("y")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 1
    ref_model.states[0].max = 2
    ref_model.states[0].nominal = 10
    ref_model.states[0].start = p3
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [y]))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, []))
    constant_values = []
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p3]))
    parameter_values = [np.nan]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"

    A = ca.MX(2, 3)
    A[0, 0] = -1.0
    A[0, 1] = 1.0
    A[1, 0] = -1.1
    A[1, 2] = 1.0
    b = ca.MX(2, 1)
    b[0] = -6 - 3 * p3
    b[1] = -7
    x = ca.vertcat(x, der_x, y)
    ref_model.equations = [ca.mtimes(A, x) + b]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_expand_mx():
    # Create model, cache it, and load the cache
    compiler_options = {"expand_mx": True}

    casadi_model = transfer_model(MODEL_DIR, "Simplify", compiler_options)

    ref_model = Model()

    c = ca.MX.sym("c")
    p1 = ca.MX.sym("p1")
    p2 = ca.MX.sym("p2")
    p3 = ca.MX.sym("p3")
    p4 = ca.MX.sym("p4")
    x = ca.MX.sym("x")
    der_x = ca.MX.sym("der(x)")
    alias = ca.MX.sym("alias")
    y = ca.MX.sym("y")
    _tmp = ca.MX.sym("_tmp")
    cst = ca.MX.sym("cst")

    ref_model.states = list(map(Variable, [x]))
    ref_model.states[0].min = 0
    ref_model.states[0].max = 3
    ref_model.states[0].nominal = 10
    ref_model.der_states = list(map(Variable, [der_x]))
    ref_model.alg_states = list(map(Variable, [alias, y, _tmp, cst]))
    ref_model.alg_states[0].min = 1
    ref_model.alg_states[0].max = 2
    ref_model.alg_states[0].nominal = 1
    ref_model.alg_states[0].start = p3
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.constants = list(map(Variable, [c]))
    constant_values = [3]
    for _cst, v in zip(ref_model.constants, constant_values):
        _cst.value = v
    ref_model.parameters = list(map(Variable, [p1, p2, p3, p4]))
    parameter_values = [2.0, 2 * p1, np.nan, 2 * p3]
    for par, v in zip(ref_model.parameters, parameter_values):
        par.value = v
    ref_model.string_constants = list(map(StringVariable, ["string_constant"]))
    ref_model.string_constants[0].value = "test_c"
    ref_model.string_parameters = list(map(StringVariable, ["string_parameter"]))
    ref_model.string_parameters[0].value = "test_p"
    ref_model.equations = [
        der_x - x - p1 - p2 - p3 - p4,
        alias - x,
        y - x - c - _tmp - cst,
        _tmp - 0.1 * x,
        cst - 4,
    ]

    # Compare
    assert_model_string_parameters_constants_equivalent(casadi_model, ref_model)
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_simplify_differentiated_state():
    # Create model, cache it, and load the cache
    compiler_options = {"eliminable_variable_expression": r"_\w+", "expand_mx": True}

    casadi_model = transfer_model(MODEL_DIR, "SimplifyDifferentiatedState", compiler_options)

    ref_model = Model()

    y = ca.MX.sym("y")
    der_y = ca.MX.sym("der(y)")

    ref_model.states = list(map(Variable, [y]))
    ref_model.der_states = list(map(Variable, [der_y]))
    ref_model.alg_states = list(map(Variable, []))
    ref_model.inputs = list(map(Variable, []))
    ref_model.outputs = []
    ref_model.equations = [3 * der_y - 1]

    # Compare
    assert_model_equivalent_numeric(casadi_model, ref_model)


def test_state_annotator():
    with open(os.path.join(MODEL_DIR, "StateAnnotator.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "StateAnnotator")
    print(casadi_model)
    ref_model = Model()

    x = ca.MX.sym("x")
    y = ca.MX.sym("y")
    z = ca.MX.sym("z")
    u = ca.MX.sym("u", 3)
    v = ca.MX.sym("v", 3)
    w = ca.MX.sym("w", 3)
    der_x = ca.MX.sym("der(x)")
    der_y = ca.MX.sym("der(y)")
    der_z = ca.MX.sym("der(z)")
    der_u = ca.MX.sym("der(u)", 3)
    der_v = ca.MX.sym("der(v)", 3)
    der_w = ca.MX.sym("der(w)", 3)

    ref_model.states = list(map(Variable, [x, y, z, u, v, w]))
    ref_model.der_states = list(map(Variable, [der_x, der_y, der_z, der_u, der_v, der_w]))
    ref_model.equations = [
        der_x + der_y - 1,
        der_x * y + x * der_y - 2,
        (der_x * y - x * der_y) / (y**2) - 3,
        2 * x * der_x - 4,
        der_z - 5,
        der_x * z + x * der_z + der_y * z + y * der_z - 4,
        0,
        der_u - np.array([1, 2, 3]),
        der_v[0] - 4,
        der_v[1] - 5,
        der_v[2] - 6,
        der_w - np.array([7, 8, 9]),
    ]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_alias_relation():
    a = AliasRelation()
    assert a.canonical_signed("-a") == ("a", -1)
    a.add("a", "-b")
    a.add("b", "c")
    a.add("d", "-b")
    assert list(a) == [("d", {"a", "-b", "-c"})]


def test_cat_params():
    casadi_model = transfer_model(MODEL_DIR, "Concat", {"replace_constant_values": True})
    c = [0, 1, 2, 2, 2, 0, 1]
    for i, e in enumerate(c):
        assert casadi_model.parameters[1].value[i] == e


def test_inline_input_assignment():
    casadi_model = transfer_model(MODEL_DIR, "InlineAssignment")
    assert casadi_model.inputs[0].fixed
    assert not casadi_model.alg_states[0].fixed
    casadi_model = transfer_model(MODEL_DIR, "InlineAssignment", {"detect_aliases": True})
    assert casadi_model.inputs[0].fixed


def test_logic():
    casadi_model = transfer_model(MODEL_DIR, "Logic")

    ref_model = Model()

    a = ca.MX.sym("a")
    b = ca.MX.sym("b")
    c = ca.MX.sym("c")
    d = ca.MX.sym("d")
    e = ca.MX.sym("e")

    ref_model.alg_states = list(map(Variable, [a, b, c, d, e]))
    ref_model.equations = [b - ca.if_else(a, 0, 1, True), c - a * b, d - (a + b), e]

    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_unspecified_dimensions():
    with open(os.path.join(MODEL_DIR, "UnspecifiedDimensions.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "B")

    a_x = casadi_model.parameters[0]
    a_y = casadi_model.parameters[1]

    assert a_x.symbol.name() == "a.x"
    assert a_x.value == [
        [88.3224, 281.642, 143.011],
        [58.8183, -24.9845, 0.0],
        [-1.45483, 0.0, 0.0],
    ]

    assert a_y.symbol.name() == "a.y"
    assert a_y.value == [[1, 2], [3, 4], [5, 6]]


def test_wrong_unspecified_dimensions():
    txt = """
        model A
          parameter Real x[:, :];
          parameter Real y[:, 4];
        end A;

        model B
          A a(x = {{ 88.3224,   281.642,  143.011},
                   { 58.8183,  -24.9845,      0.0},
                   {-1.45483,       0.0,      0.0}},
              y = {{ 88.3224,   281.642,  143.011},
                   { 58.8183,  -24.9845,      0.0},
                   {-1.45483,       0.0,      0.0}});
        end B;"""

    ast_tree = parser.parse(txt)
    try:
        casadi_model = gen_casadi.generate(ast_tree, "B")  # noqa: F841
    except Exception as e:
        assert e.args[0] == "Dimension 2 of definition and " "value for symbol a.y differs: 4 != 3"
        return

    assert not True, "No exception raised on wrong dimensionality."


def test_skip_annotations():
    with open(os.path.join(MODEL_DIR, "Annotations.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)

    casadi_model = gen_casadi.generate(ast_tree, "A")  # noqa: F841


def test_size_one_array():
    txt = """
        model Test
            parameter Integer m = 2;
            parameter Integer n = 1;
            Real v[m];
            Real w[n];
            Real x[1];
            Real y;
            Real z[1,1];
        equation
            x[1] = y;
            w[1] = y;
            z[1,1] = v[2];
        end Test;
        """
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test")
    casadi_model.simplify({"expand_vectors": True})
    print(casadi_model)

    ref_model = Model()
    m = ca.MX.sym("m")
    n = ca.MX.sym("n")
    v1 = ca.MX.sym("v[1]")
    v2 = ca.MX.sym("v[2]")
    w1 = ca.MX.sym("w[1]")
    x1 = ca.MX.sym("x[1]")
    y = ca.MX.sym("y")
    z11 = ca.MX.sym("z[1,1]")

    ref_model.alg_states = list(map(Variable, [v1, v2, w1, x1, y, z11]))
    ref_model.parameters = list(map(Variable, [m, n]))
    ref_model.equations = [x1 - y, w1 - y, z11 - v2]

    assert_model_equivalent(ref_model, casadi_model)


def test_nested_indices_simple():
    txt = """
        model A
            Real x[3];
        end A;

        model B
            A a;
        end B;

        model C
            B b[2];
        end C;

        model Test
            C c;
        equation
            c.b[1].a.x[1] = 1;
            c.b[2].a.x[3] = 2;
        end Test;
        """
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test", {"expand_vectors": True})
    casadi_model.simplify({"expand_vectors": True})
    print(casadi_model)

    ref_model = Model()
    c11 = ca.MX.sym("c.b[1].a.x[1]")
    c12 = ca.MX.sym("c.b[1].a.x[2]")
    c13 = ca.MX.sym("c.b[1].a.x[3]")
    c21 = ca.MX.sym("c.b[2].a.x[1]")
    c22 = ca.MX.sym("c.b[2].a.x[2]")
    c23 = ca.MX.sym("c.b[2].a.x[3]")

    ref_model.alg_states = list(map(Variable, [c11, c12, c13, c21, c22, c23]))
    ref_model.equations = [c11 - 1, c23 - 2]

    assert_model_equivalent(ref_model, casadi_model)
    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_nested_indices_hard():
    txt = """
        model A
            Real x[1,2];
        end A;

        model B
            A a[3,1];
        end B;

        model C
            B b;
        end C;

        model D
            C c[2];
        end D;

        model Test
            D d;
        end Test;
        """
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test", {"expand_vectors": True})
    casadi_model.simplify({"expand_vectors": True})
    print(casadi_model)

    ref_model = Model()
    c11111 = ca.MX.sym("d.c[1].b.a[1,1].x[1,1]")
    c11112 = ca.MX.sym("d.c[1].b.a[1,1].x[1,2]")
    c12111 = ca.MX.sym("d.c[1].b.a[2,1].x[1,1]")
    c12112 = ca.MX.sym("d.c[1].b.a[2,1].x[1,2]")
    c13111 = ca.MX.sym("d.c[1].b.a[3,1].x[1,1]")
    c13112 = ca.MX.sym("d.c[1].b.a[3,1].x[1,2]")
    c21111 = ca.MX.sym("d.c[2].b.a[1,1].x[1,1]")
    c21112 = ca.MX.sym("d.c[2].b.a[1,1].x[1,2]")
    c22111 = ca.MX.sym("d.c[2].b.a[2,1].x[1,1]")
    c22112 = ca.MX.sym("d.c[2].b.a[2,1].x[1,2]")
    c23111 = ca.MX.sym("d.c[2].b.a[3,1].x[1,1]")
    c23112 = ca.MX.sym("d.c[2].b.a[3,1].x[1,2]")

    ref_model.alg_states = list(
        map(
            Variable,
            [
                c11111,
                c11112,
                c12111,
                c12112,
                c13111,
                c13112,
                c21111,
                c21112,
                c22111,
                c22112,
                c23111,
                c23112,
            ],
        )
    )

    assert_model_equivalent(ref_model, casadi_model)


def test_assigning_without_index():
    txt = """
        model Test
            Real x[3];
            Real y[3];
        equation
            x = {4, 5, 6}; //this should be equivalent to x[:] = {1, 2, 3}
            y[:] = {3, 2, 1};
        end Test;"""
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test", {"expand_vectors": True})
    casadi_model.simplify({"expand_vectors": True})
    print(casadi_model)

    ref_model = Model()
    x1 = ca.MX.sym("x[1]")
    x2 = ca.MX.sym("x[2]")
    x3 = ca.MX.sym("x[3]")
    y1 = ca.MX.sym("y[1]")
    y2 = ca.MX.sym("y[2]")
    y3 = ca.MX.sym("y[3]")

    ref_model.alg_states = list(map(Variable, [x1, x2, x3, y1, y2, y3]))
    ref_model.equations = [x1 - 4, x2 - 5, x3 - 6, y1 - 3, y2 - 2, y3 - 1]

    assert_model_equivalent(ref_model, casadi_model)
    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_assigning_without_index_nested():
    txt = """
        model A
            Real x[3];
        end A;

        model Test
            A a[2];
        equation
            a[1].x[:] = {4, 5, 6};
            a[2].x = {3, 2, 1}; //this should be equivalent to a[2].x[:] = {3, 2, 1}
        end Test;"""
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test")
    casadi_model.simplify({"expand_vectors": True})
    print(casadi_model)

    ref_model = Model()
    v11 = ca.MX.sym("a[1].x[1]")
    v12 = ca.MX.sym("a[1].x[2]")
    v13 = ca.MX.sym("a[1].x[3]")
    v21 = ca.MX.sym("a[2].x[1]")
    v22 = ca.MX.sym("a[2].x[2]")
    v23 = ca.MX.sym("a[2].x[3]")

    ref_model.alg_states = list(map(Variable, [v11, v12, v13, v21, v22, v23]))
    ref_model.equations = [v11 - 4, v12 - 5, v13 - 6, v21 - 3, v22 - 2, v23 - 1]

    assert_model_equivalent(ref_model, casadi_model)
    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_nested_equations_indexing():
    txt = """
        model A
            Real x[3];
            Real y[3];
        equation
            x = {4, 5, 6};
            y[:] = {3, 2, 1};
        end A;

        model Test
            A a[1];
        end Test;"""

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test")
    casadi_model.simplify({"expand_vectors": True})
    print(casadi_model)

    ref_model = Model()
    ax1 = ca.MX.sym("a[1].x[1]")
    ax2 = ca.MX.sym("a[1].x[2]")
    ax3 = ca.MX.sym("a[1].x[3]")
    ay1 = ca.MX.sym("a[1].y[1]")
    ay2 = ca.MX.sym("a[1].y[2]")
    ay3 = ca.MX.sym("a[1].y[3]")

    ref_model.alg_states = list(map(Variable, [ax1, ax2, ax3, ay1, ay2, ay3]))
    ref_model.equations = [ax1 - 4, ax2 - 5, ax3 - 6, ay1 - 3, ay2 - 2, ay3 - 1]

    assert_model_equivalent(ref_model, casadi_model)
    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_nested_equations_indexing_hard_2d():
    txt = """
        model A
            Real x[3];
        end A;

        model B
            A a[2];
        equation
            a[2].x = {3, 4, 5};
        end B;

        model Test
            B b;
        equation
            b.a[1].x = {6, 7, 8};
        end Test;"""

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test", {"expand_vectors": True})
    casadi_model.simplify({"expand_vectors": True})
    print(casadi_model)

    ref_model = Model()
    b1a1x1 = ca.MX.sym("b.a[1].x[1]")
    b1a1x2 = ca.MX.sym("b.a[1].x[2]")
    b1a1x3 = ca.MX.sym("b.a[1].x[3]")
    b1a2x1 = ca.MX.sym("b.a[2].x[1]")
    b1a2x2 = ca.MX.sym("b.a[2].x[2]")
    b1a2x3 = ca.MX.sym("b.a[2].x[3]")

    ref_model.alg_states = list(map(Variable, [b1a1x1, b1a1x2, b1a1x3, b1a2x1, b1a2x2, b1a2x3]))
    ref_model.equations = [
        b1a2x1 - 3,
        b1a2x2 - 4,
        b1a2x3 - 5,
        b1a1x1 - 6,
        b1a1x2 - 7,
        b1a1x3 - 8,
    ]

    assert_model_equivalent(ref_model, casadi_model)
    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_nested_equations_indexing_hard_3d():
    txt = """
        model A
            Real x[3];
        end A;

        model B
            A a[2];
        equation
            a[2].x = {3, 4, 5};
        end B;

        model Test
            B b[2];
        equation
            b[1].a[1].x = {6, 7, 8};
            b[2].a[1].x = {9, 8, 7};
        end Test;"""

    ast_tree = parser.parse(txt)
    with pytest.raises(AssertionError, match="Dimensions higher than two are not yet supported"):
        casadi_model = gen_casadi.generate(ast_tree, "Test", {"expand_vectors": True})
        casadi_model.simplify({"expand_vectors": True})

    return

    # This will be an interesting test case once we do decide to support dimensions higher
    # than two. The output should then be as follows.
    print(casadi_model)

    ref_model = Model()
    b1a1x1 = ca.MX.sym("b[1].a[1].x[1]")
    b1a1x2 = ca.MX.sym("b[1].a[1].x[2]")
    b1a1x3 = ca.MX.sym("b[1].a[1].x[3]")
    b2a1x1 = ca.MX.sym("b[2].a[1].x[1]")
    b2a1x2 = ca.MX.sym("b[2].a[1].x[2]")
    b2a1x3 = ca.MX.sym("b[2].a[1].x[3]")

    b1a2x1 = ca.MX.sym("b[1].a[2].x[1]")
    b1a2x2 = ca.MX.sym("b[1].a[2].x[2]")
    b1a2x3 = ca.MX.sym("b[1].a[2].x[3]")
    b2a2x1 = ca.MX.sym("b[2].a[2].x[1]")
    b2a2x2 = ca.MX.sym("b[2].a[2].x[2]")
    b2a2x3 = ca.MX.sym("b[2].a[2].x[3]")

    ref_model.alg_states = list(
        map(
            Variable,
            [
                b1a1x1,
                b1a1x2,
                b1a1x3,
                b2a1x1,
                b2a1x2,
                b2a1x3,
                b1a2x1,
                b1a2x2,
                b1a2x3,
                b2a2x1,
                b2a2x2,
                b2a2x3,
            ],
        )
    )
    ref_model.equations = [
        b1a2x1 - 3,
        b1a2x2 - 4,
        b1a2x3 - 5,
        b2a2x1 - 3,
        b2a2x2 - 4,
        b2a2x3 - 5,
        b1a1x1 - 6,
        b1a1x2 - 7,
        b1a1x3 - 8,
        b2a1x1 - 9,
        b2a1x2 - 8,
        b2a1x3 - 7,
    ]

    assert_model_equivalent(ref_model, casadi_model)
    assert_model_equivalent_numeric(ref_model, casadi_model)


def test_indexing_error():
    txt = """
            model Test
                Real x[3];
            equation
                x[4] = 1;
            end Test;"""

    ast_tree = parser.parse(txt)
    with pytest.raises(
        Exception,
        match=re.escape(
            "Index 4 of symbol x is out of bounds. Index should be in range "
            "[1,3] (Modelica uses 1-based indexing)."
        ),
    ):
        casadi_model = gen_casadi.generate(ast_tree, "Test")  # noqa: F841


def test_1based_indexing_error():
    txt = """
                    model Test
                        Real x[3];
                    equation
                        x[0] = 1;
                    end Test;"""

    ast_tree = parser.parse(txt)
    with pytest.raises(
        Exception,
        match=re.escape(
            "Index 0 of symbol x is out of bounds. Index should be in range "
            "[1,3] (Modelica uses 1-based indexing)."
        ),
    ):
        casadi_model = gen_casadi.generate(ast_tree, "Test")  # noqa: F841


def test_nested_indexing_error():
    txt = """
        model A
            Real x[3];
        end A;

        model Test
            A a[2];
        equation
            a[1].x[3] = 3;
            a[1].x[4] = 4;
        end Test;"""

    ast_tree = parser.parse(txt)
    with pytest.raises(
        Exception,
        match=re.escape(
            "Index 4 of symbol x in nested symbol a.x is out of bounds. "
            "Index should be in range [1,3] (Modelica uses 1-based indexing)."
        ),
    ):
        casadi_model = gen_casadi.generate(ast_tree, "Test")  # noqa: F841


def test_index_at_wrong_symbol_error():
    txt = """
        model A
            Real x[3];
        end A;

        model Test
            A a;
        equation
            a[1].x = 1;
            a[2].x = 2;
            a[3].x = 3;
        end Test;"""

    ast_tree = parser.parse(txt)
    with pytest.raises(
        Exception,
        match=re.escape(
            "Symbol a in nested symbol a.x was given an index of 1 "
            "but this symbol is not an array."
        ),
    ):
        casadi_model = gen_casadi.generate(ast_tree, "Test")  # noqa: F841


def test_2d_index_at_wrong_symbol_error():
    txt = """
        model A
            Real x[3];
        end A;

        model Test
            A a[2];
        equation
            a[1,1].x = 1;
        end Test;"""

    ast_tree = parser.parse(txt)
    with pytest.raises(
        Exception,
        match=re.escape(
            "Too many indices found for symbol a in nested symbol a.x, "
            "check if the symbol has the correct dimensions."
        ),
    ):
        casadi_model = gen_casadi.generate(ast_tree, "Test")  # noqa: F841


def test_nested_constants():
    txt = """
        package P1
          constant Real p = 1;
        end P1;

        model A
          parameter Real q = P1.p;
        end A;

        model Test
          A a1;
          A a2;
        end Test;"""

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test")

    ref_model = Model()
    q1 = ca.MX.sym("a1.q")
    q2 = ca.MX.sym("a2.q")

    # Per MLS spec, constant values are inlined during flattening.
    ref_model.parameters = list(map(Variable, [q1, q2]))
    ref_model.parameters[0].value = 1
    ref_model.parameters[1].value = 1

    assert_model_equivalent(ref_model, casadi_model)
    for p in casadi_model.parameters:
        assert float(p.value) == 1.0


def test_derivative_initialization():
    # The initial equation is encountered first, and should properly
    # initialize the corresponding symbol for the derivative.
    txt = """
        model A
          Real x[3], y;
        equation
          for i in 2:3 loop
            der(x[i]) = x[i] + y;
          end for;
        end A;

        model Test
          A a;

        initial equation
          der(a.x[2]) = 0.0;
        end Test;
        """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test")

    ref_model = Model()

    a_x = ca.MX.sym("a.x", 3)
    a_y = ca.MX.sym("a.y")
    der_a_x = ca.MX.sym("der(a.x)", 3)

    ref_model.alg_states = [Variable(a_y)]
    ref_model.states = [Variable(a_x)]
    ref_model.der_states = [Variable(der_a_x)]

    ref_model.initial_equations = [der_a_x[1]]
    ref_model.equations = [der_a_x[1:3] - (a_x[1:3] - a_y)]

    assert_model_equivalent(ref_model, casadi_model)


def test_expand_vectors_derivative_naming():
    txt = """
        model A
          Real x[2];
        end A;

        model Test
          A a[1];

        initial equation
          der(a[1].x[2]) = 0.0;
        end Test;
        """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "Test")
    casadi_model.simplify({"expand_vectors": True})

    der_names = [x.symbol.name() for x in casadi_model.der_states]

    assert der_names == ["der(a[1].x[1])", "der(a[1].x[2])"]


def test_unit_type():
    txt = """
        model A
          parameter Integer x = 1;
          parameter Real y = 1.0;
          parameter Real z = 1;
          parameter Integer w = 1.0;
        end A;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "A")

    assert isinstance(casadi_model.parameters[0].value, int)
    assert isinstance(casadi_model.parameters[1].value, float)
    assert isinstance(casadi_model.parameters[2].value, float)
    assert isinstance(casadi_model.parameters[3].value, int)


def test_unit_type_vector():
    txt = """
        model A
          parameter Integer x = 1;
          parameter Real y = 1.0;
          parameter Real z = 1;
          parameter Integer w = 1.0;
        end A;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "A")

    assert isinstance(casadi_model.parameters[0].value, int)
    assert isinstance(casadi_model.parameters[1].value, float)
    assert isinstance(casadi_model.parameters[2].value, float)
    assert isinstance(casadi_model.parameters[3].value, int)


def test_unit_type_array():
    txt = """
        model A
          parameter Integer x[2, 2] = {{1, 2}, {3, 4}};
          parameter Real y[2, 2] = {{1.0, 2.0}, {3.0, 4.0}};
        end A;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "A")
    casadi_model.simplify({"expand_vectors": True})

    for i in range(0, 4):
        assert isinstance(casadi_model.parameters[i].value, int)
    for i in range(4, 8):
        assert isinstance(casadi_model.parameters[i].value, float)


def test_iterative_simplification():
    compiler_options = {
        "eliminate_constant_assignments": True,
        "factor_and_simplify_equations": True,
        "replace_constant_expressions": True,
        "replace_constant_values": True,
        "detect_aliases": True,
        "iterative_simplification": True,
    }

    casadi_model = transfer_model(MODEL_DIR, "IterativeSimplification", compiler_options)

    assert 1 == len(casadi_model.equations)

    casadi_model.simplify(compiler_options)


def test_iterative_simplification_large():
    compiler_options = {
        "eliminate_constant_assignments": True,
        "factor_and_simplify_equations": True,
        "replace_constant_expressions": True,
        "replace_constant_values": True,
        "replace_parameter_expressions": True,
        "replace_parameter_values": True,
        "detect_aliases": True,
        "iterative_simplification": True,
    }

    casadi_model = transfer_model(MODEL_DIR, "IterativeSimplificationLarge", compiler_options)

    assert 12 == len(casadi_model.alg_states)

    casadi_model.simplify(compiler_options)


def test_expand_mx_shares_subexpressions():
    # 16 instructions when the expansion keeps the sharing, 130 when it does not.
    compiler_options = {"expand_vectors": True, "expand_mx": True}

    casadi_model = transfer_model(MODEL_DIR, "NestedFunctionCalls", compiler_options)

    assert casadi_model.dae_residual_function.n_instructions() < 50


def test_expand_mx_eliminates_common_subexpressions():
    # Each branch expands its own copy of square_plus(x): cse must leave nothing to merge.
    compiler_options = {"expand_vectors": True, "expand_mx": True}

    casadi_model = transfer_model(MODEL_DIR, "SharedBranchExpression", compiler_options)

    residual = ca.veccat(*casadi_model.equations)
    symbols = ca.symvar(residual)
    n_instructions = ca.Function("f", symbols, [residual]).n_instructions()
    assert ca.Function("f", symbols, [ca.cse(residual)]).n_instructions() == n_instructions


def test_signed_expression():
    """Test that both + and - prefix operators work in expressions"""
    txt = """
        model A
          parameter Integer iplus = +1;
          parameter Integer ineg = -iplus;
          parameter Real rplus = +1.0;
          parameter Real rneg = -1.0;
          parameter Real rboth = -1.0 - +1.0;
        end A;
    """

    ast_tree = parser.parse(txt)

    casadi_model = gen_casadi.generate(ast_tree, "A")
    print(casadi_model)

    iplus, ineg, rplus, rneg, rboth = casadi_model.parameters

    assert iplus.value == 1.0
    assert rplus.value == 1.0
    assert rneg.value == -1.0
    assert rboth.value == -2.0

    compiler_options = {"resolve_parameter_values": True}

    casadi_model.simplify(compiler_options)
    assert ineg.value == -1.0


def test_resolve_parameter_values_lists():
    """Test that `resolve_parameter_values` works for lists/arrays"""
    txt = """
        model A
          parameter Real metadata[5] = {1.0, 2.0, 3.0, 4.0, 5.0};

          parameter Real x = metadata[1];
          Real y(min=metadata[2], max=metadata[3], nominal=10.0);
          Real z(nominal=metadata[4]) = metadata[5];
        end A;
    """

    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "A")

    ref_model = Model()
    metadata = ca.MX.sym("metadata", 5)
    x = ca.MX.sym("x")
    y = ca.MX.sym("y")
    z = ca.MX.sym("z")

    ref_model.parameters = list(map(Variable, [metadata, x]))
    ref_model.alg_states = list(map(Variable, [y, z]))

    metadata_values = [1.0, 2.0, 3.0, 4.0, 5.0]
    ref_model.parameters[0].value = metadata_values

    ref_model.parameters[1].value = metadata[0]

    ref_model.alg_states[0].min = metadata[1]
    ref_model.alg_states[0].max = metadata[2]
    ref_model.alg_states[0].nominal = 10.0

    ref_model.alg_states[1].nominal = metadata[3]

    ref_model.equations = [z - metadata[4]]

    assert_model_equivalent(ref_model, casadi_model)

    # First replace just the parameter values in the metadata (_not_ in the equations)
    compiler_options = {"resolve_parameter_values": True}
    casadi_model.simplify(compiler_options)

    ref_model.parameters[1].value = metadata_values[0]
    ref_model.alg_states[0].min = metadata_values[1]
    ref_model.alg_states[0].max = metadata_values[2]
    ref_model.alg_states[1].nominal = metadata_values[3]

    assert_model_equivalent(ref_model, casadi_model)


def _write_lib_package(lib_dir, parameter_name):
    """Write a Lib package with a Base model declaring one named parameter"""
    os.makedirs(os.path.join(lib_dir, "Lib"), exist_ok=True)
    with open(os.path.join(lib_dir, "Lib", "package.mo"), "w") as f:
        f.write(
            "package Lib\n  model Base\n    parameter Real {} = 1.0;\n"
            "  end Base;\nend Lib;\n".format(parameter_name)
        )


def test_modelicapath_resolves_library(monkeypatch):
    """MODELICAPATH roots resolve classes even when library_folders is empty"""
    with tempfile.TemporaryDirectory() as model_dir, tempfile.TemporaryDirectory() as lib_dir:
        _write_lib_package(lib_dir, "x")
        with open(os.path.join(model_dir, "UsesLib.mo"), "w") as f:
            f.write("model UsesLib\n  extends Lib.Base;\nend UsesLib;\n")

        monkeypatch.delenv("MODELICAPATH", raising=False)
        with pytest.raises(ModelicaSemanticError, match="not found in scope"):
            transfer_model(model_dir, "UsesLib", {"library_folders": [], "cache": False})

        monkeypatch.setenv("MODELICAPATH", lib_dir)
        model = transfer_model(model_dir, "UsesLib", {"library_folders": [], "cache": False})
        assert [p.symbol.name() for p in model.parameters] == ["x"]


def test_modelicapath_option_precedes_env(monkeypatch):
    """A root given by the caller shadows a same-named library in the environment"""
    with (
        tempfile.TemporaryDirectory() as model_dir,
        tempfile.TemporaryDirectory() as option_dir,
        tempfile.TemporaryDirectory() as env_dir,
    ):
        _write_lib_package(option_dir, "fromOption")
        _write_lib_package(env_dir, "fromEnv")
        with open(os.path.join(model_dir, "UsesLib.mo"), "w") as f:
            f.write("model UsesLib\n  extends Lib.Base;\nend UsesLib;\n")

        monkeypatch.setenv("MODELICAPATH", env_dir)
        model = transfer_model(
            model_dir,
            "UsesLib",
            {"library_folders": [], "cache": False, "modelicapath": option_dir},
        )
        assert [p.symbol.name() for p in model.parameters] == ["fromOption"]


def test_model_folder_class_shadows_modelicapath(monkeypatch):
    """A model-folder class shadows a same-named MODELICAPATH library (MLS 13.3).

    MODELICAPATH is consulted only on a miss against the directly-loaded files, so
    the library stub is replaced outright rather than merged with the explicit
    class. Same rule the compiler tool applies to positional files.
    """
    with tempfile.TemporaryDirectory() as model_dir, tempfile.TemporaryDirectory() as lib_dir:
        os.makedirs(os.path.join(lib_dir, "Lib"))
        with open(os.path.join(lib_dir, "Lib", "package.mo"), "w") as f:
            f.write(
                "package Lib\n"
                "  model Base\n    parameter Real fromLibrary = 1.0;\n  end Base;\n"
                "  model Extra\n    parameter Real libraryOnly = 1.0;\n  end Extra;\n"
                "end Lib;\n"
            )
        # A package of the same top-level name, declaring Base but no Extra
        with open(os.path.join(model_dir, "Lib.mo"), "w") as f:
            f.write(
                "package Lib\n  model Base\n    parameter Real fromModelFolder = 1.0;\n"
                "  end Base;\nend Lib;\n"
            )
        with open(os.path.join(model_dir, "UsesBase.mo"), "w") as f:
            f.write("model UsesBase\n  extends Lib.Base;\nend UsesBase;\n")
        with open(os.path.join(model_dir, "UsesExtra.mo"), "w") as f:
            f.write("model UsesExtra\n  extends Lib.Extra;\nend UsesExtra;\n")

        monkeypatch.setenv("MODELICAPATH", lib_dir)
        options = {"library_folders": [], "cache": False}
        model = transfer_model(model_dir, "UsesBase", options)
        assert [p.symbol.name() for p in model.parameters] == ["fromModelFolder"]

        # The library's Lib is shadowed whole, so its Extra is not reachable either
        with pytest.raises(ModelicaSemanticError, match="not found in scope"):
            transfer_model(model_dir, "UsesExtra", options)


def test_function_dedup_name_dot_free():
    """A function short-class-definition local to a component's class, shared by
    multiple component instances, gets one CasADi Function under a dot-free,
    class-relative name -- not a per-instance-path name."""
    txt = """
    function G
        input Real x;
        output Real y;
    algorithm
        y := x * 2;
    end G;

    model Branch
        function f = G;
        Real a;
        Real b;
    equation
        a = f(b);
    end Branch;

    model M
        Branch b1;
        Branch b2;
    end M;
    """
    ast_tree = parser.parse(txt)
    flat_tree = tree.flatten(ast_tree, ast.ComponentRef.from_string("M"))
    generator = gen_casadi.Generator(flat_tree, "M", _merge_default_options(None))
    gen_casadi.GeneratorWalker().walk(generator, flat_tree)

    assert list(generator.functions.keys()) == ["Branch.f"]
    (func,) = generator.functions.values()
    assert func.name() == "Branch_f"


@pytest.mark.parametrize(
    "call, expected",
    [
        ("asin(x)", math.asin(0.5)),
        ("acos(x)", math.acos(0.5)),
        ("atan(x)", math.atan(0.5)),
        ("atan2(x, z)", math.atan2(0.5, 2.5)),
        ("atan2(z, -x)", math.atan2(2.5, -0.5)),
    ],
)
def test_inverse_trigonometric_functions(call, expected):
    """The inverse trigonometric functions of MLS 3.7, 3.7.3 have other names in CasADi."""
    txt = f"""
        model InverseTrig
          parameter Real x;
          parameter Real z;
          Real y(nominal = {call});
        equation
          y = x;
        end InverseTrig;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "InverseTrig")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    parameters = {p.symbol.name(): p.symbol for p in casadi_model.parameters}
    F = ca.Function("f", [parameters["x"], parameters["z"]], [ca.MX(y.nominal)])
    assert float(F(0.5, 2.5)) == pytest.approx(expected, rel=1e-14)


def test_atan2_elementwise():
    """atan2 of two arrays is elementwise."""
    txt = """
        model Atan2Arrays
          parameter Real x[2];
          parameter Real z[2];
          Real y[2](nominal = atan2(x, z));
        equation
          y = x;
        end Atan2Arrays;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "Atan2Arrays")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    parameters = {p.symbol.name(): p.symbol for p in casadi_model.parameters}
    F = ca.Function("f", [parameters["x"], parameters["z"]], [ca.MX(y.nominal)])
    np.testing.assert_allclose(
        np.array(F(ca.DM([1, 2]), ca.DM([3, -4]))).flatten(), [math.atan2(1, 3), math.atan2(2, -4)]
    )


@pytest.mark.parametrize(
    "declaration, literal, expected",
    [
        ("y[2, 2]", "{{1, 2}, {3, 4}}", [[1, 3], [2, 4]]),
        ("y[3, 2]", "{{1, 2, 3}, {4, 5, 6}}", [[1, 4], [2, 5], [3, 6]]),
        ("y[3, 1]", "{{1, 2, 3}}", [[1], [2], [3]]),
        # An element that is an expression rather than a number
        ("y[2, 2]", "{{1 + 1, 2}, {3, 4}}", [[2, 3], [2, 4]]),
        ("y[2, 2]", "{{2 * 3, -2}, {3, 4.5}}", [[6, 3], [-2, 4.5]]),
    ],
)
def test_transpose_of_matrix_literal(declaration, literal, expected):
    """transpose() of a matrix literal swaps its rows and columns."""
    txt = f"""
        model M
          Real {declaration};
        equation
          y = transpose({literal});
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    F = ca.Function("f", [y.symbol], casadi_model.equations)
    np.testing.assert_array_equal(-np.array(F(ca.DM.zeros(y.symbol.sparsity()))), expected)


def test_transpose_of_matrix_literal_in_binding():
    """transpose() of a matrix literal gives a binding its value and its inferred dimensions."""
    txt = """
        model M
          parameter Real B[:, :] = transpose({{1, 2}, {3, 4}, {5, 6}});
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    (B,) = casadi_model.parameters
    assert B.symbol.shape == (2, 3)
    np.testing.assert_array_equal(np.array(B.value), [[1, 3, 5], [2, 4, 6]])


def test_cat_of_matrix_literals():
    """cat() along the first dimension stacks the rows of matrix literals (MLS 10.4.2)."""
    txt = """
        model M
          Real y[2, 2];
        equation
          y = cat(1, {{1, 2}}, {{3, 4}});
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    F = ca.Function("f", [y.symbol], casadi_model.equations)
    np.testing.assert_array_equal(np.array(F(ca.DM.zeros(2, 2))), [[-1, -2], [-3, -4]])


def _rhs_value(declaration, rhs):
    """Compile `y = rhs` and return the value of rhs for x = {5, 7} and A = {{11, 12}, {13, 14}}."""
    txt = f"""
        model M
          parameter Real x[2];
          parameter Real A[2, 2];
          Real {declaration};
        equation
          y = {rhs};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    values = {"x": ca.DM([5, 7]), "A": ca.DM([[11, 12], [13, 14]])}
    parameters = [p.symbol for p in casadi_model.parameters]
    F = ca.Function("f", [y.symbol] + parameters, casadi_model.equations)
    residual = F(ca.DM.zeros(y.symbol.sparsity()), *[values[p.name()] for p in parameters])
    return -np.array(residual)


@pytest.mark.parametrize(
    "declaration, rhs, expected",
    [
        ("y[2, 2]", "cat(1, {{1, 2}, {3, 4}})", [[1, 2], [3, 4]]),
        ("y[3, 2]", "cat(1, A, {{3, 4}})", [[11, 12], [13, 14], [3, 4]]),
        ("y[3, 2]", "cat(1, {{3, 4}}, A)", [[3, 4], [11, 12], [13, 14]]),
        ("y[4]", "cat(1, {1, 2}, {3, 4})", [[1], [2], [3], [4]]),
        ("y[4]", "cat(1, x, {3, 4})", [[5], [7], [3], [4]]),
    ],
)
def test_cat_of_literals_and_variables(declaration, rhs, expected):
    """cat() takes matrix literals of several rows, next to matrices, and vectors as before."""
    np.testing.assert_array_equal(_rhs_value(declaration, rhs), expected)


def test_cat_of_rows_of_different_length():
    """cat() along the first dimension needs rows of the same length (MLS 10.4.2)."""
    with pytest.raises(RuntimeError):
        _rhs_value("y[3]", "cat(1, {{1, 2}}, {{3}})")


@pytest.mark.parametrize(
    "rhs, expected",
    [
        ("diagonal(x)", [[5, 0], [0, 7]]),
        ("diagonal(2 * x)", [[10, 0], [0, 14]]),
        ("diagonal(A[1, :])", [[11, 0], [0, 12]]),
        ("diagonal({1, 2})", [[1, 0], [0, 2]]),
        ("diagonal(x) * diagonal({1, 2})", [[5, 0], [0, 14]]),
    ],
)
def test_diagonal_of_vector_expression(rhs, expected):
    """diagonal() of a vector, literal or not, gives the matrix with it on the diagonal."""
    np.testing.assert_array_equal(_rhs_value("y[2, 2]", rhs), expected)


@pytest.mark.parametrize(
    "declaration, rhs",
    [
        ("y[2]", "diagonal(A)"),
        ("y[2, 2]", "diagonal(A)"),
        ("y[4, 4]", "diagonal({{1, 2}, {3, 4}})"),
    ],
)
def test_diagonal_of_matrix(declaration, rhs):
    """diagonal() takes a vector: a matrix is an error, not the source of its own diagonal."""
    with pytest.raises(ValueError, match="must be a vector"):
        _rhs_value(declaration, rhs)


def _der_value(declaration, equation):
    """Compile an equation `y = der(...)` and return the value of the derivative."""
    txt = f"""
        model M
          parameter Real p;
          parameter Real q[2];
          Real x;
          Real z;
          Real v[2];
          Real w[2];
          Real A[2, 2];
          Real {declaration};
        equation
          {equation};
        end M;
    """
    values = {
        "p": 3,
        "q": [4, 5],
        "x": 2,
        "z": 7,
        "v": [11, 13],
        "w": [17, 19],
        "time": 29,
        "der(x)": 0.5,
        "der(z)": 0.25,
        "der(v)": [0.1, 0.2],
        "der(w)": [0.3, 0.4],
        "A": [[1, 2], [3, 4]],
        "der(A)": [[1, 10], [100, 1000]],
    }
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    residual = ca.vertcat(*casadi_model.equations)
    symbols = ca.symvar(residual)
    F = ca.Function("f", symbols, [residual])
    y = next(s for s in symbols if s.name() == "y")
    values["y"] = ca.DM.zeros(y.sparsity())
    return -np.array(F(*[ca.DM(values[s.name()]) for s in symbols])).flatten()


@pytest.mark.parametrize(
    "declaration, equation, expected",
    [
        # Several states, also outside the first element of a vector expression
        ("y[2]", "y = der(cat(1, x, z))", [0.5, 0.25]),
        ("y[2]", "y = der(cat(1, 2 * x, 3 * z))", [1.0, 0.75]),
        ("y[3]", "y = der(cat(1, x, v))", [0.5, 0.1, 0.2]),
        ("y[2]", "y = der(v + w)", [0.4, 0.6]),
        ("y[2]", "y = der(v .* w)", [0.1 * 17 + 11 * 0.3, 0.2 * 19 + 13 * 0.4]),
        # An element of an array that is not its first
        ("y", "y = der(2 * v[2])", [0.4]),
        ("y", "y = der(v[2] * v[2])", [2 * 13 * 0.2]),
        ("y", "y = der(v[2] * x)", [0.2 * 2 + 13 * 0.5]),
        ("y", "y = der(v[1] * w[2])", [0.1 * 19 + 11 * 0.4]),
        # In a for-equation
        (
            "y[2]",
            "for i in 1:2 loop y[i] = der(v[i] * x); end for",
            [0.1 * 2 + 11 * 0.5, 0.2 * 2 + 13 * 0.5],
        ),
    ],
)
def test_der_of_expression_of_several_states(declaration, equation, expected):
    """der() of an expression differentiates every state that it depends on."""
    np.testing.assert_allclose(_der_value(declaration, equation), expected)


@pytest.mark.parametrize(
    "declaration, equation, expected",
    [
        ("y", "y = der(p)", [0]),
        ("y[2]", "y = der(q)", [0, 0]),
        ("y", "y = der(q[2])", [0]),
        ("y", "y = der(p * x)", [3 * 0.5]),
        ("y", "y = der(q[2] * x)", [5 * 0.5]),
        ("y[2]", "y = der(q .* v)", [4 * 0.1, 5 * 0.2]),
        ("y[2]", "y = der(cat(1, x, p))", [0.5, 0]),
        ("y", "y = der(time)", [1]),
        ("y", "y = der(time * x)", [2 + 29 * 0.5]),
        ("y[2]", "y = der(p * v + time * w)", [3 * 0.1 + 17 + 29 * 0.3, 3 * 0.2 + 19 + 29 * 0.4]),
    ],
)
def test_der_of_expression_of_parameters_and_time(declaration, equation, expected):
    """A parameter or constant has derivative zero, and time has derivative one (MLS 3.7.4)."""
    np.testing.assert_allclose(_der_value(declaration, equation), expected)


@pytest.mark.parametrize(
    "declaration, equation, expected",
    [
        ("y[2, 2]", "y = der(2 * A)", [2, 20, 200, 2000]),
        ("y[2]", "y = der(A * v)", [141.5, 14101.1]),
        ("y", "y = der(A[1, 2] * x)", [10 * 2 + 2 * 0.5]),
        ("y[2]", "y = der(A[:, 2])", [10, 1000]),
    ],
    ids=["matrix", "matrix_times_vector", "element", "column"],
)
def test_der_of_matrix_expression(declaration, equation, expected):
    """der() of an expression of a matrix has the shape of the expression."""
    np.testing.assert_allclose(_der_value(declaration, equation), expected)


def test_der_of_parameter_adds_no_variable():
    """der() of an expression of a parameter leaves the model with its own variables only."""
    txt = """
        model M
          parameter Real p;
          Real x;
        equation
          der(p * x) = 1;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    assert [v.symbol.name() for v in casadi_model.der_states] == ["der(x)"]
    assert [v.symbol.name() for v in casadi_model.parameters] == ["p"]
    # Fails on a symbol that is not a variable of the model, as der(p) was
    assert casadi_model.dae_residual_function.n_out() == 1


@pytest.mark.parametrize(
    "expression, a_is_state",
    [("if a > 0 then z else 2 * z", False), ("if a > 0 then a * z else 2 * z", True)],
    ids=["condition_only", "condition_and_value"],
)
def test_simplify_differentiated_state_with_condition(expression, a_is_state):
    """Eliminating a differentiated state differentiates only what its derivative uses.

    A variable that only occurs in a condition stays algebraic: its derivative would be a
    state derivative that no equation determines.
    """
    txt = f"""
        model M
          Real _xe;
          Real z;
          Real w;
          Real a;
          Real y;
        equation
          _xe = {expression};
          der(_xe) = y;
          der(z) = 1;
          der(w) = 2;
          a = z + w;
        end M;
    """
    options = {"expand_mx": True, "eliminable_variable_expression": r"_\w+"}
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", options)
    casadi_model.simplify(options)

    states = [v.symbol.name() for v in casadi_model.states]
    der_states = [v.symbol.name() for v in casadi_model.der_states]
    alg_states = [v.symbol.name() for v in casadi_model.alg_states]
    assert ("a" in states) == a_is_state
    assert ("a" in alg_states) != a_is_state
    assert der_states == [f"der({name})" for name in states]

    in_equations = {s.name() for s in ca.symvar(ca.vertcat(*casadi_model.equations))}
    assert set(der_states) <= in_equations


def test_simplify_differentiated_vector_state():
    """Eliminating a differentiated state also works when the states are vectors."""
    txt = """
        model M
          Real _xe[2];
          Real z[2];
          Real y[2];
        equation
          _xe = 2 * z;
          der(_xe) = y;
          der(z) = {1, 2};
        end M;
    """
    options = {"expand_mx": True, "eliminable_variable_expression": r"_\w+"}
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", options)
    casadi_model.simplify(options)

    assert [v.symbol.name() for v in casadi_model.states] == ["z"]
    (der_z,) = [v.symbol for v in casadi_model.der_states]
    (y,) = [v.symbol for v in casadi_model.alg_states]
    F = ca.Function("f", [der_z, y], [ca.vertcat(*casadi_model.equations)])
    # y = der(_xe) = 2 * der(z), and der(z) = {1, 2}
    np.testing.assert_array_equal(np.array(F(ca.DM([1, 2]), ca.DM([2, 4]))).flatten(), 0)


def _residuals(casadi_model, parameters):
    """Return the equation residuals with the unknowns 0 and the given parameter values."""
    variables = casadi_model.alg_states + casadi_model.parameters
    F = ca.Function("f", [v.symbol for v in variables], casadi_model.equations)
    values = [parameters.get(v.symbol.name(), ca.DM.zeros(*v.symbol.shape)) for v in variables]
    return np.concatenate([np.array(r).flatten() for r in F.call(values)])


@pytest.mark.parametrize("unroll_loops", [False, True])
@pytest.mark.parametrize(
    "range_, expected",
    [
        ("3:-1:1", [-3, -2, -1]),
        ("m - 1:m", [-2, -3]),
        ("1:m - 1:3", [-1, -3]),
    ],
)
def test_for_equation_range(range_, expected, unroll_loops):
    """A for-equation runs over the elements of its range (MLS 10.4.3), whatever the bounds."""
    txt = f"""
        model M
          parameter Integer m = 3;
          Real y[3];
        equation
          for i in {range_} loop
            y[i] = i;
          end for;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    np.testing.assert_array_equal(_residuals(casadi_model, {"m": ca.DM(3)}), expected)


@pytest.mark.parametrize("unroll_loops", [False, True])
def test_for_equation_step_past_stop(unroll_loops):
    """A for-equation stops at the last element of the range that is within its stop."""
    txt = """
        model M
          Real y[3];
        equation
          for i in 1:2:4 loop
            y[i] = i;
          end for;
          y[2] = 0;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    np.testing.assert_array_equal(_residuals(casadi_model, {}), [-1, -3, 0])


@pytest.mark.parametrize("unroll_loops", [False, True])
@pytest.mark.parametrize(
    "range_, expected",
    [
        ("0.0:0.5:1.0", [0, 0.5, 1]),
        # (0.3 - 0.0) / 0.1 is just below 3
        ("0.0:0.1:0.3", [0, 0.1, 0.2]),
        ("dt:dt:2 * dt", [0.25, 0.5]),
    ],
    ids=["real", "rounding", "parameter"],
)
def test_for_equation_real_range(range_, expected, unroll_loops):
    """A for-equation over a Real range gives the iterator the Real elements (MLS 10.4.3)."""
    txt = f"""
        model M
          parameter Real dt = 0.25;
          Real y;
        equation
          for t in {range_} loop
            y = t;
          end for;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    np.testing.assert_allclose(_residuals(casadi_model, {"dt": ca.DM(0.25)}), -np.array(expected))


@pytest.mark.parametrize("member", ["", "parameter Integer j = 3;"], ids=["plain", "hides_member"])
@pytest.mark.parametrize("range_", ["1:j", "1:j + 1"], ids=["iterator", "expression"])
def test_for_equation_range_with_outer_iterator_rejected(range_, member):
    """A range that depends on the iterator of an enclosing loop is reported as unsupported.

    The iterator hides a member of the same name (MLS 11.2.2), whose value is not the bound.
    """
    txt = f"""
        model M
          {member}
          Real y[2];
        equation
          for j in 1:2 loop
            for i in {range_} loop
              y[i] = j;
            end for;
          end for;
        end M;
    """
    with pytest.raises(NotImplementedError, match="iterator i"):
        gen_casadi.generate(parser.parse(txt), "M")


def test_for_equation_zero_step():
    """A zero step is rejected in the generator like it is while flattening."""
    txt = "model M Real y[3]; equation for i in 1:0:3 loop y[i] = i; end for; end M;"
    with pytest.raises(tree.ModelicaSemanticError, match="step must not be zero"):
        gen_casadi.generate(parser.parse(txt), "M")


@pytest.mark.parametrize(
    "range_",
    ["1:k", "1:undeclared", "k", "1:(if k > 0 then 2 else 3)"],
    ids=["no_value", "undeclared", "not_a_range", "if_expression"],
)
def test_for_equation_range_without_value(range_):
    """A range the generator cannot evaluate is reported by the name of its iterator."""
    txt = f"""
        model M
          parameter Integer k;
          Real y[2];
        equation
          for i in {range_} loop
            y[i] = i;
          end for;
        end M;
    """
    with pytest.raises(NotImplementedError, match="iterator i"):
        gen_casadi.generate(parser.parse(txt), "M")


@pytest.mark.parametrize("unroll_loops", [False, True])
def test_for_equation_empty_range(unroll_loops):
    """A for-equation over an empty range with an indexed body compiles to no equations."""
    txt = """
        model ForEmpty
          parameter Integer n = 1;
          Real x[2];
        equation
          for i in 1:n - 1 loop
            x[i + 1] = x[i];
          end for;
          x = {1, 2};
        end ForEmpty;
    """
    casadi_model = gen_casadi.generate(
        parser.parse(txt), "ForEmpty", {"unroll_loops": unroll_loops}
    )
    assert len(casadi_model.equations) == 1


@pytest.mark.parametrize("unroll_loops", [False, True])
def test_for_equation_empty_range_with_delay(unroll_loops):
    """A delay in the body of a for-equation over an empty range adds no delay to the model."""
    txt = """
        model ForEmpty
          parameter Integer n = 1;
          Real x[2];
        equation
          for i in 1:n - 1 loop
            x[i + 1] = delay(x[i + 1], 1);
          end for;
          x = {1, 2};
        end ForEmpty;
    """
    casadi_model = gen_casadi.generate(
        parser.parse(txt), "ForEmpty", {"unroll_loops": unroll_loops}
    )
    assert len(casadi_model.equations) == 1
    assert casadi_model.delay_states == []
    assert casadi_model.delay_arguments == []
    assert casadi_model.inputs == []
    assert casadi_model.delay_arguments_function.n_out() == 0


@pytest.mark.parametrize(
    "declaration, equation, expected",
    [
        ("y[3]", "y = x[1:2:5]", [-10, -30, -50]),
        ("y[3]", "y = x[5:-2:1]", [-50, -30, -10]),
        ("y[3]", "y = x[6:-1:4]", [-60, -50, -40]),
        ("y[3]", "y = x[m:-1:1]", [-30, -20, -10]),
        ("y[3]", "y[3:-1:1] = x[1:3]", [-10, -20, -30]),
    ],
    ids=["step", "down_to_first", "down", "parameter", "left_hand_side"],
)
def test_array_slice_with_step(declaration, equation, expected):
    """A slice with a step, also a negative one, takes the elements of its range (MLS 10.5)."""
    txt = f"""
        model M
          parameter Integer m = 3;
          parameter Real x[6];
          Real {declaration};
        equation
          {equation};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    x = ca.DM([10, 20, 30, 40, 50, 60])
    np.testing.assert_array_equal(_residuals(casadi_model, {"x": x, "m": ca.DM(3)}), expected)


def test_array_of_component_refs_in_modification():
    """Array literal elements that are component references compile (issue #353)."""
    txt = """
        model ArrayOfRefs
          parameter Real x[2] = {1, 2};
          Real y[2](min = {x[1], x[2]});
        equation
          y = x;
        end ArrayOfRefs;
    """
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ArrayOfRefs")

    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [y.min])
    np.testing.assert_array_equal(np.array(F(ca.DM([3, 4]))).flatten(), [3.0, 4.0])


def test_for_array_in_modification():
    """Array constructor {expr for i in range} in a modification compiles (issue #353)."""
    with open(os.path.join(MODEL_DIR, "ForArrayModification.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(ast_tree, "ForArrayModification")

    H_var = next(v for v in casadi_model.alg_states if v.symbol.name().startswith("H"))
    H_b = next(p for p in casadi_model.parameters if p.symbol.name().startswith("H_b"))

    # min has 5 elements: 1 from first literal array, 3 from constructor, 1 from last
    min_expr = H_var.min
    assert min_expr.shape == (5, 1)

    H_b_vals = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    F = ca.Function("f", [H_b.symbol], [min_expr])
    result = np.array(F(ca.DM(H_b_vals))).flatten()

    expected = [max(H_b_vals[:2]), *(max(H_b_vals[i : i + 3]) for i in range(3)), max(H_b_vals[3:])]
    np.testing.assert_array_equal(result, expected)


def test_min_max_product_of_vector():
    """min, max and product of an array reduce it to a scalar (MLS 10.3.4)."""
    txt = """
        model M
          parameter Real x[3];
          Real a;
          Real b;
          Real c;
        equation
          a = min(x);
          b = max(x);
          c = product(x);
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    unknowns = [v.symbol for v in casadi_model.alg_states]
    F = ca.Function("f", [x.symbol, *unknowns], casadi_model.equations)
    assert [float(r) for r in F(ca.DM([1, 2, 3]), 0, 0, 0)] == [-1.0, -3.0, -6.0]


@pytest.mark.parametrize("op, expected", [("product", 24), ("min", 1), ("max", 4)])
def test_reduction_of_matrix(op, expected):
    """A reduction of a matrix runs over all its elements and gives a scalar (MLS 10.3.4)."""
    txt = f"""
        model M
          parameter Real A[2, 2];
          Real y;
        equation
          y = {op}(A);
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    A = next(p for p in casadi_model.parameters if p.symbol.name() == "A")
    F = ca.Function("f", [y.symbol, A.symbol], casadi_model.equations)
    assert float(F(0, ca.DM([[1, 2], [3, 4]]))) == -expected


@pytest.mark.parametrize(
    "op, expected",
    [("sum", 0.0), ("product", 1.0), ("min", sys.float_info.max), ("max", -sys.float_info.max)],
)
def test_reduction_of_empty_array(op, expected):
    """A reduction of an empty array gives the result of MLS 3.7, table 10.3."""
    txt = f"""
        model M
          parameter Real x[0];
          Real y;
        equation
          y = {op}(x);
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    F = ca.Function("f", [y.symbol], casadi_model.equations)
    assert float(F(0)) == -expected


def test_sum_of_array_literal():
    """sum() of an array literal reduces its elements (MLS 10.3.4)."""
    ast_tree = parser.parse(
        """
    model SumLiteral
        parameter Real x[3] = {1, 2, 3};
        Real y(min = sum({x[1], 2 * x[2], x[3]}));
    equation
        y = x[1];
    end SumLiteral;"""
    )
    casadi_model = gen_casadi.generate(ast_tree, "SumLiteral")

    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [y.min])
    assert float(F(ca.DM([1, 2, 3]))) == 8.0


def test_min_max_product_of_array_literal():
    """min, max and product of an array literal compile to scalars (MLS 10.3.4)."""
    ast_tree = parser.parse(
        """
    model ArrayReductions
        parameter Real x[3] = {1, 2, 3};
        Real a(min = min({x[2], x[3]}));
        Real b(min = max({x[1], x[2]}));
        Real c(min = product({x[1], x[2], x[3]}));
    equation
        a = x[1];
        b = x[1];
        c = x[1];
    end ArrayReductions;"""
    )
    casadi_model = gen_casadi.generate(ast_tree, "ArrayReductions")

    states = {v.symbol.name(): v for v in casadi_model.alg_states}
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [states[n].min for n in ("a", "b", "c")])
    assert [float(v) for v in F(ca.DM([1, 2, 3]))] == [2.0, 2.0, 6.0]


def test_array_literal_in_der():
    """der() of an array literal of states is the vector of their derivatives."""
    txt = """
        model M
          Real x[2];
          Real y[2];
        equation
          y = der({x[1], 2 * x[2]});
          der(x) = x;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    der_x = next(v for v in casadi_model.der_states if v.symbol.name() == "der(x)")
    F = ca.Function("f", [y.symbol, der_x.symbol], [casadi_model.equations[0]])
    np.testing.assert_array_equal(np.array(F(ca.DM.zeros(2), ca.DM([1, 2]))).flatten(), [-1, -4])


def test_array_literal_in_not():
    """not of an array literal of Booleans negates each element."""
    txt = """
        model M
          parameter Boolean b[2];
          Boolean y[2];
        equation
          y = not {b[1], b[2]};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    b = next(p for p in casadi_model.parameters if p.symbol.name() == "b")
    F = ca.Function("f", [y.symbol, b.symbol], casadi_model.equations)
    np.testing.assert_array_equal(np.array(F(ca.DM.zeros(2), ca.DM([1, 0]))).flatten(), [0, -1])


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 * {x[1], x[2], x[3]}", [2, 4, 6]),
        ("{x[1], x[2], x[3]} / 2", [0.5, 1, 1.5]),
        ("{x[1], x[2], x[3]} + {1, 2, 3}", [2, 4, 6]),
        ("-{x[1], x[2], x[3]}", [-1, -2, -3]),
        ("sin({0 * x[1], 0 * x[2], 0 * x[3]})", [0, 0, 0]),
        ("2 * {x[i] for i in 1:3}", [2, 4, 6]),
        ("{x[i] for i in 1:3} + {i for i in 1:3}", [2, 4, 6]),
        ("{i for i in 1:3} .* {x[i] for i in 1:3}", [1, 4, 9]),
        ("fmax({x[1], x[2], x[3]}, {2, 2, 2})", [2, 2, 3]),
    ],
)
def test_array_literal_in_arithmetic(expression, expected):
    """Array constructors with and without iterators are operands like any other array."""
    txt = f"""
        model ArrayArithmetic
          parameter Real x[3];
          Real y[3](min = {expression});
        equation
          y = x;
        end ArrayArithmetic;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "ArrayArithmetic")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [ca.MX(y.min)])
    np.testing.assert_allclose(np.array(F(ca.DM([1, 2, 3]))).flatten(), expected)


def test_unary_plus_keeps_3d_literal():
    """Unary plus leaves a literal as it is, so a 3D attribute still expands by element."""
    txt = "model M Real y[1, 1, 2](min = +{{{1, 2}}}); end M;"
    options = {"expand_vectors": True}
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", options)
    casadi_model.simplify(options)
    assert [v.min for v in casadi_model.alg_states] == [1, 2]


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 * {{x[1], x[2]}, {3, 4}}", [[2, 4], [6, 8]]),
        ("transpose({{x[1], x[2]}, {3, 4}})", [[1, 3], [2, 4]]),
    ],
    ids=["scale", "transpose"],
)
def test_matrix_literal_in_arithmetic(expression, expected):
    """A nested array literal is a matrix: its inner arrays are the rows."""
    txt = f"""
        model MatrixArithmetic
          parameter Real x[2];
          Real y[2, 2](min = {expression});
        equation
          y = fill(0.0, 2, 2);
        end MatrixArithmetic;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "MatrixArithmetic")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [ca.MX(y.min)])
    np.testing.assert_array_equal(np.array(F(ca.DM([1, 2]))), expected)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("Real y[3]; equation y = {x[1], x[2], x[3]};", [-1, -2, -3]),
        ("Real y[2, 2]; equation y = {{x[1], 0}, {0, x[2]}};", [-1, 0, 0, -2]),
    ],
    ids=["vector", "matrix"],
)
def test_array_literal_of_component_refs_in_equation(model, expected):
    """An array literal of symbolic elements is a valid side of an equation."""
    txt = f"model M parameter Real x[3]; {model} end M;"
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [y.symbol, x.symbol], casadi_model.equations)
    residual = F(ca.DM.zeros(*y.symbol.shape), ca.DM([1, 2, 3]))
    np.testing.assert_array_equal(np.array(residual).flatten(), expected)


@pytest.mark.parametrize(
    "literal",
    ["{A, A}", "{{{x[1], 2 * x[1]}, {x[2], 1}}}", "{{x, x}}", "2 * {{{1, 2}, {3, 4}}}"],
    ids=["matrices", "nested", "row_of_vectors", "numbers"],
)
def test_array_literal_of_three_dimensions_rejected(literal):
    """An array literal with three dimensions is reported, whichever way it is written."""
    txt = f"""
        model M
          parameter Real A[2, 2];
          parameter Real x[2];
          Real y[4, 2];
        equation
          y = {literal};
        end M;
    """
    with pytest.raises(NotImplementedError, match="more than two dimensions"):
        gen_casadi.generate(parser.parse(txt), "M")


@pytest.mark.parametrize(
    "literal, expected",
    [
        ("{x, x}", [[1, 2], [1, 2]]),
        ("{x, {3, 4}}", [[1, 2], [3, 4]]),
        ("2 * {x, x}", [[2, 4], [2, 4]]),
    ],
    ids=["vectors", "mixed", "arithmetic"],
)
def test_array_literal_of_vectors(literal, expected):
    """An array literal of vectors is a matrix with the vectors as its rows (MLS 10.4.1)."""
    txt = f"model M parameter Real x[2]; Real y[2, 2]; equation y = {literal}; end M;"
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [y.symbol, x.symbol], casadi_model.equations)
    np.testing.assert_array_equal(
        np.array(F(ca.DM.zeros(2, 2), ca.DM([1, 2]))), -np.array(expected)
    )


def test_array_literal_in_attribute():
    """An array literal of symbolic elements as an attribute reaches the variable metadata."""
    txt = """
        model M
          parameter Real x[2];
          Real y[2](min = {x[1], x[2]}, nominal = {2 * x[1], 2 * x[2]});
        equation
          y = x;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    alg_states = casadi_model.variable_metadata_function(ca.DM([1, 2]))[1]
    attributes = dict(zip(CASADI_ATTRIBUTES, np.array(alg_states).T))
    np.testing.assert_array_equal(attributes["min"], [1, 2])
    np.testing.assert_array_equal(attributes["nominal"], [2, 4])


def test_array_literal_of_expressions_in_attribute():
    """An array literal whose elements are array expressions is an attribute matrix."""
    txt = """
        model M
          parameter Real p;
          Real y[2, 2](min = {fill(p, 2), fill(2.0, 2)});
        equation
          y = zeros(2, 2);
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    alg_states = casadi_model.variable_metadata_function(1)[1]
    attributes = dict(zip(CASADI_ATTRIBUTES, np.array(alg_states).T))
    np.testing.assert_array_equal(attributes["min"], [1, 2, 1, 2])


@pytest.mark.parametrize(
    "declaration, expected",
    [
        ("Real y[2](min = {x, 2 * x})", ["x", "(2.*x)"]),
        ("Real y[1, 2](min = {{x, 2 * x}})", ["x", "(2.*x)"]),
        ("Real y[1, 1, 2](min = {{{x, 2 * x}}})", ["x", "(2.*x)"]),
        (
            "model C parameter Real x; Real y[1, 1, 2](min = {{{x, 2 * x}}}); end C; C c",
            ["c.x", "(2.*c.x)"],
        ),
    ],
    ids=["vector", "matrix", "3d", "nested_3d"],
)
def test_array_literal_in_attribute_expanded(declaration, expected):
    """An array literal of symbolic elements as an attribute is split by vector expansion."""
    txt = f"model M parameter Real x; {declaration}; end M;"
    options = {"expand_vectors": True}
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", options)
    casadi_model.simplify(options)
    assert [str(v.min) for v in casadi_model.alg_states] == expected


def test_array_literal_of_matrices_in_attribute_expanded():
    """A 3D literal of matrices as an attribute is split by vector expansion, element by element."""
    txt = "model M parameter Real A[2, 2]; Real y[2, 2, 2](min = {A, A}); end M;"
    options = {"expand_vectors": True}
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", options)
    casadi_model.simplify(options)
    parameters = [p.symbol for p in casadi_model.parameters]
    F = ca.Function("f", parameters, [v.min for v in casadi_model.alg_states])
    assert [float(r) for r in F(1, 2, 3, 4)] == [1, 2, 3, 4, 1, 2, 3, 4]


def test_array_literal_of_tensors_in_attribute_expanded():
    """A 4D literal of 3D arrays as an attribute is split by vector expansion, element by element."""
    txt = "model M parameter Real A[2, 2, 2]; Real y[2, 2, 2, 2](min = {A, A}); end M;"
    options = {"expand_vectors": True}
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", options)
    casadi_model.simplify(options)
    parameters = [p.symbol for p in casadi_model.parameters]
    F = ca.Function("f", parameters, [v.min for v in casadi_model.alg_states])
    assert [float(r) for r in F(*range(1, 9))] == [*range(1, 9), *range(1, 9)]


def test_array_literal_in_binding_with_inferred_dimensions():
    """An array literal of symbolic elements sizes a declaration with unspecified dimensions."""
    txt = """
        model M
          parameter Real p[2];
          parameter Real q[:] = {p[1], p[2]};
          parameter Real Q[:, :] = {{p[1], p[2]}, {p[2], p[1]}};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    parameters = {p.symbol.name(): p for p in casadi_model.parameters}
    assert parameters["q"].symbol.shape == (2, 1)
    assert parameters["Q"].symbol.shape == (2, 2)
    F = ca.Function("f", [parameters["p"].symbol], [parameters["q"].value, parameters["Q"].value])
    q, Q = F(ca.DM([1, 2]))
    np.testing.assert_array_equal(np.array(q).flatten(), [1, 2])
    np.testing.assert_array_equal(np.array(Q), [[1, 2], [2, 1]])


def test_array_literal_as_function_argument():
    """An array literal of symbolic elements is a valid argument of a user-defined function."""
    txt = """
        model M
          function f
            input Real v[2];
            output Real s;
          algorithm
            s := v[1] + 2 * v[2];
          end f;
          parameter Real x[2];
          Real y;
        equation
          y = f({x[1], x[2]});
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [y.symbol, x.symbol], casadi_model.equations)
    assert float(F(0, ca.DM([1, 2]))) == -5.0


@pytest.mark.parametrize(
    "condition, expression, expected",
    [
        ("true", "if c then {x[1], x[2]} else {x[2], x[1]}", [1, 2]),
        ("false", "if c then {x[1], x[2]} else {x[2], x[1]}", [2, 1]),
        ("false", "if c then {x[1], x[2]} else x", [1, 2]),
    ],
    ids=["then", "else", "mixed"],
)
def test_array_literal_in_if_expression(condition, expression, expected):
    """An array literal of symbolic elements is a valid branch of an if-expression."""
    txt = f"""
        model M
          parameter Boolean c = {condition};
          parameter Real x[2];
          Real y[2];
        equation
          y = {expression};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    c = next(p for p in casadi_model.parameters if p.symbol.name() == "c")
    F = ca.Function("f", [y.symbol, x.symbol, c.symbol], casadi_model.equations)
    residual = F(ca.DM.zeros(2), ca.DM([1, 2]), condition == "true")
    np.testing.assert_array_equal(np.array(residual).flatten(), -np.array(expected))


@pytest.mark.parametrize(
    "statements",
    [
        "v := {a, 2 * a};",
        "if a > 0 then v := {a, 2 * a}; else v := {0, 0}; end if;",
    ],
    ids=["assignment", "if_statement"],
)
def test_array_literal_in_function_assignment(statements):
    """An array literal of symbolic elements is a valid value of an assignment in a function."""
    txt = f"""
        model M
          function f
            input Real a;
            output Real v[2];
          algorithm
            {statements}
          end f;
          Real y[2];
        equation
          y = f(1);
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    F = ca.Function("f", [y.symbol], casadi_model.equations)
    np.testing.assert_array_equal(np.array(F(ca.DM.zeros(2))).flatten(), [-1, -2])


def test_array_literal_in_delay():
    """An array literal of symbolic elements is a valid expression to delay."""
    txt = """
        model M
          Real x[2];
          Real y[2];
        equation
          y = delay({x[1], 2 * x[2]}, 1);
          x = {1, 2};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    (argument,) = casadi_model.delay_arguments
    x = next(v for v in casadi_model.alg_states if v.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [argument.expr])
    np.testing.assert_array_equal(np.array(F(ca.DM([1, 2]))).flatten(), [1, 4])


@pytest.mark.parametrize(
    "declaration, rhs, expected",
    [
        ("y[2, 2]", "cat(1, {{x[1], x[2]}}, {{z[1], z[2]}})", [[5, 7], [2, 4]]),
        ("y[2, 2]", "cat(1, {x}, {z})", [[5, 7], [2, 4]]),
        ("y[2, 2]", "cat(1, {x, z})", [[5, 7], [2, 4]]),
        ("y[3, 2]", "cat(1, {x, z}, {{1, 2}})", [[5, 7], [2, 4], [1, 2]]),
        ("y[4]", "cat(1, {x[1], x[2]}, z)", [[5], [7], [2], [4]]),
    ],
)
def test_cat_of_symbolic_array_literals(declaration, rhs, expected):
    """cat() takes array literals of symbols, where an element that is a vector is a row."""
    txt = f"""
        model M
          parameter Real x[2];
          parameter Real z[2];
          Real {declaration};
        equation
          y = {rhs};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    parameters = [p.symbol for p in casadi_model.parameters]
    values = {"x": ca.DM([5, 7]), "z": ca.DM([2, 4])}
    F = ca.Function("f", [y.symbol] + parameters, casadi_model.equations)
    residual = F(ca.DM.zeros(y.symbol.sparsity()), *[values[p.name()] for p in parameters])
    np.testing.assert_array_equal(-np.array(residual), expected)


@pytest.mark.parametrize(
    "rhs, expected",
    [
        ("sum(x)", 12),
        ("sum(A)", 50),
        ("sum(A[1, :])", 23),
        ("sum(A[:, 2])", 26),
        ("sum(transpose(x))", 12),
        ("sum({{1, 2}, {3, 4}})", 10),
        ("sum(x[1:0])", 0),
    ],
)
def test_sum_of_array(rhs, expected):
    """sum() adds all elements of an array, whatever its dimensions (MLS 10.3.4)."""
    txt = f"""
        model M
          parameter Real x[2];
          parameter Real A[2, 2];
          Real y;
        equation
          y = {rhs};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    (equation,) = casadi_model.equations
    assert equation.shape == (1, 1)
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    parameters = [p.symbol for p in casadi_model.parameters]
    values = {"x": ca.DM([5, 7]), "A": ca.DM([[11, 12], [13, 14]])}
    F = ca.Function("f", [y.symbol] + parameters, [equation])
    assert float(F(0, *[values[p.name()] for p in parameters])) == -expected


def test_reduction_in_modification():
    """A reduction sum(expr for i in range) in a modification compiles (MLS 10.3.4.1)."""
    ast_tree = parser.parse(
        """
    model ReductionModification
        parameter Real x[3] = {1, 2, 3};
        Real y(min = sum(x[i] ^ 2 for i in 1:3));
    equation
        y = x[1];
    end ReductionModification;"""
    )
    casadi_model = gen_casadi.generate(ast_tree, "ReductionModification")

    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [y.min])
    assert float(F(ca.DM([1, 2, 3]))) == 14.0


def test_min_max_product_of_array():
    """min, max and product reductions compile to scalars (MLS 10.3.4.1)."""
    ast_tree = parser.parse(
        """
    model ArrayReductions
        parameter Real x[3] = {1, 2, 3};
        Real a(min = min(x[i] for i in 1:3));
        Real b(min = max(x[i] for i in 1:3));
        Real c(min = product(x[i] for i in 1:3));
    equation
        a = x[1];
        b = x[1];
        c = x[1];
    end ArrayReductions;"""
    )
    casadi_model = gen_casadi.generate(ast_tree, "ArrayReductions")

    states = {v.symbol.name(): v for v in casadi_model.alg_states}
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [states[n].min for n in ("a", "b", "c")])
    assert [float(v) for v in F(ca.DM([1, 2, 3]))] == [1.0, 3.0, 6.0]


@pytest.mark.parametrize(
    "declarations",
    [
        "parameter Integer n = 0; Real y(min = OP(x[i] for i in 1:n));",
        "Real y(min = OP(x[i] for i in 1:n)); parameter Integer n = 0;",
    ],
    ids=["unrolled", "not-unrolled"],
)
@pytest.mark.parametrize(
    "op, expected",
    [("sum", 0.0), ("product", 1.0), ("min", sys.float_info.max), ("max", -sys.float_info.max)],
)
def test_reduction_over_empty_range(op, expected, declarations):
    """A reduction over an empty range gives the result of MLS 3.7, table 10.3."""
    txt = f"""
        model EmptyReduction
          parameter Real x[3];
          {declarations.replace("OP", op)}
        equation
          y = x[1];
        end EmptyReduction;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "EmptyReduction")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")
    F = ca.Function("f", [x.symbol], [ca.MX(y.min)])
    assert float(F(ca.DM([1, 2, 3]))) == expected


@pytest.mark.parametrize("unroll_loops", [False, True])
def test_for_array_in_component_equation(unroll_loops):
    """A reduction in an equation of a component compiles."""
    txt = """
        model M
          model C
            parameter Real x[3];
            Real y;
          equation
            y = sum(x[i] * i for i in 1:3);
          end C;
          C c;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    residual = _residuals(casadi_model, {"c.x": ca.DM([1, 2, 3])})
    np.testing.assert_array_equal(residual, [-14])


def test_for_array_range_with_outer_iterator_rejected():
    """A range that depends on the iterator of an enclosing loop is reported as unsupported."""
    txt = """
        model M
          parameter Real x[2];
          Real y[2];
        equation
          for j in 1:2 loop
            y[j] = sum(x[i] for i in 1:j + 0);
          end for;
        end M;
    """
    with pytest.raises(NotImplementedError, match="iterator i"):
        gen_casadi.generate(parser.parse(txt), "M")


@pytest.mark.parametrize(
    "range_",
    ["1:k", "1:undeclared", "k", "1:v"],
    ids=["no_value", "undeclared", "not_a_range", "array_valued"],
)
def test_for_array_range_without_value_in_equation(range_):
    """A range the generator cannot evaluate is reported by the name of its iterator."""
    txt = f"""
        model M
          parameter Integer k;
          parameter Integer v[2] = {{1, 2}};
          Real y[2];
        equation
          y = {{i for i in {range_}}};
        end M;
    """
    with pytest.raises(NotImplementedError, match="iterator i"):
        gen_casadi.generate(parser.parse(txt), "M")


@pytest.mark.parametrize(
    "equation",
    [
        "for j in 1:2 loop y[j] = sum(A[j, i] for i in 1:2); end for",
        "y[1] = sum(sum(A[j, i] for i in 1:2) for j in 1:2); y[2] = 0",
    ],
    ids=["for_equation", "reduction"],
)
def test_for_array_subscript_with_outer_iterator_rejected(equation):
    """A subscript that uses the iterator of an enclosing loop is reported as unsupported."""
    txt = f"""
        model M
          parameter Real A[2, 2];
          Real y[2];
        equation
          {equation};
        end M;
    """
    with pytest.raises(NotImplementedError, match="depends on j, nested loops"):
        gen_casadi.generate(parser.parse(txt), "M")


@pytest.mark.parametrize("unroll_loops", [False, True])
@pytest.mark.parametrize(
    "equation, expected",
    [
        ("for j in 1:2 loop y[j] = sum(j * x[i] for i in 1:2); end for", [-3, -6]),
        ("y = {sum(i * x[j] for j in 1:2) for i in 1:2}", [-3, -6]),
        ("y[1] = sum(sum(x[i] for i in 1:2) for i in 1:2); y[2] = 0", [-6, 0]),
    ],
    ids=["for_equation", "constructor", "same_name"],
)
def test_for_array_with_outer_iterator_as_value(equation, expected, unroll_loops):
    """The iterator of an enclosing loop may be used as a value in the body."""
    txt = f"""
        model M
          parameter Real x[2];
          Real y[2];
        equation
          {equation};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    np.testing.assert_array_equal(_residuals(casadi_model, {"x": ca.DM([1, 2])}), expected)


@pytest.mark.parametrize("unroll_loops", [False, True])
@pytest.mark.parametrize(
    "range_, n, expected",
    [
        ("1:2:4", 2, [-1, -3]),
        ("3:-1:1", 3, [-3, -2, -1]),
        ("m - 1:m", 2, [-2, -3]),
        ("1:m - 1:3", 2, [-1, -3]),
        ("0.0:0.5:1.0", 3, [0, -0.5, -1]),
        ("0.0:0.5:0.75", 2, [0, -0.5]),
        ("0.0:0.1:0.2", 3, [0, -0.1, -0.2]),
        ("dt:dt:2 * dt", 2, [-0.25, -0.5]),
    ],
)
def test_for_array_range_in_equation(range_, n, expected, unroll_loops):
    """The generator gives a range in an equation the elements of MLS 10.4.3, also for Real."""
    txt = f"""
        model M
          parameter Integer m = 3;
          parameter Real dt = 0.25;
          Real y[{n}];
        equation
          y = {{t for t in {range_}}};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    residual = _residuals(casadi_model, {"m": ca.DM(3), "dt": ca.DM(0.25)})
    np.testing.assert_allclose(residual, expected)


def _max_of_neighbors(H_b):
    n = len(H_b)
    return [max(H_b[:2]), *(max(H_b[i : i + 3]) for i in range(n - 2)), max(H_b[n - 2 :])]


@pytest.mark.parametrize("unroll_loops", [False, True])
def test_for_array_with_modified_range(unroll_loops):
    """Array constructor with a range set by a component modification compiles."""
    with open(os.path.join(MODEL_DIR, "ForArrayModifiedRange.mo"), "r") as f:
        txt = f.read()
    ast_tree = parser.parse(txt)
    casadi_model = gen_casadi.generate(
        ast_tree, "ForArrayModifiedRange", {"unroll_loops": unroll_loops}
    )
    states = {v.symbol.name(): v for v in casadi_model.alg_states}
    parameters = {p.symbol.name(): p for p in casadi_model.parameters}

    # c2 keeps the default n = 2, so its constructor over 1:0 is empty
    for comp, H_b_vals, p_val in (("c", [0, 3, 1, 4, 2], 2.0), ("c2", [1, 0], 1.0)):
        H = states[f"{comp}.H"]
        H_b = parameters[f"{comp}.H_b"]
        p = parameters[f"{comp}.p"]
        assert H.min.shape == (len(H_b_vals), 1)

        F = ca.Function("f", [H_b.symbol, p.symbol], [H.min, H.nominal])
        min_val, nominal_val = F(ca.DM(H_b_vals), p_val)
        np.testing.assert_array_equal(
            np.array(min_val).flatten(), _max_of_neighbors(np.array(H_b_vals, dtype=float))
        )
        np.testing.assert_array_equal(
            np.array(nominal_val).flatten(), p_val * np.arange(1, len(H_b_vals) + 1)
        )


@pytest.mark.parametrize("unroll_loops", [False, True])
@pytest.mark.parametrize(
    "declarations",
    [
        "parameter Integer n = 3; Real h[3](min = {b[i] for i in 1:n});",
        "Real h[3](min = {b[i] for i in 1:n}); parameter Integer n = 3;",
        "parameter Integer m = 3; parameter Integer n = m; Real h[3](min = {b[i] for i in 1:n});",
    ],
    ids=["declared-before", "declared-after", "bound-to-parameter"],
)
def test_for_array_of_component_ref(declarations, unroll_loops):
    """A constructor whose body is a bare component reference compiles, however n is given."""
    txt = f"""
        model ForArrayBare
          parameter Real b[3];
          {declarations}
        equation
          h = b;
        end ForArrayBare;
    """
    casadi_model = gen_casadi.generate(
        parser.parse(txt), "ForArrayBare", {"unroll_loops": unroll_loops}
    )
    h = next(v for v in casadi_model.alg_states if v.symbol.name() == "h")
    b = next(p for p in casadi_model.parameters if p.symbol.name() == "b")

    h_min = ca.vertcat(*h.min) if isinstance(h.min, list) else h.min
    F = ca.Function("f", [b.symbol], [h_min])
    np.testing.assert_array_equal(np.array(F(ca.DM([1, 2, 3]))).flatten(), [1.0, 2.0, 3.0])


@pytest.mark.parametrize("unroll_loops", [False, True])
def test_for_array_range_declared_later(unroll_loops):
    """A range parameter declared after its use, in an inherited class."""
    txt = """
        model ForArrayLater
          partial model Base
            parameter Real H_b[n_level_nodes];
            Real H[n_level_nodes](
              min = cat(
                1,
                {max(H_b[1], H_b[2])},
                {max(H_b[i], max(H_b[i + 1], H_b[i + 2])) for i in 1:n_level_nodes - 2},
                {max(H_b[n_level_nodes - 1], H_b[n_level_nodes])}
              )
            );
            parameter Integer n_level_nodes = 2;
          equation
            H = H_b;
          end Base;
          model Channel
            extends Base;
          end Channel;
          Channel c(n_level_nodes = 5, H_b = {0, 3, 1, 4, 2});
          Channel c2(H_b = {1, 0});
        end ForArrayLater;
    """
    casadi_model = gen_casadi.generate(
        parser.parse(txt), "ForArrayLater", {"unroll_loops": unroll_loops}
    )
    states = {v.symbol.name(): v for v in casadi_model.alg_states}
    parameters = {p.symbol.name(): p for p in casadi_model.parameters}
    for comp, H_b_vals in (("c", [0, 3, 1, 4, 2]), ("c2", [1, 0])):
        H_min = states[f"{comp}.H"].min
        F = ca.Function("f", [parameters[f"{comp}.H_b"].symbol], [H_min])
        np.testing.assert_array_equal(
            np.array(F(ca.DM(H_b_vals))).flatten(),
            _max_of_neighbors(np.array(H_b_vals, dtype=float)),
        )


@pytest.mark.parametrize("unroll_loops", [False, True])
@pytest.mark.parametrize(
    "slice_, expected",
    [("A[i, :]", [3, 7]), ("A[:, i]", [4, 6])],
    ids=["row", "column"],
)
def test_for_array_of_matrix_slice(slice_, expected, unroll_loops):
    """The body of a constructor may slice a matrix along either dimension."""
    txt = f"""
        model ForArraySlice
          parameter Real A[2, 2];
          Real y[2];
        equation
          y = {{sum({slice_}) for i in 1:2}};
        end ForArraySlice;
    """
    casadi_model = gen_casadi.generate(
        parser.parse(txt), "ForArraySlice", {"unroll_loops": unroll_loops}
    )
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    A = next(p for p in casadi_model.parameters if p.symbol.name() == "A")
    F = ca.Function("f", [y.symbol, A.symbol], [casadi_model.equations[0]])
    residual = F(ca.DM.zeros(2), ca.DM([[1, 2], [3, 4]]))
    np.testing.assert_array_equal(np.array(residual).flatten(), -np.array(expected))


@pytest.mark.parametrize("unroll_loops", [False, True])
@pytest.mark.parametrize(
    "shape, body, range_, expected",
    [
        ("2, 2", "A[i, :]", "1:2", [[1, 2], [3, 4]]),
        ("2, 2", "A[:, i]", "1:2", [[1, 3], [2, 4]]),
        ("2, 2", "{x[i], 3 * x[i]}", "1:2", [[1, 3], [2, 6]]),
        ("2, 3", "{x[i], 3 * x[i], 5}", "1:2", [[1, 3, 5], [2, 6, 5]]),
        ("1, 2", "{x[i], 3 * x[i]}", "2:2", [[2, 6]]),
    ],
    ids=["row", "column", "literal", "non_square", "single_row"],
)
def test_for_array_of_vector(shape, body, range_, expected, unroll_loops):
    """A constructor of a vector has one row per iterator value (MLS 10.4.1)."""
    txt = f"""
        model M
          parameter Real A[2, 2];
          parameter Real x[2];
          Real y[{shape}];
        equation
          y = {{{body} for i in {range_}}};
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    residual = _residuals(casadi_model, {"A": ca.DM([[1, 2], [3, 4]]), "x": ca.DM([1, 2])})
    np.testing.assert_array_equal(residual, -np.array(expected).flatten())


def test_for_array_of_matrix_rejected():
    """A constructor of a matrix, which would have three dimensions, is reported."""
    txt = """
        model M
          parameter Real A[2, 2];
          Real y[4];
        equation
          y = {A for i in 1:2};
        end M;
    """
    with pytest.raises(NotImplementedError, match="scalar or a vector"):
        gen_casadi.generate(parser.parse(txt), "M")


@pytest.mark.parametrize("unroll_loops", [False, True])
def test_for_array_in_equation(unroll_loops):
    """Array constructor in an equation, which flattening does not unroll, compiles."""
    txt = """
        model ForArrayEquation
          parameter Real x[3];
          Real y[3];
        equation
          y = {2 * x[i] for i in 1:3};
        end ForArrayEquation;
    """
    casadi_model = gen_casadi.generate(
        parser.parse(txt), "ForArrayEquation", {"unroll_loops": unroll_loops}
    )
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    x = next(p for p in casadi_model.parameters if p.symbol.name() == "x")

    F = ca.Function("f", [y.symbol, x.symbol], [casadi_model.equations[0]])
    residual = F(ca.DM([1, 1, 1]), ca.DM([1, 2, 3]))
    np.testing.assert_array_equal(np.array(residual).flatten(), [-1.0, -3.0, -5.0])


def _constructor_value(declaration, rhs, position="equation"):
    """Compile y with the value rhs and return that value for the parameter values below.

    rhs is the right-hand side of an equation, the value of the declaration, or the min attribute.
    """
    y_declaration, equation = {
        "equation": (declaration, f"y = {rhs};"),
        "declaration": (f"{declaration} = {rhs}", ""),
        "attribute": (f"{declaration}(min = {rhs})", ""),
    }[position]
    txt = f"""
        model M
          parameter Integer n = 3;
          parameter Real x[3];
          parameter Real z[3];
          parameter Real A[3, 2];
          Real {y_declaration};
        equation
          {equation}
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    values = {
        "n": ca.DM(3),
        "x": ca.DM([5, 7, 9]),
        "z": ca.DM([2, 4, 6]),
        "A": ca.DM([[1, 2], [3, 4], [5, 6]]),
    }
    parameters = [p.symbol for p in casadi_model.parameters]
    arguments = [values[p.name()] for p in parameters]
    if position == "attribute":
        F = ca.Function("f", parameters, [ca.MX(y.min)])
        return np.array(F(*arguments)).flatten()
    F = ca.Function("f", [y.symbol] + parameters, casadi_model.equations)
    residual = F(ca.DM.zeros(y.symbol.sparsity()), *arguments)
    return -np.array(residual).flatten()


_POSITIONS = ["equation", "declaration", "attribute"]


@pytest.mark.parametrize(
    "declaration, rhs, expected",
    [
        ("y[3]", "sum(i * x for i in 1:2)", [15, 21, 27]),
        ("y[2]", "sum(A[i, :] for i in 1:n)", [9, 12]),
        ("y[2]", "sum({x[i], z[i]} for i in 1:n)", [21, 12]),
    ],
    ids=["vector", "row", "literal"],
)
@pytest.mark.parametrize("position", _POSITIONS)
def test_sum_reduction_of_vectors(declaration, rhs, expected, position):
    """A sum reduction with a vector body adds the vectors, element by element (MLS 10.3.4.1)."""
    np.testing.assert_array_equal(_constructor_value(declaration, rhs, position), expected)


@pytest.mark.parametrize(
    "rhs, expected",
    [
        ("sum({x[i] for i in 1:n})", [21]),
        ("sum({A[i, :] for i in 1:n})", [21]),
        ("sum({{x[i], z[i]} for i in 1:n})", [33]),
    ],
    ids=["scalars", "rows", "literals"],
)
@pytest.mark.parametrize("position", _POSITIONS)
def test_sum_of_constructor(rhs, expected, position):
    """sum({expr for i in range}) is the sum of an array, over all its elements (MLS 10.3.4)."""
    np.testing.assert_array_equal(_constructor_value("y", rhs, position), expected)


@pytest.mark.parametrize("op", ["product", "min", "max"])
@pytest.mark.parametrize("position", _POSITIONS)
def test_reduction_of_vectors_rejected(op, position):
    """Only a sum reduction takes a body that is an array (MLS 10.3.4.1)."""
    with pytest.raises(NotImplementedError, match="must be a scalar"):
        _constructor_value("y[2]", f"{op}({{x[i], z[i]}} for i in 1:n)", position)


@pytest.mark.parametrize(
    "value, expected",
    [("sum(i for i in 1:2)", 3), ("max(i for i in 1:3)", 3), ("sum(k * i for i in 1:2)", 6)],
    ids=["sum", "max", "with_parameter"],
)
@pytest.mark.parametrize("k_first", [True, False], ids=["k_before", "k_after"])
def test_reduction_as_dimension(value, expected, k_first):
    """A reduction of scalars has a value where a dimension needs one (MLS 10.1)."""
    k = "parameter Integer k = 2;"
    txt = f"""
        model M
          {k if k_first else ""}
          parameter Integer m = {value};
          {"" if k_first else k}
          Real x[m];
        equation
          x = fill(1.0, m);
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    x = next(v for v in casadi_model.alg_states if v.symbol.name() == "x")
    assert x.symbol.shape == (expected, 1)


@pytest.mark.parametrize("position", _POSITIONS)
@pytest.mark.parametrize("unroll_loops", [True, False])
def test_constructor_of_variables_is_mapped(position, unroll_loops):
    """A constructor over elements of an array is one call of a map in every position."""
    declaration, equation = {
        "equation": ("y[4]", "y = {sin(x[i]) for i in 1:4};"),
        "declaration": ("y[4] = {sin(x[i]) for i in 1:4}", ""),
        "attribute": ("y[4](min = {sin(x[i]) for i in 1:4})", ""),
    }[position]
    txt = f"model M parameter Real x[4]; Real {declaration}; equation {equation} end M;"
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    y = next(v for v in casadi_model.alg_states if v.symbol.name() == "y")
    expression = ca.MX(y.min) if position == "attribute" else casadi_model.equations[0]
    f = ca.Function("f", ca.symvar(expression), [expression])
    operations = [f.instruction_id(k) for k in range(f.n_instructions())]
    assert operations.count(ca.OP_CALL) == 1
    assert ca.OP_SIN not in operations


@pytest.mark.parametrize("position", _POSITIONS)
@pytest.mark.parametrize(
    "declaration, rhs, expected",
    [
        ("y[3]", "{sum(x[j] for j in 1:i) for i in 1:n}", [5, 12, 21]),
        ("y[3]", "{sum(j for j in 1:i) for i in 1:n}", [1, 3, 6]),
        ("y[2]", "{sum(x[j] * i for j in i:i + 1) for i in 1:2}", [12, 32]),
        ("y", "sum(sum(x[j] for j in 1:i) for i in 1:n)", [38]),
        ("y", "sum(sum(x[j] for j in 1:i) for i in 1:0)", [0]),
    ],
    ids=["elements", "constants", "window", "reduction", "empty"],
)
def test_for_array_range_with_own_outer_iterator(declaration, rhs, expected, position):
    """A constructor whose body has a range that depends on its iterator is built per value."""
    np.testing.assert_array_equal(_constructor_value(declaration, rhs, position), expected)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("{2 * i for i in 1:3}", [2, 4, 6]),
        ("{sum(j for j in 1:i) for i in 1:3}", [1, 3, 6]),
    ],
    ids=["mapped", "per_value"],
)
@pytest.mark.parametrize("unroll_loops", [True, False])
def test_for_array_of_numbers_is_a_number(value, expected, unroll_loops):
    """A constructor that reads no variable gives numbers, not an expression."""
    txt = f"model M parameter Real p[3] = {value}; Real a[3](min = {value}); end M;"
    casadi_model = gen_casadi.generate(parser.parse(txt), "M", {"unroll_loops": unroll_loops})
    p = next(q for q in casadi_model.parameters if q.symbol.name() == "p")
    a = next(v for v in casadi_model.alg_states if v.symbol.name() == "a")
    for number in (p.value, a.min):
        assert not isinstance(number, ca.MX)
        np.testing.assert_array_equal(np.array(number).flatten(), expected)


@pytest.mark.parametrize("position", _POSITIONS)
@pytest.mark.parametrize(
    "declaration, rhs, expected",
    [
        ("y[3]", "{i for i in 1:2:5}", [1, 3, 5]),
        ("y[2]", "{i for i in 1:2:4}", [1, 3]),
        ("y[3]", "{i for i in 3:-1:1}", [3, 2, 1]),
        ("y[3]", "{i for i in 1.0:0.5:2.0}", [1, 1.5, 2]),
        ("y[11]", "{i for i in 0.0:0.1:1.0}", [m / 10 for m in range(11)]),
    ],
    ids=["step", "step_short_of_stop", "negative_step", "real_step", "real_step_of_tenths"],
)
def test_for_array_range(declaration, rhs, expected, position):
    """The values of the iterator are start + m * step up to stop (MLS 10.4.3)."""
    np.testing.assert_allclose(_constructor_value(declaration, rhs, position), expected)


@pytest.mark.parametrize("position", _POSITIONS)
@pytest.mark.parametrize(
    "declaration, rhs, expected",
    [
        ("y[3]", "{if i > 1 then i else 0 for i in 1:n}", [0, 2, 3]),
        ("y[2]", "{sum(x[i:i + 1]) for i in 1:2}", [12, 16]),
        ("y[2, 2]", "{x[i:i + 1] for i in 1:2}", [5, 7, 7, 9]),
    ],
    ids=["if_expression", "slice", "slice_as_body"],
)
def test_for_array_iterator_in_any_node(declaration, rhs, expected, position):
    """The iterator can be used in an if-expression and in the bounds of a slice."""
    np.testing.assert_array_equal(_constructor_value(declaration, rhs, position), expected)


@pytest.mark.parametrize("position", _POSITIONS)
@pytest.mark.parametrize(
    "rhs, expected",
    [
        ("{sum({i for i in 1:2}) for i in 1:n}", [3, 3, 3]),
        ("{i + sum(i for i in 1:2) for i in 1:n}", [4, 5, 6]),
        ("{sum(x[i] for i in 1:i) for i in 1:n}", [5, 12, 21]),
    ],
    ids=["constructor", "reduction", "not_in_its_own_range"],
)
def test_for_array_nested_iterator_shadows_outer(rhs, expected, position):
    """A nested iterator of the same name hides the outer one, except in its range (MLS 11.2.2)."""
    np.testing.assert_array_equal(_constructor_value("y[3]", rhs, position), expected)


@pytest.mark.parametrize("position", _POSITIONS)
@pytest.mark.parametrize(
    "rhs, expected",
    [
        ("{i * sum(x[j] for j in 1:n) for i in 1:n}", [21, 42, 63]),
        ("{i * sum(x[j] for j in 1:sum(i for i in 1:2)) for i in 1:n}", [21, 42, 63]),
    ],
    ids=["other_name", "hidden_iterator"],
)
def test_for_array_nested_range_without_outer_iterator(rhs, expected, position):
    """A nested constructor whose range does not read the outer iterator is mapped with it."""
    np.testing.assert_array_equal(_constructor_value("y[3]", rhs, position), expected)


def test_for_array_range_bounds_by_name():
    """The bounds of a range can be a constant and a parameter."""
    txt = """
        model M
          constant Integer lo = 2;
          parameter Integer hi = 4;
          Real a[3](min = {2 * i for i in lo:hi});
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    a = next(v for v in casadi_model.alg_states if v.symbol.name() == "a")
    np.testing.assert_array_equal(np.array(a.min).flatten(), [4, 6, 8])


@pytest.mark.parametrize("position", _POSITIONS)
def test_for_array_zero_step(position):
    """A range with a step of zero is an error in every position (MLS 10.4.3)."""
    with pytest.raises(ModelicaSemanticError, match="must not be zero"):
        _constructor_value("y[3]", "{i for i in 1:0:3}", position)


@pytest.mark.parametrize("position", _POSITIONS)
def test_for_array_several_iterators_rejected(position):
    """A constructor over several iterators is reported as not supported."""
    with pytest.raises(NotImplementedError, match="several iterators"):
        _constructor_value("y[2, 2]", "{i * j for i in 1:2, j in 1:2}", position)


def test_for_array_of_rows_of_different_size_rejected():
    """The values of a constructor have one size (MLS 10.4.1)."""
    with pytest.raises(NotImplementedError, match="size that depends on i"):
        _constructor_value("y[2, 2]", "{{i * j for j in 1:i} for i in 1:2}")


@pytest.mark.parametrize("position", _POSITIONS)
def test_array_reduction(position):
    """array(expr for i in range) is the constructor {expr for i in range} (MLS 10.4.1)."""
    np.testing.assert_array_equal(
        _constructor_value("y[3]", "array(2 * x[i] for i in 1:n)", position), [10, 14, 18]
    )


@pytest.mark.parametrize(
    "rhs", ["{delay(x[i], 1) for i in 1:n}", "sum(delay(x[i], 1) for i in 1:0) * x"]
)
def test_delay_in_constructor_or_reduction_rejected(rhs):
    """A delay() in the body of a constructor or reduction is reported, not silently dropped."""
    with pytest.raises(NotImplementedError, match="delay"):
        _constructor_value("y[3]", rhs)


def test_subscripted_expression():
    """A parenthesized array expression can be subscripted (MLS 3.7, A.2.7)."""
    txt = """
        model Subscripted
          parameter Real a = 2;
          parameter Real v[3] = {1, 2, 3};
          parameter Real x = (a * v)[2];
          parameter Real y = ({1, 2, 3})[3];
          parameter Real z = (v + v)[1];
          Real w;
        equation
          w = (a * v)[3];
        end Subscripted;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "Subscripted")
    parameters = {p.symbol.name(): p for p in casadi_model.parameters}
    a, v = parameters["a"].symbol, parameters["v"].symbol
    F = ca.Function("f", [a, v], [ca.MX(parameters[n].value) for n in ("x", "y", "z")])
    assert [float(r) for r in F(2.0, ca.DM([1, 2, 3]))] == [4.0, 3.0, 2.0]

    w = next(s.symbol for s in casadi_model.alg_states if s.symbol.name() == "w")
    residual = ca.Function("r", [w, a, v], [casadi_model.equations[0]])
    assert float(residual(6.0, 2.0, ca.DM([1, 2, 3]))) == 0.0


def test_subscripted_expression_in_component():
    """The names inside a subscripted expression of a component get its prefix."""
    txt = """
        model A
          parameter Real v[3] = {1, 2, 3};
          Real w;
        equation
          w = (2 * v)[2];
        end A;
        model M
          A a;
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    v = next(p.symbol for p in casadi_model.parameters if p.symbol.name() == "a.v")
    w = next(s.symbol for s in casadi_model.alg_states if s.symbol.name() == "a.w")
    residual = ca.Function("r", [w, v], [casadi_model.equations[0]])
    assert float(residual(4.0, ca.DM([1, 2, 3]))) == 0.0


def test_subscripted_matrix():
    """Two subscripts select an element of a matrix, one subscript a row."""
    txt = """
        model M
          parameter Real x = ([1, 2; 3, 4])[2, 1];
          parameter Real y = ({{1, 2}, {3, 4}})[2, 1];
          parameter Real r[2] = ([1, 2; 3, 4])[2];
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    values = {p.symbol.name(): ca.evalf(p.value) for p in casadi_model.parameters}
    assert float(values["x"]) == 3.0
    assert float(values["y"]) == 3.0
    assert values["r"].shape == (2, 1)
    assert values["r"].full().ravel().tolist() == [3.0, 4.0]


def test_subscripted_expression_parameter_subscript():
    """A subscript of a parenthesized expression may be a parameter."""
    txt = """
        model M
          parameter Integer k = 2;
          parameter Real v[3] = {1, 2, 3};
          parameter Real x = (2 * v)[k + 1];
        end M;
    """
    casadi_model = gen_casadi.generate(parser.parse(txt), "M")
    parameters = {p.symbol.name(): p for p in casadi_model.parameters}
    v = parameters["v"].symbol
    F = ca.Function("f", [v], [ca.MX(parameters["x"].value)])
    assert float(F(ca.DM([1, 2, 3]))) == 6.0


@pytest.mark.parametrize(
    "value, error, match",
    [
        ("(2 * v)[0]", ValueError, "Index 0 of a parenthesized expression is out of bounds"),
        ("(2 * v)[4]", ValueError, "Index 4 of a parenthesized expression is out of bounds"),
        ("({1, 2})[-1]", ValueError, "Index -1 of a parenthesized expression is out of bounds"),
        ("{(2 * v)[i] for i in 1:3}", NotImplementedError, "The iterator i in a subscript"),
        ("(2 * v)[end]", NotImplementedError, "'end' in a subscript"),
        ("(2 * v)[end - 1]", NotImplementedError, "'end' in a subscript"),
        ("(2 * v)[1:2]", NotImplementedError, "Slices of a parenthesized expression"),
        ("(2 * v)[k]", NotImplementedError, "has no value"),
    ],
)
def test_subscripted_expression_rejected(value, error, match):
    """Wrong subscripts of a parenthesized expression give an error, not a wrong element."""
    txt = f"""
        model M
          parameter Integer k;
          parameter Real v[3] = {{1, 2, 3}};
          parameter Real x = {value};
        end M;
    """
    with pytest.raises(error, match=match):
        gen_casadi.generate(parser.parse(txt), "M")


def test_subscripted_expression_for_loop_rejected():
    """The iterator of a for loop as a subscript of a parenthesized expression is not supported."""
    txt = """
        model M
          parameter Real v[3] = {1, 2, 3};
          Real w[3];
        equation
          for i in 1:3 loop
            w[i] = (2 * v)[i];
          end for;
        end M;
    """
    with pytest.raises(NotImplementedError, match="The iterator i in a subscript"):
        gen_casadi.generate(parser.parse(txt), "M")


if __name__ == "__main__":
    import pytest as _pytest

    _pytest.main([__file__])
