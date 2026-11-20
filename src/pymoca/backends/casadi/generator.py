from __future__ import absolute_import, division, print_function, unicode_literals

import copy
import functools
import itertools
import logging
import operator
import sys
import weakref
from collections import OrderedDict, deque, namedtuple
from typing import Callable, Dict, Iterable, Optional, Union

import casadi as ca

import numpy as np

from pymoca import ast
from pymoca.tree import TreeListener, TreeWalker, flatten, range_values

from ._evaluate import EvaluationError, Evaluator, interpret_function
from ._options import _merge_default_options
from .external import ExternalFunction, ExternalObject, load_external_functions, object_pointer
from .model import DelayArgument, Model, StringVariable, Variable
from .mtensor import _MTensor, _new_mx


logger = logging.getLogger("pymoca")

# TODO
#  - Nested for loops
#  - Delay operator on arbitrary expressions
#  - Pre operator

OP_MAP = {
    "*": "__mul__",
    "+": "__add__",
    "-": "__sub__",
    "/": "__truediv__",
    "^": "__pow__",
    ">": "__gt__",
    "<": "__lt__",
    "<=": "__le__",
    ">=": "__ge__",
    "!=": "__ne__",
    "==": "__eq__",
    "min": "fmin",
    "max": "fmax",
    "abs": "fabs",
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "atan2": "__arctan2__",
    "and": "__mul__",
    "or": "__add__",
}

ForLoopIndexedSymbol = namedtuple("ForLoopIndexedSymbol", ["tree", "transpose", "indices"])


class ForLoop:
    def __init__(self, generator, tree):
        self.tree = tree
        self.generator = generator
        i = tree.indices[0]
        e = i.expression
        if not isinstance(e, ast.Slice):
            raise NotImplementedError(
                f"Only a range expression is supported as the range of iterator {i.name}"
            )
        bounds = [self.generator.get_range_bound(b, i.name) for b in (e.start, e.step, e.stop)]
        dtype = int if all(isinstance(b, int) for b in bounds) else float
        self.values = np.array(range_values(*bounds), dtype=dtype)
        self.index_variable = _new_mx(i.name)
        self.name = i.name
        self.indexed_symbols = OrderedDict()
        # The component references looked up inside this loop, which hold its symbols
        self.component_refs = []
        # The delays that the body adds start here; a loop over an empty range drops them
        self.first_delay = len(generator.model.delay_states)

    def register_indexed_symbol(self, e, index_function, transpose, tree, index_expr=None):
        if (
            len(self.values) > 0
            and isinstance(index_expr, ca.MX)
            and index_expr is not self.index_variable
        ):
            outer = [v.name() for v in ca.symvar(index_expr) if v.name() != self.name]
            if outer:
                raise NotImplementedError(
                    f"A subscript in the loop over {self.name} depends on {', '.join(outer)},"
                    " nested loops are not supported"
                )
            F = ca.Function("index_expr", [self.index_variable], [index_expr])
            # expr = lambda ar: np.array([F(a)[0] for a in ar], dtype=int)
            Fmap = F.map("map", self.generator.map_mode, len(self.values), [], [])
            res = Fmap.call([self.values])
            indices = np.array(res[0].T, dtype=int)
        else:
            indices = self.values
        self.indexed_symbols[e] = ForLoopIndexedSymbol(tree, transpose, index_function(indices - 1))


Assignment = namedtuple("Assignment", ["left", "right"])


def _reads(node, name: str) -> bool:
    """Whether node reads the iterator name, which a constructor/reduction of that name hides."""
    if isinstance(node, list):
        return any(_reads(item, name) for item in node)
    if isinstance(node, ast.ComponentRef):
        return (node.name == name and not node.child) or _reads(node.indices, name)
    if not isinstance(node, ast.Node):
        return False
    if isinstance(node, ast.ForArray) and any(index.name == name for index in node.indices):
        return _reads([index.expression for index in node.indices], name)
    return any(_reads(child, name) for child in node.__dict__.values())


def _range_reads(node, name: str) -> bool:
    """Whether a constructor/reduction range or a slice inside node reads the iterator name."""
    if isinstance(node, list):
        return any(_range_reads(item, name) for item in node)
    if not isinstance(node, ast.Node):
        return False
    if isinstance(node, ast.Slice):
        return _reads(node, name)
    if isinstance(node, ast.ForArray):
        if any(_reads(index.expression, name) for index in node.indices):
            return True
        # A constructor/reduction with an iterator of the same name hides it in its body
        if any(index.name == name for index in node.indices):
            return False
        return _range_reads(node.expression, name)
    return any(_range_reads(child, name) for child in node.__dict__.values())


def _with_value(node, name: str, value):
    """Return a copy of node with the iterator name replaced by value."""
    if isinstance(node, list):
        return [_with_value(item, name, value) for item in node]
    if isinstance(node, ast.ComponentRef) and node.name == name and not node.child:
        return ast.Primary(value=value)
    if not isinstance(node, ast.Node):
        return node
    result = copy.copy(node)
    for attr, child in node.__dict__.items():
        hidden = (
            attr == "expression"
            and isinstance(node, ast.ForArray)
            and any(index.name == name for index in node.indices)
        )
        result.__dict__[attr] = copy.deepcopy(child) if hidden else _with_value(child, name, value)
    return result


class GeneratorWalker(TreeWalker):
    """TreeWalker that skips processing of annotations, and of functions other than *function*"""

    def __init__(
        self, generator: "Optional[Generator]" = None, function: Optional[ast.Class] = None
    ):
        self.generator = generator
        self.function = function

    def skip_child(self, tree: ast.Node, child_name: str) -> bool:
        skip = super().skip_child(tree, child_name)
        if isinstance(tree, ast.Class) and child_name == "annotation":
            return True
        # External functions are called through callbacks, their body is not generated
        if isinstance(tree, ast.Class) and tree.external is not None:
            return True
        # A function is generated when first called, see Generator.get_function
        if isinstance(tree, ast.Class) and _is_function(tree) and tree is not self.function:
            return True
        # The generator visits the body of a constructor/reduction itself, once per value
        if isinstance(tree, ast.ForArray) and self.generator is not None:
            return tree in self.generator.unrolled_for_arrays
        return skip

    def order_keys(self, keys: Iterable[str]):
        # Symbols must come before classes, as we need to access symbol values when creating
        # CasADi interpolant functions.
        return sorted(keys, key=lambda attr: 0 if attr == "symbols" else 1)


def _is_function(tree: ast.Class) -> bool:
    """Whether a class is a function, also when pure, impure or an operator function."""
    return tree.type.endswith("function")


def _array_to_mx(value):
    """Return value as a vector or matrix if it is an array literal, a (nested) list of elements."""
    if not isinstance(value, list):
        return value
    rows = []
    for row in value:
        if isinstance(row, list):
            if any(isinstance(e, list) or not ca.MX(e).is_scalar() for e in row):
                raise NotImplementedError("Array literals with more than two dimensions")
            row = ca.horzcat(*row)
        elif isinstance(row, (ca.MX, ca.DM)) and row.size1() > 1 and row.size2() > 1:
            raise NotImplementedError("Array literals with more than two dimensions")
        elif isinstance(row, (ca.MX, ca.DM)) and row.is_column() and row.numel() > 1:
            # An element that is a vector is a row of the matrix (MLS 10.4.1)
            row = row.T
        rows.append(row)
    return ca.vertcat(*rows)


def _has_casadi_element(value) -> bool:
    """Return whether the (nested) list of array literal elements contains a CasADi matrix."""
    return any(
        _has_casadi_element(e) if isinstance(e, list) else isinstance(e, (ca.MX, ca.DM))
        for e in value
    )


def _casadi_shape(shape: tuple) -> tuple:
    if len(shape) > 2:
        raise NotImplementedError("External function arguments with more than two dimensions")
    return tuple(shape) + (1,) * (2 - len(shape))


def _numeric_input(function: ExternalFunction, symbol: ast.Symbol, value):
    """Return a numeric CasADi value as the Python value of an input of an external function."""
    array = np.array(value)
    n_dims = ast.count_dimensions(symbol.dimensions)
    if n_dims == 0:
        scalar = float(array.ravel()[0])
        if function.is_external_object(symbol):
            return object_pointer(scalar)
        return int(round(scalar)) if function.is_integer(symbol) else scalar
    return array.ravel() if n_dims == 1 else array


def _hashable(value):
    """Return *value* with its arrays and lists as tuples."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_hashable(v) for v in value)
    return value


class ExternalCallbacks:
    """Callbacks of the external functions of a model, by function and call signature.

    Derivative functions that are not external are generated by *modelica_function*, which
    is only called during generation.
    """

    def __init__(
        self,
        functions: dict,
        owner: list,
        finite_differences: bool,
        modelica_function: Callable[[str], ca.Function],
    ):
        self.functions = functions
        # CasADi destroys a Callback with its Python object, so owner keeps them
        self.owner = owner
        self.finite_differences = finite_differences
        # Weak, as a callback outlives the generator, also in the traceback of its errors
        self._modelica_function = weakref.WeakMethod(modelica_function)
        self.modelica_functions = {}
        self.callbacks = {}
        # Functions already warned about using finite differences
        self.warned = set()

    def modelica_function(self, function_name: str) -> ca.Function:
        if function_name not in self.modelica_functions:
            generate = self._modelica_function()
            assert generate is not None, "the generator is gone"
            self.modelica_functions[function_name] = generate(function_name)
        return self.modelica_functions[function_name]

    def n_inputs(self, function_name: str) -> int:
        if function_name in self.functions:
            return len(self.functions[function_name].inputs)
        return self.modelica_function(function_name).n_in()

    def call(self, function_name: str, args: dict, bound: dict, derivative=False) -> list:
        """Call *function_name* with MX *args* and *bound* values, both by input index.

        A *derivative* function does not warn about finite differences of its own.
        """
        if function_name not in self.functions:
            assert not bound, "a function with bound inputs is only called as external"
            return self.modelica_function(function_name).call([args[i] for i in sorted(args)])
        function = self.functions[function_name]
        shapes = {}
        for i, arg in args.items():
            n_dims = ast.count_dimensions(function.inputs[i].dimensions)
            shapes[i] = () if n_dims == 0 else (arg.numel(),) if n_dims == 1 else arg.shape
        constant = frozenset(i for i, arg in args.items() if not ca.symvar(arg)) | set(bound)
        signature = (tuple(sorted(shapes.items())), _hashable(sorted(bound.items())), constant)
        key = (function_name, *signature)
        callback = self.callbacks.get(key)
        if callback is None:
            name = "{}_{}".format(function_name.replace(".", "_"), len(self.callbacks))
            callback = ExternalFunctionCallback(
                name, function, shapes, bound, constant, self, derivative
            )
            self.callbacks[key] = callback
            self.owner.append(callback)
        return callback.call([args[i] for i in sorted(args)])


class ExternalFunctionCallback(ca.Callback):
    """CasADi function that calls an external function numerically (MLS 12.9).

    Inputs bound at the call site, such as strings, are not inputs of the CasADi function.
    Sensitivities come from the derivative functions of the function (MLS 12.7.1), or else
    from finite differences. The inputs in *constant* do not depend on any symbol.
    """

    def __init__(
        self,
        name: str,
        function: ExternalFunction,
        shapes: dict,
        bound: dict,
        constant: frozenset,
        callbacks: ExternalCallbacks,
        derivative: bool,
    ):
        ca.Callback.__init__(self)
        self.function = function
        self.bound = bound
        self.callbacks = callbacks
        self.free = [i for i in range(len(function.inputs)) if i not in bound]
        self.input_shapes = [shapes[i] for i in self.free]
        self.output_shapes = function.output_shapes(
            [shapes.get(i, np.shape(bound.get(i))) for i in range(len(function.inputs))]
        )
        for symbol in function.outputs:
            if function.is_string(symbol):
                raise NotImplementedError(
                    f"String output {symbol.name} of external function {function.name}"
                    " cannot be used in equations"
                )
        self.derivative = self._select_derivative(1, constant)
        self.second_derivative = None
        if self.derivative is None:
            self.second_derivative = self._select_derivative(2, constant)
        opts = {}
        if self.derivative is None and self.second_derivative is None:
            if callbacks.finite_differences:
                opts["enable_fd"] = True
                if not derivative and function.name not in callbacks.warned:
                    callbacks.warned.add(function.name)
                    logger.warning(
                        "External function %s has no derivative function, its sensitivities"
                        " use finite differences",
                        function.name,
                    )
        self.construct(name, opts)

    def get_n_in(self):
        return len(self.free)

    def get_n_out(self):
        return len(self.output_shapes)

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(*_casadi_shape(self.input_shapes[i]))

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(*_casadi_shape(self.output_shapes[i]))

    def eval(self, arg):
        inputs = [self.bound.get(i) for i in range(len(self.function.inputs))]
        for index, value in zip(self.free, arg):
            inputs[index] = _numeric_input(self.function, self.function.inputs[index], value)
        outputs = self.function(*inputs)
        return [
            ca.DM(np.asarray(value, dtype=float).reshape(_casadi_shape(shape)))
            for value, shape in zip(outputs, self.output_shapes)
        ]

    def _select_derivative(self, order: int, constant: frozenset):
        """Return the first derivative annotation of *order* valid for this call (MLS 12.7.1)."""
        inputs = self.function.inputs
        for annotation in self.function.tree.derivatives:
            if annotation.order != order:
                continue
            # Valid only if the zeroDerivative inputs cannot vary
            zero = annotation.zero_derivative
            if any(s.name in zero and i not in constant for i, s in enumerate(inputs)):
                continue
            if annotation.function not in self.callbacks.functions:
                if self.bound:
                    # A Modelica function cannot take the bound inputs, such as strings
                    continue
                # Generated now, as CasADi may ask for sensitivities after generation
                self.callbacks.modelica_function(annotation.function)
            return annotation
        return None

    def has_forward(self, nfwd):
        return self.derivative is not None or self.second_derivative is not None

    def _differentiable(self, annotation, inputs: list) -> list:
        """Return the indices of the Real *inputs* that have a derivative input (MLS 12.7.1)."""
        excluded = set(annotation.no_derivative) | set(annotation.zero_derivative)
        return [
            i
            for i, symbol in enumerate(inputs)
            if str(symbol.type) == "Real" and symbol.name not in excluded
        ]

    def _derivative_outputs(self, outputs: list) -> list:
        """Map the outputs of a derivative function to the outputs, zero if not Real."""
        result, it = [], iter(outputs)
        for symbol, shape in zip(self.function.outputs, self.output_shapes):
            real = str(symbol.type) == "Real"
            result.append(next(it) if real else ca.MX.zeros(*_casadi_shape(shape)))
        return result

    def _first_order(self, x: dict, seeds: dict) -> list:
        """Directional derivative from the derivative function: df(x, s)."""
        annotation = self.derivative
        n = len(self.function.inputs)
        der_inputs = self._differentiable(annotation, self.function.inputs)
        args = dict(x)
        for j, i in enumerate(der_inputs):
            args[n + j] = seeds[i]
        outputs = self.callbacks.call(annotation.function, args, self.bound, True)
        return self._derivative_outputs(outputs)

    def _second_order(self, x: dict, seeds: dict) -> list:
        """Directional derivative of a derivative function from its order 2 function.

        This function is d(z, dz) = f'(z) dz, linear in dz, and the order 2 function gives
        f''(z)[a, a] at (z, a, 0), so its mixed term follows by polarization.
        """
        annotation = self.second_derivative
        n = len(self.function.inputs)
        n_der = self.callbacks.n_inputs(annotation.function) - n
        z_inputs = self._differentiable(annotation, self.function.inputs[: n - n_der])
        if len(z_inputs) != n_der:
            raise NotImplementedError(
                f"Order 2 derivative {annotation.function} of {self.function.name}: cannot pair"
                " its inputs with the derivative inputs"
            )
        dz = [n - n_der + j for j in range(n_der)]

        def d(values: dict) -> list:
            return self.callbacks.call(self.function.name, values, self.bound, True)

        def d2(directions: list) -> list:
            args = dict(x)
            for j, (i, direction) in enumerate(zip(dz, directions)):
                args[i] = direction
                args[n + j] = ca.MX.zeros(*direction.shape)
            return self.callbacks.call(annotation.function, args, self.bound, True)

        linear = d({**x, **{i: seeds[i] for i in dz}})
        sx = [seeds[i] for i in z_inputs]
        nominal = [x[i] for i in dz]
        both = d2([a + b for a, b in zip(nominal, sx)])
        mixed = [0.5 * (ab - a - b) for ab, a, b in zip(both, d2(nominal), d2(sx))]
        return [lin + m for lin, m in zip(linear, self._derivative_outputs(mixed))]

    def get_forward(self, nfwd, name, inames, onames, opts):
        x = [ca.MX.sym(f"x{i}", self.sparsity_in(i)) for i in range(self.get_n_in())]
        y = [ca.MX.sym(f"y{i}", self.sparsity_out(i)) for i in range(self.get_n_out())]
        seeds = [
            ca.MX.sym(f"s{i}", ca.repmat(self.sparsity_in(i), 1, nfwd))
            for i in range(self.get_n_in())
        ]
        x_by_index = dict(zip(self.free, x))
        directions = []
        for k in range(nfwd):
            seeds_k = {
                i: s[:, k * xi.size2() : (k + 1) * xi.size2()]
                for i, s, xi in zip(self.free, seeds, x)
            }
            if self.derivative is not None:
                directions.append(self._first_order(x_by_index, seeds_k))
            else:
                directions.append(self._second_order(x_by_index, seeds_k))
        sensitivities = [ca.horzcat(*outputs) for outputs in zip(*directions)]
        return ca.Function(name, x + y + seeds, sensitivities, inames, onames, opts)


class LocalObjectsCallback(ca.Callback):
    """A function with protected external objects, built at entry and destroyed at return.

    *body* takes the function inputs followed by the ids of the objects, and *constructors*
    gives, per object in construction order, its constructor, destructor and a function of
    the inputs and earlier ids that returns the numeric constructor arguments, with *bound*
    holding the others (MLS 12.9.7).
    """

    def __init__(self, name: str, body: ca.Function, constructors: list, opts: dict):
        ca.Callback.__init__(self)
        self.body = body
        self.constructors = constructors
        self.n_inputs = body.n_in() - len(constructors)
        self.construct(name, opts)

    def get_n_in(self):
        return self.n_inputs

    def get_n_out(self):
        return self.body.n_out()

    def get_sparsity_in(self, i):
        return self.body.sparsity_in(i)

    def get_sparsity_out(self, i):
        return self.body.sparsity_out(i)

    def eval(self, arg):
        objects = []
        try:
            for constructor, destructor, args_function, bound in self.constructors:
                numeric = iter(args_function.call(list(arg) + [ca.DM(o.id) for o in objects]))
                args = []
                for i, symbol in enumerate(constructor.inputs):
                    if i in bound:
                        args.append(bound[i])
                        continue
                    args.append(_numeric_input(constructor, symbol, next(numeric)))
                (pointer,) = constructor(*args)
                objects.append(ExternalObject(pointer, destructor))
            return self.body.call(list(arg) + [ca.DM(o.id) for o in objects])
        finally:
            # An object may hold one constructed before it
            for o in reversed(objects):
                o.release()


class Generator(TreeListener):
    def __init__(self, root: ast.Tree, class_name: str, options: Dict[str, bool]):
        super(Generator, self).__init__()
        self.src = {}
        self.model = Model()
        self.root = root
        c = self.root.classes[class_name]
        self.nodes = {c: {"time": self.model.time}}
        self.derivative = {}
        self.for_loops = deque()
        # Per reduction ForArray: builds the sum of its values inside the map
        self.reduction_sums = {}
        # The constructors/reductions that are built value by value, with values of their iterator
        self.unrolled_for_arrays = {}
        self.functions = {}
        self.entered_classes = deque()
        self.map_mode = "inline" if options["unroll_loops"] else "serial"
        self.function_mode = (True, False) if options["inline_functions"] else (False, True)
        self.delay_counter = 0
        self.external_library_paths = options["external_library_paths"]
        self.external_finite_differences = options["external_finite_differences"]
        # The tree before flattening, which still has the enumeration types
        self.source_tree: Optional[ast.Tree] = None
        self.model_name = class_name
        self._external = None
        # Ids of the model's external objects by symbol name
        self.external_objects = {}
        # The model's external object symbols not yet constructed, and those being constructed
        self._unconstructed_objects: Dict[str, ast.Symbol] = {}
        self._constructing_objects: set = set()
        # Impure external functions already warned about
        self.purity_warned = set()

        # NOTE: Part of MTensor workaround.
        self._expand_vectors_enabled = options["expand_vectors"]

    @property
    def current_class(self):
        return self.entered_classes[-1]

    def _ast_symbols_to_variables(self, ast_symbols, differentiate=False):
        variables = []
        for ast_symbol in ast_symbols:
            mx_symbol = self.get_mx(ast_symbol)
            modelica_shape = mx_symbol._modelica_shape
            if mx_symbol.is_empty():
                continue
            if differentiate:
                mx_symbol = self.get_derivative(mx_symbol)
                mx_symbol._modelica_shape = modelica_shape
            python_type = self.get_python_type(ast_symbol)
            if python_type == str:
                variable = StringVariable(mx_symbol.name())

                for a in ["value", "start", "fixed"]:
                    v = self.get_mx(getattr(ast_symbol, a))
                    if v is not None:
                        setattr(variable, a, v)

                variable.prefixes = ast_symbol.prefixes
            else:
                variable = Variable(mx_symbol, python_type)
                if not differentiate:
                    # Count the dimensions along the component path, as vector expansion does
                    n_dims = sum(1 for dims in modelica_shape for d in dims if d is not None)
                    for a in ast.Symbol.ATTRIBUTES:
                        v = self.get_mx(getattr(ast_symbol, a))
                        if isinstance(v, list) and _has_casadi_element(v) and n_dims <= 2:
                            # Lists of numbers and 3D literals stay lists, which vector expansion indexes
                            v = _array_to_mx(v)
                        if v is not None:
                            if isinstance(v, ca.DM) and all(x == (None,) for x in modelica_shape):
                                # Scalar numeric type that behaves like an array.
                                # Coerce to Python type to avoid interpretation
                                # issues.
                                v = python_type(v)
                            elif isinstance(v, (float, int)) and not isinstance(v, python_type):
                                # We skip booleans for now, as users likely depend
                                # on them being integer/float-like.
                                try:
                                    v = python_type(v)
                                except (OverflowError, ValueError):
                                    # Cannot convert NaN/infs to integer
                                    pass

                            setattr(variable, a, v)
                    variable.prefixes = ast_symbol.prefixes
            variables.append(variable)
        return variables

    def enterClass(self, tree):
        logger.debug("enterClass {}".format(tree.name))

        self.entered_classes.append(tree)
        self.nodes.setdefault(tree, {})
        if not _is_function(tree) and tree.external_objects:
            self._construct_external_objects(tree)

    def exitClass(self, tree):
        logger.debug("exitClass {}".format(tree.name))

        if _is_function(tree):
            # Already handled previously
            self.entered_classes.pop()
            return

        ode_states = []
        alg_states = []
        inputs = []
        constants = []
        parameters = []
        symbols = sorted(tree.symbols.values(), key=lambda x: x.order)
        for s in symbols:
            if "constant" in s.prefixes:
                constants.append(s)
            elif "parameter" in s.prefixes:
                parameters.append(s)
            elif "input" in s.prefixes:
                inputs.append(s)
            elif "state" in s.prefixes:
                ode_states.append(s)
            else:
                alg_states.append(s)

        self.model.states = self._ast_symbols_to_variables(ode_states)
        self.model.der_states = self._ast_symbols_to_variables(ode_states, differentiate=True)
        self.model.alg_states = self._ast_symbols_to_variables(alg_states)
        all_constants = self._ast_symbols_to_variables(constants)
        self.model.constants = [c for c in all_constants if isinstance(c, Variable)]
        self.model.string_constants = [c for c in all_constants if isinstance(c, StringVariable)]
        all_parameters = self._ast_symbols_to_variables(parameters)
        self.model.parameters = [p for p in all_parameters if isinstance(p, Variable)]
        self.model.string_parameters = [p for p in all_parameters if isinstance(p, StringVariable)]

        # We extend the input list, as it is already populated with delayed states.
        self.model.inputs.extend(self._ast_symbols_to_variables(inputs))

        # The outputs are a list of strings of state names. Specifying
        # multiple aliases of the same state is allowed.
        self.model.outputs = [
            v.symbol.name()
            for v in itertools.chain(self.model.states, self.model.alg_states)
            if "output" in v.prefixes
        ]

        def discard_empty(eqs):
            return list(filter(lambda x: not ca.MX(x).is_empty(), eqs))

        self.model.equations = discard_empty([self.get_mx(e) for e in tree.equations])
        self.model.initial_equations = discard_empty(
            [self.get_mx(e) for e in tree.initial_equations]
        )

        if len(tree.statements) + len(tree.initial_statements) > 0:
            raise NotImplementedError("Statements are currently supported inside functions only")

        self.entered_classes.pop()

    def exitArray(self, tree):
        self.src[tree] = [self.get_mx(e) for e in tree.values]

    def exitPrimary(self, tree):
        self.src[tree] = tree.value

    def enterIndexedExpression(self, tree):
        if _reads(tree.indices, "end"):
            raise NotImplementedError("'end' in a subscript of a parenthesized expression")
        for f in self.for_loops:
            if _reads(tree.indices, f.name):
                raise NotImplementedError(
                    f"The iterator {f.name} in a subscript of a parenthesized expression"
                )

    def exitIndexedExpression(self, tree):
        if len(tree.indices) > 2:
            raise NotImplementedError("More than two subscripts of a parenthesized expression")
        expr = ca.MX(_array_to_mx(self.get_mx(tree.expression)))
        indices = [
            self._expression_subscript(index, dim) for index, dim in zip(tree.indices, expr.size())
        ]
        if len(indices) == 2:
            self.src[tree] = expr[indices[0], indices[1]]
        else:
            # A single subscript selects an element of a vector (a column) or a row of a matrix,
            # which is a vector and so a column as well
            self.src[tree] = ca.transpose(expr[indices[0], :])

    def _expression_subscript(self, index, dim: int) -> int:
        """Return the zero-based value of a subscript of a parenthesized expression."""
        if isinstance(index, ast.Slice):
            raise NotImplementedError("Slices of a parenthesized expression")
        value = self.get_integer(index)
        if not isinstance(value, int):
            raise NotImplementedError("A subscript of a parenthesized expression has no value")
        if value <= 0 or value > dim:
            raise ValueError(
                "Index {} of a parenthesized expression is out of bounds. "
                "Index should be in range [1,{}] "
                "(Modelica uses 1-based indexing).".format(value, dim)
            )
        return value - 1

    def exitExpression(self, tree):
        if isinstance(tree.operator, ast.ComponentRef):
            op = tree.operator.name
        else:
            op = tree.operator

        if op == "*":
            op = "mtimes"  # .* differs from *
        if op.startswith("."):
            op = op[1:]

        logger.debug("exitExpression")

        n_operands = len(tree.operands)
        if op == "der":
            v = _array_to_mx(self.get_mx(tree.operands[0]))
            src = self.get_derivative(v)
        elif op == "-" and n_operands == 1:
            src = -_array_to_mx(self.get_mx(tree.operands[0]))
        elif op == "+" and n_operands == 1:
            src = self.get_mx(tree.operands[0])
        elif op == "not" and n_operands == 1:
            src = ca.if_else(_array_to_mx(self.get_mx(tree.operands[0])), 0, 1, True)
        elif op == "mtimes":
            assert n_operands >= 2
            src = _array_to_mx(self.get_mx(tree.operands[0]))
            for i in tree.operands[1:]:
                src = ca.mtimes(src, _array_to_mx(self.get_mx(i)))
        elif op == "transpose" and n_operands == 1:
            src = _array_to_mx(self.get_mx(tree.operands[0])).T
        elif op == "array" and n_operands == 1 and isinstance(tree.operands[0], ast.ForArray):
            # array(expr for i in range) is {expr for i in range} (MLS 10.4.1)
            src = self.get_mx(tree.operands[0])
        elif op in ("sum", "min", "max", "product") and n_operands == 1:
            v = _array_to_mx(self.get_mx(tree.operands[0]))
            # The results for an empty array are given by MLS 3.7, table 10.3.
            is_empty = ca.MX(v).is_empty()
            # f(expr for i in range), not f({expr for i in range}) which is f of an array
            is_reduction = isinstance(tree.operands[0], ast.ForArray) and tree.operands[0].reduction
            if is_reduction and op != "sum" and ca.MX(v).size2() > 1:
                raise NotImplementedError(
                    f"The body of a {op} reduction must be a scalar (MLS 10.3.4.1)"
                )
            if op == "sum" and is_reduction and tree.operands[0] in self.reduction_sums:
                # A reduction adds the values of its body, which may be vectors
                src = self.reduction_sums[tree.operands[0]]()
            elif op == "sum" and is_reduction:
                # The map is skipped for an empty range
                src = ca.sum1(v).T
            elif op == "sum":
                # Over all elements, also those of a matrix or of a row
                src = ca.sum1(ca.vec(v))
            elif op == "min":
                src = sys.float_info.max if is_empty else ca.mmin(v)
            elif op == "max":
                src = -sys.float_info.max if is_empty else ca.mmax(v)
            else:
                src = functools.reduce(operator.mul, ca.vertsplit(ca.vec(v)), 1)
        elif op == "linspace" and n_operands == 3:
            a = self.get_mx(tree.operands[0])
            b = self.get_mx(tree.operands[1])
            n_steps = self.get_integer(tree.operands[2])
            src = ca.linspace(a, b, n_steps)
        elif op == "fill" and n_operands == 2:
            val = self.get_mx(tree.operands[0])
            n_row = self.get_integer(tree.operands[1])
            src = val * ca.DM.ones(n_row)
        elif op == "fill" and n_operands == 3:
            val = self.get_mx(tree.operands[0])
            n_row = self.get_integer(tree.operands[1])
            n_col = self.get_integer(tree.operands[2])
            src = val * ca.DM.ones(n_row, n_col)
        elif op == "zeros" and n_operands == 1:
            n_row = self.get_integer(tree.operands[0])
            src = ca.DM.zeros(n_row)
        elif op == "zeros" and n_operands == 2:
            n_row = self.get_integer(tree.operands[0])
            n_col = self.get_integer(tree.operands[1])
            src = ca.DM.zeros(n_row, n_col)
        elif op == "ones" and n_operands == 1:
            n_row = self.get_integer(tree.operands[0])
            src = ca.DM.ones(n_row)
        elif op == "ones" and n_operands == 2:
            n_row = self.get_integer(tree.operands[0])
            n_col = self.get_integer(tree.operands[1])
            src = ca.DM.ones(n_row, n_col)
        elif op == "identity" and n_operands == 1:
            n = self.get_integer(tree.operands[0])
            src = ca.DM.eye(n)
        elif op == "diagonal" and n_operands == 1:
            diag = self.get_mx(tree.operands[0])
            if isinstance(diag, list):
                if any(isinstance(e, list) or ca.MX(e).numel() != 1 for e in diag):
                    raise ValueError("The argument of diagonal() must be a vector")
                diag = ca.vertcat(*diag)
            if not diag.is_vector():
                # ca.diag of a matrix would return its diagonal instead
                raise ValueError("The argument of diagonal() must be a vector")
            src = ca.diag(diag)
        elif op == "cat":
            axis = self.get_integer(tree.operands[0])
            assert axis == 1, "Currently only concatenation on first axis is supported"

            src = ca.vertcat(*[_array_to_mx(self.get_mx(op)) for op in tree.operands[1:]])
        elif op == "delay" and n_operands in (2, 3):
            # The optional delayMax only bounds delayTime
            expr = _array_to_mx(self.get_mx(tree.operands[0]))
            duration = self.get_mx(tree.operands[1])

            src = _new_mx("_pymoca_delay_{}".format(self.delay_counter), *expr.size())
            self.delay_counter += 1

            for f in self.for_loops:
                syms = set(ca.symvar(expr))
                if syms.intersection(f.indexed_symbols):
                    f.register_indexed_symbol(
                        src, lambda i: i, True, tree.operands[0], f.index_variable
                    )

            self.model.delay_states.append(src.name())
            self.model.inputs.append(Variable(src))

            delay_argument = DelayArgument(expr, duration)
            self.model.delay_arguments.append(delay_argument)
        elif op == "_pymoca_interp1d" and n_operands >= 3 and n_operands <= 4:
            entered_class = self.entered_classes[-1]
            if isinstance(tree.operands[0], ast.ComponentRef):
                xp = self.get_mx(entered_class.symbols[tree.operands[0].name].value)
            else:
                xp = self.get_mx(tree.operands[0])
            if isinstance(tree.operands[1], ast.ComponentRef):
                yp = self.get_mx(entered_class.symbols[tree.operands[1].name].value)
            else:
                yp = self.get_mx(tree.operands[1])
            arg = self.get_mx(tree.operands[2])
            if n_operands == 4:
                assert isinstance(tree.operands[3], ast.Primary)
                mode = tree.operands[3].value
            else:
                mode = "linear"
            func = ca.interpolant("interpolant", mode, [xp], yp)
            src = func(arg)
        elif op == "_pymoca_interp2d" and n_operands >= 5 and n_operands <= 6:
            entered_class = self.entered_classes[-1]
            if isinstance(tree.operands[0], ast.ComponentRef):
                xp = self.get_mx(entered_class.symbols[tree.operands[0].name].value)
            else:
                xp = self.get_mx(tree.operands[0])
            if isinstance(tree.operands[1], ast.ComponentRef):
                yp = self.get_mx(entered_class.symbols[tree.operands[1].name].value)
            else:
                yp = self.get_mx(tree.operands[1])
            if isinstance(tree.operands[2], ast.ComponentRef):
                zp = self.get_mx(entered_class.symbols[tree.operands[2].name].value)
            else:
                zp = self.get_mx(tree.operands[2])
            arg_1 = self.get_mx(tree.operands[3])
            arg_2 = self.get_mx(tree.operands[4])
            if n_operands == 6:
                assert isinstance(tree.operands[5], ast.Primary)
                mode = tree.operands[5].value
            else:
                mode = "linear"
            func = ca.interpolant("interpolant", mode, [xp, yp], np.array(zp).ravel(order="F"))
            src = func(ca.vertcat(arg_1, arg_2))
        elif op in self.root.classes and self.root.classes[op].external is not None:
            src = ca.vertcat(*self._call_external(op, tree.operands))
        elif op in OP_MAP and n_operands == 2:
            lhs = ca.MX(_array_to_mx(self.get_mx(tree.operands[0])))
            rhs = ca.MX(_array_to_mx(self.get_mx(tree.operands[1])))
            lhs_op = getattr(lhs, OP_MAP[op])
            src = lhs_op(rhs)
        elif op in OP_MAP and n_operands == 1:
            lhs = ca.MX(_array_to_mx(self.get_mx(tree.operands[0])))
            lhs_op = getattr(lhs, OP_MAP[op])
            src = lhs_op()
        else:
            src = ca.MX(_array_to_mx(self.get_mx(tree.operands[0])))
            # Check for built-in operations, such as the
            # elementary functions, first.
            if hasattr(src, op) and n_operands <= 2:
                if n_operands == 1:
                    src = ca.MX(_array_to_mx(self.get_mx(tree.operands[0])))
                    src = getattr(src, op)()
                else:
                    lhs = ca.MX(_array_to_mx(self.get_mx(tree.operands[0])))
                    rhs = ca.MX(_array_to_mx(self.get_mx(tree.operands[1])))
                    lhs_op = getattr(lhs, op)
                    src = lhs_op(rhs)
            else:
                func = self.get_function(op)
                src = ca.vertcat(
                    *func.call(
                        [_array_to_mx(self.get_mx(operand)) for operand in tree.operands],
                        *self.function_mode,
                    )
                )

        self.src[tree] = src

    def exitIfExpression(self, tree):
        logger.debug("exitIfExpression")

        assert len(tree.conditions) + 1 == len(tree.expressions)

        src = _array_to_mx(self.get_mx(tree.expressions[-1]))
        for cond_index in range(len(tree.conditions)):
            cond = self.get_mx(tree.conditions[-(cond_index + 1)])
            expr1 = _array_to_mx(self.get_mx(tree.expressions[-(cond_index + 2)]))

            src = ca.if_else(cond, expr1, src, True)

        self.src[tree] = src

    def exitEquation(self, tree):
        logger.debug("exitEquation")

        if isinstance(tree.left, list):
            src_left = ca.vertcat(*[self.get_mx(c) for c in tree.left])
        else:
            src_left = self.get_mx(tree.left)

        if isinstance(tree.right, list):
            src_right = ca.vertcat(*[self.get_mx(c) for c in tree.right])
        else:
            src_right = self.get_mx(tree.right)

        src_left = ca.MX(_array_to_mx(src_left))
        src_right = ca.MX(_array_to_mx(src_right))

        # According to the Modelica spec,
        # "It is possible to omit left hand side component references and/or
        #  truncate the left hand side list in order to discard outputs from
        #  a function call."
        if isinstance(tree.right, ast.Expression) and tree.right.operator in self.root.classes:
            if src_left.size1() < src_right.size1():
                src_right = src_right[0 : src_left.size1()]
        if isinstance(tree.left, ast.Expression) and tree.left.operator in self.root.classes:
            if src_left.size1() > src_right.size1():
                src_left = src_left[0 : src_right.size1()]

        # If dimensions between the lhs and rhs do not match, but the dimensions of lhs
        # and transposed rhs do match, transpose the rhs.
        if src_left.shape != src_right.shape and src_left.shape == src_right.shape[::-1]:
            src_right = ca.transpose(src_right)

        self.src[tree] = src_left - src_right

    def enterForEquation(self, tree):
        logger.debug("enterForEquation")

        self.for_loops.append(ForLoop(self, tree))

    def exitForEquation(self, tree):
        logger.debug("exitForEquation")

        f = self.for_loops.pop()
        if len(f.values) > 0:
            indexed_symbols = list(f.indexed_symbols.keys())
            args = [f.index_variable] + indexed_symbols
            expr = ca.vcat([ca.vec(self.get_mx(e)) for e in tree.equations])
            free_vars = ca.symvar(expr)

            arg_names = [arg.name() for arg in args]
            free_vars = [e for e in free_vars if e.name() not in arg_names]
            all_args = args + free_vars
            F = ca.Function("loop_body", all_args, [expr])

            indexed_symbols_full = []
            for k in indexed_symbols:
                s = f.indexed_symbols[k]
                indices = s.indices
                try:
                    i = self.model.delay_states.index(k.name())
                except ValueError:
                    orig_symbol = self.nodes[self.current_class][s.tree.name]
                else:
                    # We are missing a similarly shaped delayed symbol. Make a new one with the appropriate shape.
                    delay_symbol = self.model.delay_arguments[i]

                    # We need to figure out the shape of the expression that
                    # we are delaying. The symbols that can occur in the delay
                    # expression should have been encountered before this
                    # iteration of the loop. The assert statement below covers
                    # this.
                    delay_expr_args = free_vars + all_args[: len(indexed_symbols_full) + 1]
                    assert set(ca.symvar(delay_symbol.expr)).issubset(delay_expr_args)

                    f_delay_expr = ca.Function("delay_expr", delay_expr_args, [delay_symbol.expr])
                    f_delay_map = f_delay_expr.map(
                        "map", self.map_mode, len(f.values), list(range(len(free_vars))), []
                    )
                    [res] = f_delay_map.call(free_vars + [f.values] + indexed_symbols_full)
                    res = res.T

                    # Make the symbol with the appropriate size, and replace the old symbol with the new one.
                    orig_symbol = _new_mx(k.name(), *res.size())
                    assert (
                        res.size1() == 1 or res.size2() == 1
                    ), "Slicing does not yet work with 2-D indices"
                    indices = slice(None, None)

                    model_input = next(x for x in self.model.inputs if x.symbol.name() == k.name())
                    model_input.symbol = orig_symbol
                    self.model.delay_arguments[i] = DelayArgument(res, delay_symbol.duration)

                indexed_symbol = orig_symbol[indices]
                if s.transpose:
                    indexed_symbol = ca.transpose(indexed_symbol)
                indexed_symbols_full.append(indexed_symbol)

            Fmap = F.map(
                "map", self.map_mode, len(f.values), list(range(len(args), len(all_args))), []
            )
            res = Fmap.call([f.values] + indexed_symbols_full + free_vars)

            self.src[tree] = res[0].T
        else:
            # The body was visited but gives no equations, so its delays do not exist
            dropped = set(self.model.delay_states[f.first_delay :])
            del self.model.delay_states[f.first_delay :]
            del self.model.delay_arguments[f.first_delay :]
            self.model.inputs = [v for v in self.model.inputs if v.symbol.name() not in dropped]
            self.src[tree] = ca.MX()

    def exitIfEquation(self, tree):
        logger.debug("exitIfEquation")

        # Check if every equation block contains the same number of equations
        if len({len(x) for x in tree.blocks}) != 1:
            raise Exception("Every branch in an if-equation needs the same number of equations.")

        # NOTE: We currently assume that we always have an else-clause. This
        # is not strictly necessary, see the Modelica Spec on if equations.
        assert tree.conditions[-1] is True

        src = ca.vertcat(*[self.get_mx(e) for e in tree.blocks[-1]])

        for cond_index in range(1, len(tree.conditions)):
            cond = self.get_mx(tree.conditions[-(cond_index + 1)])
            expr1 = ca.vertcat(*[self.get_mx(e) for e in tree.blocks[-(cond_index + 1)]])
            src = ca.if_else(cond, expr1, src, True)

        self.src[tree] = src

    def exitAssignmentStatement(self, tree):
        logger.debug("exitAssignmentStatement")

        all_assignments = []

        expr = _array_to_mx(self.get_mx(tree.right))
        for component_ref in tree.left:
            all_assignments.append(Assignment(self.get_mx(component_ref), expr))

        self.src[tree] = all_assignments

    def exitIfStatement(self, tree):
        logger.debug("exitIfStatement")

        # We assume an equal number of statements per branch.
        # Furthermore, we assume that every branch assigns to the same variables.
        assert len({len(x) for x in tree.blocks}) == 1

        # NOTE: We currently assume that we always have an else-clause. This
        # is not strictly necessary, see the Modelica Spec on if statements.
        assert tree.conditions[-1] is True

        expanded_blocks = OrderedDict()

        for b in tree.blocks:
            for s in b:
                assignments = self.get_mx(s)
                for assignment in assignments:
                    expanded_blocks.setdefault(assignment.left, []).append(assignment.right)

        assert len({len(x) for x in expanded_blocks.values()}) == 1

        all_assignments = []

        for lhs, values in expanded_blocks.items():
            # Set default value to else block, and then loop in reverse over all branches
            src = values[-1]
            for cond, rhs in zip(tree.conditions[-2::-1], values[-2::-1]):
                cond = self.get_mx(cond)
                src = ca.if_else(cond, rhs, src, True)

            all_assignments.append(Assignment(lhs, src))

        self.src[tree] = all_assignments

    def enterForStatement(self, tree):
        logger.debug("enterForStatement")

        self.for_loops.append(ForLoop(self, tree))

    def exitForStatement(self, tree):
        logger.debug("exitForStatement")

        f = self.for_loops.pop()
        if len(f.values) > 0:
            indexed_symbols = list(f.indexed_symbols.keys())
            args = [f.index_variable] + indexed_symbols
            expr = ca.vcat([ca.vec(self.get_mx(e.right)) for e in tree.statements])
            free_vars = ca.symvar(expr)

            arg_names = [arg.name() for arg in args]
            free_vars = [e for e in free_vars if e.name() not in arg_names]
            all_args = args + free_vars
            F = ca.Function("loop_body", all_args, [expr])

            indexed_symbols_full = []
            for k in indexed_symbols:
                s = f.indexed_symbols[k]
                orig_symbol = self.nodes[self.current_class][s.tree.name]
                indexed_symbol = orig_symbol[s.indices]
                if s.transpose:
                    indexed_symbol = ca.transpose(indexed_symbol)
                indexed_symbols_full.append(indexed_symbol)

            Fmap = F.map(
                "map", self.map_mode, len(f.values), list(range(len(args), len(all_args))), []
            )
            res = Fmap.call([f.values] + indexed_symbols_full + free_vars)

            # Split into a list of statements
            variables = [
                assignment.left
                for statement in tree.statements
                for assignment in self.get_mx(statement)
            ]
            all_assignments = []
            for i in range(len(f.values)):
                for j, variable in enumerate(variables):
                    all_assignments.append(Assignment(variable, res[0][j, i].T))

            self.src[tree] = all_assignments
        else:
            self.src[tree] = []

    def enterForArray(self, tree):
        logger.debug("enterForArray")

        if len(tree.indices) != 1:
            raise NotImplementedError("Array constructors/reductions with several iterators")
        index = tree.indices[0]
        if _range_reads(tree.expression, index.name):
            # A range in the body depends on the iterator: no common form to map, build per value
            if not isinstance(index.expression, ast.Slice):
                raise NotImplementedError(
                    f"Only a range expression is supported as the range of iterator {index.name}"
                )
            e = index.expression
            bounds = [self.get_range_bound(b, index.name) for b in (e.start, e.step, e.stop)]
            self.unrolled_for_arrays[tree] = range_values(*bounds)
            return
        self.for_loops.append(ForLoop(self, tree))

    def _unrolled_for_array(self, tree):
        """Build a constructor/reduction from its body for each value of the iterator."""
        name = tree.indices[0].name
        first_delay = len(self.model.delay_states)
        rows = []
        for value in self.unrolled_for_arrays.pop(tree):
            body = _with_value(tree.expression, name, value)
            GeneratorWalker(self).handle_walk(self, body)
            expr = ca.MX(_array_to_mx(self.get_mx(body)))
            if not expr.is_vector():
                raise NotImplementedError(
                    f"The body of an array constructor/reduction over {name} must be a scalar"
                    " or a vector"
                )
            rows.append(ca.vec(expr).T)
        if len(self.model.delay_states) > first_delay:
            raise NotImplementedError(
                f"delay() in an array constructor/reduction over {name} is not supported"
            )
        if len({row.size2() for row in rows}) > 1:
            raise NotImplementedError(
                f"The body of the array constructor/reduction over {name} has a size that depends"
                f" on {name}"
            )
        if not rows:
            return ca.MX(0, 1)
        result = ca.vertcat(*rows)
        # Rows of numbers give numbers, as a map over numbers does
        return ca.evalf(result) if not ca.symvar(result) else result

    def exitForArray(self, tree):
        logger.debug("exitForArray")

        if tree in self.unrolled_for_arrays:
            self.src[tree] = self._unrolled_for_array(tree)
            return

        # Before leaving the loop: a bare component reference is only looked up on demand
        expr = ca.MX(_array_to_mx(self.get_mx(tree.expression)))
        f = self.for_loops.pop()
        # A later visit of this node has its own loop and must not find these symbols
        for ref in f.component_refs:
            self.src.pop(ref, None)
        if len(self.model.delay_states) > f.first_delay:
            raise NotImplementedError(
                f"delay() in an array constructor/reduction over {f.name} is not supported"
            )
        if not expr.is_vector():
            raise NotImplementedError(
                f"The body of an array constructor/reduction over {f.name} must be a scalar"
                " or a vector"
            )
        expr = ca.vec(expr)
        if len(f.values) == 0:
            self.src[tree] = ca.MX(0, 1)
            return

        indexed_symbols = list(f.indexed_symbols.keys())
        args = [f.index_variable] + indexed_symbols

        arg_names = [arg.name() for arg in args]
        free_vars = [e for e in ca.symvar(expr) if e.name() not in arg_names]
        all_args = args + free_vars
        F = ca.Function("array_body", all_args, [expr])

        indexed_symbols_full = []
        for k in indexed_symbols:
            s = f.indexed_symbols[k]
            indexed_symbol = self.nodes[self.current_class][s.tree.name][s.indices]
            if s.transpose:
                indexed_symbol = ca.transpose(indexed_symbol)
            indexed_symbols_full.append(indexed_symbol)

        reduce_in = list(range(len(args), len(all_args)))
        map_args = [f.values] + indexed_symbols_full + free_vars

        def mapped(reduce_out):
            return F.map("map", self.map_mode, len(f.values), reduce_in, reduce_out).call(map_args)

        # One row per iterator value (MLS 10.4.1), which is a column for a scalar body
        self.src[tree] = mapped([])[0].T
        if tree.reduction:
            # For a sum reduction: the map adds the values of the body itself
            self.reduction_sums[tree] = lambda: mapped([0])[0]

    def get_integer(
        self, tree: Union[ast.Primary, ast.ComponentRef, ast.Expression, ast.Slice]
    ) -> Union[int, ca.MX, np.ndarray]:
        # CasADi needs to know the dimensions of symbols at instantiation.
        # We therefore need a mechanism to evaluate expressions that define dimensions of symbols.
        if isinstance(tree, ast.Primary):
            return None if tree.value is None else int(tree.value)
        if isinstance(tree, ast.ComponentRef):
            s = self.current_class.symbols[tree.name]
            assert s.type.name == "Integer"
            return self.get_integer(s.value)
        if isinstance(tree, ast.Expression):
            ret = self._evaluate_expression(tree, self.get_integer)
            if ret.is_constant():
                # We managed to evaluate the expression.  Assume the result to be integer.
                return int(ret)
            else:
                # Expression depends on other symbols.  Could not extract integer value.
                return ret
        if isinstance(tree, ast.Slice):
            start = self.get_integer(tree.start)
            step = self.get_integer(tree.step)
            stop = self.get_integer(tree.stop)
            return slice(start, stop, step)
        else:
            raise Exception("Unexpected node type {}".format(tree.__class__.__name__))

    def _evaluate_expression(self, tree: ast.Expression, value_of) -> ca.MX:
        """Return the expression with its symbols replaced by value_of(symbol value)."""
        # Make sure that the expression has been converted to MX by (re)visiting the
        # relevant part of the AST.
        ast_walker = GeneratorWalker(self)
        ast_walker.walk(self, tree)

        # Obtain expression
        expr = ca.MX(self.get_mx(tree))

        # Obtain the symbols it depends on
        free_vars = ca.symvar(expr)

        # Find the values of the symbols
        vals = []
        for free_var in free_vars:
            if (len(self.for_loops) > 0) and (free_var.name() == self.for_loops[-1].name):
                vals.append(self.for_loops[-1].index_variable)
            else:
                vals.append(value_of(self.current_class.symbols[free_var.name()].value))

        # Evaluate the expression
        F = ca.Function("get_integer", free_vars, [expr])
        return F.call(vals, *self.function_mode)[0]

    def get_range_bound(self, tree, iterator: str) -> Union[int, float]:
        """Return the value of a range bound, which unlike a dimension may be Real."""
        value = None
        if isinstance(tree, ast.Primary):
            value = tree.value
        elif isinstance(tree, ast.ComponentRef):
            symbol = self.current_class.symbols.get(tree.name)
            # The iterator of an enclosing loop hides a member of the same name
            if symbol is not None and not any(f.name == tree.name for f in self.for_loops):
                value = self.get_range_bound(symbol.value, iterator)
        elif isinstance(tree, ast.Expression):
            ret = self._evaluate_expression(tree, lambda v: self.get_range_bound(v, iterator))
            if ret.is_constant():
                value = float(ret)
                value = int(value) if value.is_integer() else value
        if not isinstance(value, (int, float)):
            raise NotImplementedError(f"The range of iterator {iterator} has no value here")
        return value

    @staticmethod
    def get_python_type(tree):
        if tree.type.name == "Boolean":
            return bool
        elif tree.type.name == "Integer":
            return int
        elif tree.type.name == "String":
            return str
        else:
            return float

    def get_shape(self, tree):
        return [[self.get_integer(d) for d in d_list] for d_list in tree.dimensions]

    def get_symbol(self, tree):
        # Create symbol
        shape = self.get_shape(tree)

        if any(isinstance(x, slice) for var_shape in shape for x in var_shape):
            # Symbol has unspecified dimensions. Value is specified, and
            # carries the correct dimensions.

            # We should only get slices as dimensions for a symbol if one of
            # the dimensions is unspecified, i.e. None.
            assert None in (
                itertools.chain.from_iterable(
                    (x.start, x.stop)
                    for var_shape in shape
                    for x in var_shape
                    if isinstance(x, slice)
                )
            )

            val_shape = np.array(self.src[tree.value]).shape

            # Check if specified dimensions agree between definition and value
            val_dim_i = -1
            for var_i, var_shape in enumerate(shape):
                for dim_i, dim_size in enumerate(var_shape):
                    if dim_size is None:
                        continue

                    val_dim_i += 1
                    if isinstance(dim_size, slice):
                        shape[var_i][dim_i] = val_shape[val_dim_i]
                        continue

                    if val_shape[val_dim_i] != dim_size:
                        raise Exception(
                            "Dimension {} of definition and value for symbol {} "
                            "differs: {} != {}".format(
                                val_dim_i + 1, tree.name, dim_size, val_shape[val_dim_i]
                            )
                        )

        tensor_shape = [d for var_shape in shape for d in var_shape if d is not None]
        if len(tensor_shape) > 2:
            # MX does not support this, so we have to use our own wrapper.
            if not self._expand_vectors_enabled:
                raise NotImplementedError(
                    "Cannot handle 3D+ arrays without setting 'expand_vectors'"
                )
            s = _MTensor(tree.name, *tensor_shape)
        else:
            s = _new_mx(tree.name, *tensor_shape)

        # Make a notion of the original shape, as MX is always 2D (even for 1D symbols),
        # and for nested classes we want to remember at which symbols to place indices.
        s._modelica_shape = tuple([tuple(var_shape) for var_shape in shape])

        self.nodes[self.current_class][tree.name] = s
        return s

    def _is_parameter_or_constant(self, name):
        symbol = self.current_class.symbols.get(name)
        return symbol is not None and (
            "parameter" in symbol.prefixes or "constant" in symbol.prefixes
        )

    def get_derivative(self, s):
        # Case 1: s is a constant, e.g. MX(5)
        if ca.MX(s).is_constant():
            return 0

        # Case 2: s is a symbol, e.g. MX(x)
        elif s.is_symbolic():
            if s.name() == "time":
                return 1
            elif self._is_parameter_or_constant(s.name()):
                return 0
            elif s.name() not in self.derivative:
                if len(self.for_loops) > 0 and s in self.for_loops[-1].indexed_symbols:
                    # Create a new indexed symbol, referencing to the for loop index inside the vector derivative symbol.
                    for_loop_symbol = self.for_loops[-1].indexed_symbols[s]
                    s_without_index = self.get_mx(ast.ComponentRef(name=for_loop_symbol.tree.name))
                    der_s_without_index = self.get_derivative(s_without_index)
                    if ca.MX(der_s_without_index).is_symbolic():
                        return self.get_indexed_symbol(
                            ast.ComponentRef(
                                name=der_s_without_index.name(),
                                indices=for_loop_symbol.tree.indices,
                            ),
                            der_s_without_index,
                        )
                    else:
                        return 0
                else:
                    der_s = _new_mx("der({})".format(s.name()), s.size())
                    # If the derivative contains an expression (e.g. der(x + y)) this method is
                    # called with MX variables that are the result of a ca.symvar call. This
                    # ca.symvar call strips the _modelica_shape field from the MX variable,
                    # therefore we need to find the original MX to get the modelica shape.
                    der_s._modelica_shape = self.nodes[self.current_class][s.name()]._modelica_shape
                    self.derivative[s.name()] = der_s
                    self.nodes[self.current_class][der_s.name()] = der_s
                    return der_s
            else:
                return self.derivative[s.name()]

        # Case 3: s is an already indexed symbol, e.g. MX(x[1])
        elif s.is_op(ca.OP_GETNONZEROS) and s.dep().is_symbolic():
            slice_info = s.info()["slice"]
            dep = s.dep()
            if self._is_parameter_or_constant(dep.name()):
                return 0
            elif dep.name() not in self.derivative:
                der_dep = _new_mx("der({})".format(dep.name()), dep.size())
                der_dep._modelica_shape = self.nodes[self.current_class][dep.name()]._modelica_shape
                self.derivative[dep.name()] = der_dep
                self.nodes[self.current_class][der_dep.name()] = der_dep
                return der_dep[slice_info["start"] : slice_info["stop"] : slice_info["step"]]
            else:
                return self.derivative[dep.name()][
                    slice_info["start"] : slice_info["stop"] : slice_info["step"]
                ]

        # Case 4: s is an expression that requires differentiation, e.g. MX(x2 * x2)
        # Need to do this sort of expansion: der(x1 * x2) = der(x1) * x2 + x1 * der(x2)
        else:
            # Differentiate expression using CasADi
            # A directional derivative: no Jacobian is formed, and the result has the shape of s
            deps = ca.symvar(s)
            der_deps = []
            for dep in deps:
                der_dep = ca.MX(self.get_derivative(dep))
                if der_dep.is_scalar() and not dep.is_scalar():
                    # The derivative of a parameter or constant is a scalar zero
                    der_dep = ca.repmat(der_dep, *dep.size())
                der_deps.append(der_dep)
            return ca.jtimes(s, ca.veccat(*deps), ca.veccat(*der_deps))

    def get_indexed_symbol(self, tree, s):
        assert (
            len([dim for shape in s._modelica_shape for dim in shape if dim is not None]) <= 2
        ), "Dimensions higher than two are not yet supported"

        assert len(s._modelica_shape) >= len(tree.indices)

        # For nested variables where an equation is defined at one of the nested models,
        # the modelica shape will contain the shape for the whole nested variable, but the indices
        # will only contain the indices for the symbol in the nested model. We only use the last
        # part of _modelica_shape in this case.
        assert tree.indices
        shapes = s._modelica_shape[-len(tree.indices) :]

        # Check whether we loop over an index of this symbol
        indices = []
        for_loop = None
        for i, (index_array, shape) in enumerate(zip(tree.indices, shapes)):
            if len(index_array) > len(shape):
                symbol_name = (
                    s.name()
                    if len(tree.indices) == 1
                    else s.name().split(".")[i] + " in nested symbol " + s.name()
                )
                raise ValueError(
                    "Too many indices found for symbol {}, check if the symbol has "
                    "the correct dimensions.".format(symbol_name)
                )

            for index, dim in zip(index_array, shape):
                if index is None and dim is None:
                    continue

                sl = None

                if isinstance(index, ast.ComponentRef):
                    for f in self.for_loops:
                        if index.name == f.name:
                            # TODO support nested loops
                            for_loop = f
                            sl = for_loop.index_variable

                if sl is None:
                    sl = self.get_integer(index) if index is not None else None

                    if sl is None and dim is not None:
                        sl = slice(None, None, 1)
                    if sl is not None and dim is None:
                        symbol_name = (
                            s.name()
                            if len(tree.indices) == 1
                            else s.name().split(".")[i] + " in nested symbol " + s.name()
                        )
                        raise ValueError(
                            "Symbol {} was given an index of {} but this symbol "
                            "is not an array.".format(symbol_name, sl)
                        )
                    elif isinstance(sl, int):
                        # Modelica indexing starts from one;  Python from zero.
                        if sl <= 0 or sl > dim:
                            symbol_name = (
                                s.name()
                                if len(tree.indices) == 1
                                else s.name().split(".")[i] + " in nested symbol " + s.name()
                            )
                            raise ValueError(
                                "Index {} of symbol {} is out of bounds. "
                                "Index should be in range [1,{}] "
                                "(Modelica uses 1-based indexing).".format(sl, symbol_name, dim)
                            )
                        sl = sl - 1
                    elif isinstance(sl, slice):
                        # Modelica indexing starts from one;  Python from zero.
                        stop = sl.stop
                        if isinstance(sl.step, int) and sl.step < 0 and isinstance(stop, int):
                            # Python excludes the stop, which lies below the last element here
                            stop = stop - 2 if stop >= 2 else None
                        sl = slice(None if sl.start is None else sl.start - 1, stop, sl.step)
                    else:
                        for_loop = self.for_loops[-1]

                indices.append(sl)

        if for_loop is not None:
            if isinstance(indices[0], ca.MX):
                if len(indices) > 1:
                    s = s[:, indices[1]]
                    indexed_symbol = _new_mx(
                        "{}[{},{}]".format(tree.name, for_loop.name, indices[1]), s.size2()
                    )

                    def index_function(i):
                        return (i, indices[1])

                else:
                    indexed_symbol = _new_mx("{}[{}]".format(tree.name, for_loop.name))

                    def index_function(i):
                        return i

                # If the indexed symbol is empty, we know we do not have to
                # map the for loop over it
                if np.prod(s.shape) != 0:
                    for_loop.register_indexed_symbol(
                        indexed_symbol, index_function, True, tree, indices[0]
                    )
            else:
                s = ca.transpose(s[indices[0], :])
                indexed_symbol = _new_mx(
                    "{}[{},{}]".format(tree.name, indices[0], for_loop.name), s.size2()
                )

                if np.prod(s.shape) != 0:
                    for_loop.register_indexed_symbol(
                        indexed_symbol, lambda i: (indices[0], i), False, tree, indices[1]
                    )
            return indexed_symbol
        else:
            if len(indices) == 1:
                return s[indices[0]]
            else:
                return s[indices[0], indices[1]]

    def get_component(self, tree):
        # Check special symbols
        if tree.name == "time":
            return self.model.time
        else:
            for f in reversed(self.for_loops):
                if f.name == tree.name:
                    return f.index_variable

        if tree.name in self.external_objects and not _is_function(self.current_class):
            return ca.MX(self.external_objects[tree.name])

        if tree.name not in self.current_class.symbols:
            ordinal = self.enumeration_literal(".".join(tree.to_tuple()))
            if ordinal is not None:
                return ca.MX(ordinal)

        # Check ordinary symbols
        symbol = self.current_class.symbols[tree.name]
        s = self.get_mx(symbol)
        if (
            len(
                [
                    index
                    for index_array in tree.indices
                    for index in index_array
                    if index is not None
                ]
            )
            > 0
        ):
            s = self.get_indexed_symbol(tree, s)
        return s

    def get_mx(self, tree: Union[ast.Symbol, ast.ComponentRef, ast.Expression]) -> ca.MX:
        """
        We pull components and symbols from the AST on demand.
        This is to ensure that parametrized vector dimensions can be resolved.  Vector
        dimensions need to be known at CasADi MX creation time.
        :param tree:
        :return:
        """
        if tree not in self.src:
            if isinstance(tree, ast.Symbol):
                s = self.get_symbol(tree)
            elif isinstance(tree, ast.ComponentRef):
                s = self.get_component(tree)
                if self.for_loops:
                    self.for_loops[-1].component_refs.append(tree)
            else:
                raise Exception(
                    "Tried to look up expression before it was reached by the tree walker"
                )
            self.src[tree] = s
        return self.src[tree]

    def enumeration_literal(self, name: str) -> Optional[int]:
        """Return the ordinal of the enumeration literal *name*, if it is one (MLS 4.8.5)."""
        if self.source_tree is None or "." not in name:
            return None
        *class_path, literal = name.split(".")
        # Flattening names it without the leading parts it shares with the flattened class
        flat_class = self.current_class
        scope = flat_class.name if _is_function(flat_class) else self.model_name
        scope_path = scope.split(".")
        for n_scope in range(len(scope_path), -1, -1):
            # A common prefix of length n_scope ends where the paths differ
            if scope_path[n_scope : n_scope + 1] == class_path[:1]:
                continue
            full_path = scope_path[:n_scope] + class_path
            cls = self.source_tree
            for part in full_path:
                cls = cls.classes.get(part) if cls is not None else None
            if cls is not None and ast.is_enumeration(cls):
                symbol = cls.symbols.get(literal)
                if isinstance(symbol, ast.EnumerationLiteral):
                    return symbol.ordinal
        return None

    def evaluator(self) -> Evaluator:
        """Return an evaluator of expressions with values of the current class's symbols."""
        symbols = self.current_class.symbols

        def lookup(name):
            if name in self._constructing_objects:
                raise EvaluationError(f"External object {name} is constructed from itself")
            if name in self._unconstructed_objects:
                self._construct_external_object(name)
            if name in self.external_objects:
                return object_pointer(self.external_objects[name])
            if name in symbols and "input" in symbols[name].prefixes:
                # Its default only applies to calls without it
                raise NotImplementedError(f"{name} is an input of {self.current_class.name}")
            if name not in symbols:
                ordinal = self.enumeration_literal(name)
                if ordinal is None:
                    raise NotImplementedError(f"{name} has no value at generation time")
                return ordinal
            return evaluate(symbols[name].value)

        def call(name, args):
            tree = self.root.classes.get(name)
            if tree is None:
                raise NotImplementedError(f"Cannot evaluate a call to {name}")
            # Missing inputs take their defaults, evaluated in the callee (MLS 12.4.1)
            if tree.external is not None:
                return self.get_external_function(name)(*args)
            return interpret_function(tree, args, call)

        evaluate = Evaluator(lookup, call)
        return evaluate

    @property
    def external(self) -> ExternalCallbacks:
        if self._external is None:
            # Built on first use, so models that never call external code need no compiler
            functions = [c for c in self.root.classes.values() if _is_function(c) and c.external]
            self._external = ExternalCallbacks(
                load_external_functions(functions, self.external_library_paths),
                self.model._external_callbacks,
                self.external_finite_differences,
                self.get_function,
            )
        return self._external

    def get_external_function(self, function_name: str) -> ExternalFunction:
        function = self.external.functions[function_name]
        if isinstance(function, NotImplementedError):
            raise function
        return function

    def _call_external(self, function_name: str, operands: list) -> list:
        """Return the outputs of a call to an external function through a callback."""
        function = self.get_external_function(function_name)
        if any(function.is_external_object(s) for s in function.outputs):
            # A constructor call is an object binding, which is constructed numerically
            return [ca.MX(np.nan)]
        if len(operands) != len(function.inputs):
            raise NotImplementedError(
                f"Call to external function {function_name} without all of its arguments"
            )
        self._check_purity(function.tree)
        bound, args = {}, {}
        for i, (symbol, operand) in enumerate(zip(function.inputs, operands)):
            if function.is_string(symbol):
                bound[i] = self._string_argument(function, symbol, operand)
            else:
                args[i] = ca.MX(_array_to_mx(self.get_mx(operand)))
        return self.external.call(function_name, args, bound)

    def _check_purity(self, tree: ast.Class) -> None:
        """Warn once about a call of an impure external function in equations (MLS 12.3)."""
        if tree.name in self.purity_warned or tree.name == "Modelica.Utilities.Streams.print":
            return
        caller = self.current_class
        if tree.type == "function":
            message = "is declared neither pure nor impure, so it is impure (deprecated)"
        elif tree.type.startswith("impure") and not caller.type.startswith("impure"):
            message = f"is impure, but called in {caller.name}"
        else:
            return
        self.purity_warned.add(tree.name)
        logger.warning(
            "External function %s %s. It is called like a pure function, so its calls may be"
            " merged or repeated (MLS 12.3)",
            tree.name,
            message,
        )

    def _string_argument(self, function: ExternalFunction, symbol: ast.Symbol, operand):
        """Return the value of a String argument, which must be known at generation time."""
        try:
            return self.evaluator()(operand)
        except (EvaluationError, NotImplementedError) as e:
            raise NotImplementedError(
                f"String input {symbol.name} of external function {function.name} must"
                f" evaluate at generation time, unlike {operand}: {e}"
            ) from e

    def _construct_external_objects(self, tree: ast.Class) -> None:
        """Construct the external objects of a model, which live as long as the Model."""
        self._unconstructed_objects = {
            s.name: s for s in tree.symbols.values() if str(s.type) in tree.external_objects
        }
        while self._unconstructed_objects:
            self._construct_external_object(next(iter(self._unconstructed_objects)))

    def _construct_external_object(self, name: str) -> None:
        """Construct a model's external object, after the objects its arguments use."""
        tree = self.current_class
        symbol = self._unconstructed_objects.pop(name)
        self._constructing_objects.add(name)
        evaluate = self.evaluator()
        try:
            args = [evaluate(operand) for operand in symbol.value.operands]
        except (NotImplementedError, ValueError, KeyError) as e:
            raise NotImplementedError(
                f"The constructor arguments of external object {name} must evaluate"
                f" at generation time: {e}"
            ) from e
        finally:
            self._constructing_objects.discard(name)
        constructor, destructor = map(
            self.get_external_function, tree.external_objects[str(symbol.type)]
        )
        (pointer,) = constructor(*args)
        external_object = ExternalObject(pointer, destructor)
        self.model._external_objects.append(external_object)
        self.external_objects[name] = external_object.id
        del tree.symbols[name]

    def _local_objects_function(self, tree, inputs, outputs, tmp, objects):
        """Return a callback for a function with protected external objects (MLS 12.9.7)."""
        # Ids of the objects in construction order, which a constructor may take
        constructors, object_ids = [], []
        for symbol in _construction_order(objects):
            constructor, destructor = map(
                self.get_external_function, tree.external_objects[str(symbol.type)]
            )
            bound, numeric = {}, []
            operands = symbol.value.operands
            for i, (formal, operand) in enumerate(zip(constructor.inputs, operands)):
                if constructor.is_string(formal):
                    bound[i] = self._string_argument(constructor, formal, operand)
                else:
                    numeric.append(ca.MX(_array_to_mx(self.get_mx(operand))))
            args_function = ca.Function(
                f"{symbol.name}_constructor_args", inputs + object_ids, numeric
            )
            constructors.append((constructor, destructor, args_function, bound))
            object_ids.append(self.get_mx(symbol))

        body = self._statements_function(
            tree.name + "_body", inputs + object_ids, outputs, tmp, tree.statements
        )
        # Objects exist only within a call, so sensitivities use finite differences
        opts = {"enable_fd": self.external_finite_differences}
        callback = LocalObjectsCallback(tree.name.replace(".", "_"), body, constructors, opts)
        self.model._external_callbacks.append(callback)
        return callback

    def _statements_function(self, name, inputs, outputs, tmp, statements) -> ca.Function:
        """Return a function of *inputs* that runs *statements* and returns *outputs*."""
        # Store current variable values
        values = {}
        for variable in inputs:
            values[variable] = variable

        # Process statements in order
        for statement in statements:
            src = self.get_mx(statement)
            for assignment in src:
                [values[assignment.left]] = ca.substitute(
                    [assignment.right], list(values.keys()), list(values.values())
                )

        output_expr = ca.substitute(
            [values[output] for output in outputs], tmp, [values[t] for t in tmp]
        )
        # name is a fully qualified Modelica class name (dot-separated),
        # which CasADi does not accept as a Function name.
        return ca.Function(name.replace(".", "_"), inputs, output_expr)

    def get_function(self, function_name):
        if function_name in self.functions:
            return self.functions[function_name]

        try:
            tree = self.root.classes[function_name]
        except KeyError:
            raise Exception("Unknown function {}".format(function_name))

        # Generate the function here, so one used only at generation time is never generated.
        # The loops of a calling equation are not in scope of the function (MLS 5.3.1).
        for_loops, self.for_loops = self.for_loops, deque()
        try:
            GeneratorWalker(self, tree).walk(self, tree)
            self.entered_classes.append(tree)
            try:
                func = self._generate_function(tree)
            finally:
                self.entered_classes.pop()
        finally:
            self.for_loops = for_loops
        self.functions[function_name] = func
        return func

    def _generate_function(self, tree: ast.Class):
        inputs = []
        outputs = []
        objects = []
        tmp = []
        for s in tree.symbols.values():
            src = self.get_mx(s)
            if "input" in s.prefixes:
                inputs.append(src)
            elif "output" in s.prefixes:
                outputs.append(src)
            elif str(s.type) in tree.external_objects:
                objects.append(s)
            else:
                tmp.append(src)

        if objects:
            return self._local_objects_function(tree, inputs, outputs, tmp, objects)
        return self._statements_function(tree.name, inputs, outputs, tmp, tree.statements)


def _construction_order(objects: list[ast.Symbol]) -> list[ast.Symbol]:
    """Return external objects ordered so each is built after the objects its binding uses."""

    class Collector(TreeListener):
        def __init__(self):
            super().__init__()
            self.names: set[str] = set()

        def enterComponentRef(self, tree: ast.ComponentRef) -> None:
            self.names.add(tree.name)

    names: dict[str, set[str]] = {}
    for symbol in objects:
        collector = Collector()
        TreeWalker().walk(collector, symbol.value)
        names[symbol.name] = collector.names
    pending = {s.name: s for s in objects}
    ordered = []
    while pending:
        ready = next((n for n in pending if not names[n] & (pending.keys() - {n})), None)
        if ready is None:
            raise ValueError(f"External objects {', '.join(pending)} are bound to each other")
        ordered.append(pending.pop(ready))
    return ordered


def generate(ast_tree: ast.Tree, model_name: str, options: Dict[str, bool] = None) -> Model:
    """
    :param ast_tree: AST to generate from
    :param model_name: class to generate
    :param options: dictionary of generator options
    :return: casadi model
    """
    options = _merge_default_options(options)

    component_ref = ast.ComponentRef.from_string(model_name)
    flat_tree = flatten(ast_tree, component_ref)
    casadi_gen = Generator(flat_tree, model_name, options)
    casadi_gen.source_tree = ast_tree
    ast_walker = GeneratorWalker(casadi_gen)
    ast_walker.walk(casadi_gen, flat_tree)
    return casadi_gen.model
