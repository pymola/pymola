"""Connection sets of connector variables (MLS 9.2)."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterator
from typing import TypeGuard, cast

from .. import ast

# Connection set member key: (flat name, subscripts per connector name part, is inside connector)
SetKey = tuple[str, tuple, bool]
ConnectionSet = dict[SetKey, tuple[ast.ComponentRef, bool]]


def align_groups(groups: list, n_parts: int) -> list[list]:
    """Last n_parts index groups, padded at the front with [None] to one per name part."""
    groups = [list(g) for g in groups[-n_parts:]]
    return [[None] for _ in range(n_parts - len(groups))] + groups


def aligned_indices(ref: ast.ComponentRef) -> list[list]:
    """Index groups of a flat ref, one per name part.

    A ref inside an equation of an array component carries index groups for only its
    trailing name parts, so groups are aligned to the end of the name.
    """
    return align_groups(ref.indices, len(ast.split_name(ref.name)))


def connector_groups(ref: ast.ComponentRef, sizes: list) -> list | None:
    """Index groups of a ref with whole connector dimensions spelled out, None if partial."""
    groups = aligned_indices(ref)
    for k, group in enumerate(groups[:-1]):
        if not sizes[k]:
            continue
        if all(i is None for i in group):
            groups[k] = [None] * len(sizes[k])
        elif len(group) != len(sizes[k]):
            return None
    return groups


def part_subscripts(ref: ast.ComponentRef) -> tuple[tuple, ...]:
    """Subscripts of each name part of a flat ref: a literal value or the source text.

    A name part without subscripts, or with only whole-dimension subscripts, gives ().
    """
    return tuple(
        (
            ()
            if all(i is None for i in group)
            else tuple(
                None if i is None else i.value if isinstance(i, ast.Primary) else str(i)
                for i in group
            )
        )
        for group in aligned_indices(ref)
    )


def set_key(ref: ast.ComponentRef, inside: bool) -> SetKey:
    """Key of a connect member ref in a connection set, ignoring the variable's own subscript."""
    return (ref.name, part_subscripts(ref)[:-1], inside)


def is_literal(subscript) -> TypeGuard[ast.Primary]:
    return isinstance(subscript, ast.Primary) and isinstance(subscript.value, int)


def is_whole(subscript) -> bool:
    return subscript is None or (isinstance(subscript, ast.Primary) and subscript.value is None)


def slice_values(subscript: ast.Slice, size: int) -> list[int] | None:
    """Element values of a slice subscript, None if a bound is not a literal."""
    bounds = []
    for bound, default in ((subscript.start, 1), (subscript.stop, size), (subscript.step, 1)):
        if isinstance(bound, ast.Primary) and bound.value is None:
            bounds.append(default)
        elif is_literal(bound):
            bounds.append(bound.value)
        else:
            return None
    start, stop, step = bounds
    if not step:
        return None
    return list(range(start, stop + (1 if step > 0 else -1), step))


def part_sizes(symbols: dict, name: str) -> list[list]:
    """Array sizes of each name part of a flat symbol, None where not a literal."""
    sym = symbols.get(name)
    dims = [] if sym is None else list(sym.dimensions)
    return [
        (
            []
            if all(is_whole(d) for d in group)
            else [d.value if is_literal(d) else None for d in group]
        )
        for group in align_groups(dims, len(ast.split_name(name)))
    ]


def _subscript_values(subscript, size: int | None) -> list[int] | None:
    """Element values of one connector subscript, None if not known."""
    if is_literal(subscript):
        return [cast(int, subscript.value)]
    if size is None:
        return None
    if is_whole(subscript):
        return list(range(1, size + 1))
    if isinstance(subscript, ast.Slice):
        return slice_values(subscript, size)
    return None


class ConnectionSets:
    """Connection sets of one kind of connector variable, with a member per scalar connector."""

    def __init__(self, symbols: dict):
        self._symbols = symbols
        self.sets: dict[SetKey, ConnectionSet] = {}
        # Connect member refs, with their number of scalar connectors
        self._whole: dict[SetKey, tuple[ast.ComponentRef, bool, int]] = {}
        # Connect member ref each scalar member comes from, None if from several
        self._origin: dict[SetKey, SetKey | None] = {}

    def connect(
        self,
        left: ast.ComponentRef,
        left_inside: bool,
        right: ast.ComponentRef,
        right_inside: bool,
    ) -> None:
        """Merge the sets of the scalar connectors of two connected member refs.

        Members with subscripts that cannot be expanded stay whole, keyed by their subscripts.
        """
        left_refs, right_refs = self._elements(left), self._elements(right)
        if left_refs is None or right_refs is None or len(left_refs) != len(right_refs):
            left_refs, right_refs = [left], [right]
        left_whole = self._add_whole(left, left_inside, len(left_refs))
        right_whole = self._add_whole(right, right_inside, len(right_refs))
        for l_ref, r_ref in zip(left_refs, right_refs):
            l_key = self._add_member(l_ref, left_inside, left_whole)
            r_key = self._add_member(r_ref, right_inside, right_whole)
            connected = self.sets.get(l_key, {}) | self.sets.get(r_key, {})
            connected[l_key] = (l_ref, left_inside)
            connected[r_key] = (r_ref, right_inside)
            for k in connected:
                self.sets[k] = connected

    def _add_whole(self, ref: ast.ComponentRef, inside: bool, size: int) -> SetKey:
        key = set_key(ref, inside)
        self._whole.setdefault(key, (ref, inside, size))
        return key

    def _add_member(self, ref: ast.ComponentRef, inside: bool, whole: SetKey) -> SetKey:
        key = set_key(ref, inside)
        self._origin[key] = whole if self._origin.get(key, whole) == whole else None
        return key

    def _elements(self, ref: ast.ComponentRef) -> list[ast.ComponentRef] | None:
        """Refs to each scalar connector of a member ref, row-major, None if not known."""
        all_sizes = part_sizes(self._symbols, ref.name)
        groups = connector_groups(ref, all_sizes)
        if groups is None:
            return None
        choices = []
        for group, sizes in zip(groups[:-1], all_sizes):
            if not sizes:
                choices.append([group])
                continue
            values = []
            for i, size in zip(group, sizes):
                subscript_values = _subscript_values(i, size)
                if subscript_values is None:
                    return None
                values.append(subscript_values)
            choices.append(
                [[ast.Primary(value=v) for v in element] for element in itertools.product(*values)]
            )
        return [
            ast.ComponentRef(name=ref.name, indices=[*element, groups[-1]])
            for element in itertools.product(*choices)
        ]

    def member_groups(self) -> Iterator[list[tuple[ast.ComponentRef, bool]]]:
        """Members of each connection set, in first-seen order.

        The sets of all scalar connectors of the same connected member refs give one group of
        those refs instead, unless one of the scalar connectors is also in another member ref.
        """
        unique = list(unique_sets(self.sets))
        origins = [tuple(self._origin[k] for k in connected) for connected in unique]
        counts = Counter(origins)
        done = set()
        for connected, origin in zip(unique, origins):
            wholes = [self._whole[k] for k in origin if k is not None]
            if len(wholes) < len(origin) or counts[origin] != wholes[0][2]:
                yield list(connected.values())
            elif origin not in done:
                done.add(origin)
                yield [(ref, inside) for ref, inside, _ in wholes]


def unique_sets(sets: dict[SetKey, ConnectionSet]) -> Iterator[ConnectionSet]:
    """Each distinct connection set once, in first-seen order."""
    seen: set[int] = set()
    for connected in sets.values():
        if id(connected) not in seen:
            seen.add(id(connected))
            yield connected


def sum_terms(terms: list) -> ast.Expression:
    """Right-folded binary sum of one or more terms."""
    expr = terms[-1]
    for term in reversed(terms[:-1]):
        expr = ast.Expression(operator="+", operands=[term, expr])
    return expr
