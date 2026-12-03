"""Resistance between two electrodes through the links of a structure.

connflex-core gives every link between two electrodes its own resistance: a beam from the
device layer's resistivity, a via and a wire as set, a bridge none. This module solves the
network those links form for the resistance a source would see between two electrodes, and
names the links on the way.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from connflex_core import Link

from connflex_app.units import fmt_si

PATH_SHOWN = 6  # links of a path that a description lists before it shortens the middle


@dataclass(frozen=True)
class ResistanceReport:
    """Resistance between electrodes ``a`` and ``b``.

    Attributes:
        a: First electrode.
        b: Second electrode.
        state: ``"same"`` for one electrode, ``"ideal"`` when links without resistance join
            the two, ``"resistive"``, ``"open"`` when no chain of links joins them, and
            ``"unknown"`` when the answer depends on a beam that has no resistance because
            the device material has no resistivity.
        value: Ohms: 0 for ``"same"`` and ``"ideal"``, infinity for ``"open"``, None for
            ``"unknown"``.
        path: Indices of the links along the path of least resistance from ``a`` to ``b``,
            in order. Empty for ``"same"`` and ``"open"``. For ``"unknown"`` it is the path
            that crosses the fewest links without a resistance.
        path_value: Ohms of that path alone, its links in series; None for ``"unknown"``.
        unknown: Links without a resistance that the answer depends on.
    """

    a: int
    b: int
    state: str
    value: float | None
    path: tuple[int, ...] = ()
    path_value: float | None = None
    unknown: tuple[int, ...] = ()

    @property
    def parallel(self) -> bool:
        """Whether other paths lower the resistance below that of ``path`` alone."""
        if self.state != "resistive" or self.value is None or self.path_value is None:
            return False
        return self.value < self.path_value * (1.0 - 1e-9)


class _Nodes:
    """Electrodes that links without resistance join, as one node each."""

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, electrode: int) -> int:
        parent = self.parent
        root = electrode
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[electrode] != root:
            parent[electrode], electrode = root, parent[electrode]
        return root

    def join(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def _least_path(links: Sequence[Link], a: int, b: int, unknown: bool) -> tuple[int, ...] | None:
    """Links along the path of fewest ohms from ``a`` to ``b``, or None when there is none.

    With ``unknown``, links without a resistance may be on the path, and the path with the
    fewest of them wins before ohms are compared; without it they are left out. Among paths
    of equal resistance the one with the fewest links wins.
    """
    near: dict[int, list[tuple[int, int, float, int]]] = {}
    for link in links:
        if link.resistance is None and not unknown:
            continue
        missing, ohms = (1, 0.0) if link.resistance is None else (0, float(link.resistance))
        first, second = link.electrodes
        near.setdefault(first, []).append((second, missing, ohms, link.index))
        near.setdefault(second, []).append((first, missing, ohms, link.index))
    best: dict[int, tuple[int, float, int]] = {a: (0, 0.0, 0)}
    came: dict[int, tuple[int, int]] = {}
    queue: list[tuple[int, float, int, int]] = [(0, 0.0, 0, a)]
    while queue:
        missing, ohms, hops, here = heapq.heappop(queue)
        if here == b:
            break
        if (missing, ohms, hops) > best[here]:
            continue
        for there, unknowns, step, index in near.get(here, ()):
            reach = (missing + unknowns, ohms + step, hops + 1)
            if there not in best or reach < best[there]:
                best[there] = reach
                came[there] = (here, index)
                heapq.heappush(queue, (*reach, there))
    if b not in best:
        return None
    path = []
    here = b
    while here != a:
        here, index = came[here]
        path.append(index)
    return tuple(reversed(path))


def _effective(edges: dict[tuple[int, int], float], a: int, b: int) -> float:
    """Resistance between nodes ``a`` and ``b`` of a connected network of conductances."""
    order = sorted({node for pair in edges for node in pair} - {b})  # b is ground
    row = {node: k for k, node in enumerate(order)}
    rows, columns, values = [], [], []
    for (first, second), conductance in edges.items():
        for one, other in ((first, second), (second, first)):
            if one != b:
                rows.append(row[one])
                columns.append(row[one])
                values.append(conductance)
                if other != b:
                    rows.append(row[one])
                    columns.append(row[other])
                    values.append(-conductance)
    size = len(order)
    laplacian = sparse.csc_matrix((values, (rows, columns)), shape=(size, size))
    current = np.zeros(size)
    current[row[a]] = 1.0
    potential = np.atleast_1d(spsolve(laplacian, current))
    return float(potential[row[a]])


def resistance_between(links: Sequence[Link], a: int, b: int) -> ResistanceReport:
    """Resistance between electrodes ``a`` and ``b`` through ``links`` (``Structure.links``).

    Links without resistance join their electrodes into one node; the rest form a resistor
    network, solved for the potential that one ampere from ``a`` to ``b`` sets up. A beam
    without a resistance, as every beam has when the device material has no resistivity,
    leaves the answer unknown only when current would flow through it: one that hangs off to
    the side, or that an ideal link bypasses, does not matter.
    """
    if a == b:
        return ResistanceReport(a, b, "same", 0.0)
    nodes = _Nodes()
    for link in links:
        if link.resistance is not None and float(link.resistance) == 0.0:
            nodes.join(*link.electrodes)
    start, end = nodes.find(a), nodes.find(b)
    if start == end:
        path = _least_path([link for link in links if link.resistance == 0], a, b, False) or ()
        return ResistanceReport(a, b, "ideal", 0.0, path, 0.0)

    known: dict[tuple[int, int], float] = {}
    missing: dict[tuple[int, int], list[int]] = {}
    graph: nx.Graph[int] = nx.Graph()
    for link in links:
        first, second = sorted((nodes.find(link.electrodes[0]), nodes.find(link.electrodes[1])))
        if first == second:
            continue  # bypassed by an ideal link
        graph.add_edge(first, second)
        if link.resistance is None:
            missing.setdefault((first, second), []).append(link.index)
        else:
            known[(first, second)] = known.get((first, second), 0.0) + 1.0 / float(link.resistance)
    if start not in graph or end not in graph or not nx.has_path(graph, start, end):
        return ResistanceReport(a, b, "open", math.inf)

    # Current flows only through links on some path from a to b that visits no node twice:
    # those in one block with an edge drawn straight from a to b.
    graph.add_edge(start, end)
    block: set[tuple[int, int]] = set()
    for edges in nx.biconnected_component_edges(graph):
        pairs = {(min(pair), max(pair)) for pair in edges}
        if (min(start, end), max(start, end)) in pairs:
            block = pairs
            break
    unknown = tuple(sorted(index for pair in block for index in missing.get(pair, ())))
    if unknown:
        path = _least_path(links, a, b, True) or ()
        return ResistanceReport(a, b, "unknown", None, path, None, unknown)
    value = _effective({pair: conductance for pair, conductance in known.items() if pair in block}, start, end)
    path = _least_path(links, a, b, False) or ()
    by_index = {link.index: link for link in links}
    series = sum(float(by_index[index].resistance or 0.0) for index in path)
    return ResistanceReport(a, b, "resistive", value, path, series)


def link_name(link: Link) -> str:
    """A link as its kind and what it is in the structure, e.g. ``beam 3`` or ``via 0``."""
    return f"{link.kind} {link.source}"


NO_RESISTIVITY = "Set the device resistivity under Material properties in Setup and extract again."


def link_counts(links: Sequence[Link]) -> dict[str, int]:
    """Number of links of each kind, in the order the kinds first appear."""
    counts: dict[str, int] = {}
    for link in links:
        counts[link.kind] = counts.get(link.kind, 0) + 1
    return counts


def headline(report: ResistanceReport) -> str:
    """The resistance alone: ``150 Ω``, ``0 Ω``, ``Open``, or ``Unknown``."""
    if report.state == "open":
        return "Open"
    if report.value is None:
        return "Unknown"
    return fmt_si(report.value, "Ω", 4)


def explain(report: ResistanceReport) -> str:
    """One sentence on what the resistance of ``report`` comes from."""
    if report.state == "same":
        return "A and B are the same electrode."
    if report.state == "ideal":
        return "Links without resistance join the two, so they are one node of the network."
    if report.state == "open":
        return "No beam, bridge, via, or wire joins them."
    if report.state == "unknown":
        count = len(report.unknown)
        return f"{count} beam{'s' if count != 1 else ''} on the way {'have' if count != 1 else 'has'} no resistance. {NO_RESISTIVITY}"
    assert report.path_value is not None
    if report.parallel:
        return f"The path of least resistance alone is {fmt_si(report.path_value, 'Ω', 4)}; parallel paths lower it."
    return "The path below is the only path that carries current."


def describe(report: ResistanceReport, links: Sequence[Link]) -> str:
    """One line for a readout: the resistance, then the links on the way."""
    by_index = {link.index: link for link in links}

    def step(index: int) -> str:
        link = by_index[index]
        if link.resistance is None:
            return f"{link_name(link)} (no resistance)"
        return f"{link_name(link)} ({fmt_si(float(link.resistance), 'Ω') if link.resistance else 'ideal'})"

    steps = [step(index) for index in report.path]
    if len(steps) > PATH_SHOWN:
        steps = [*steps[: PATH_SHOWN - 2], f"… {len(steps) - PATH_SHOWN + 1} more", steps[-1]]
    route = " → ".join(steps)
    if report.state == "same":
        return "0 Ω: the same electrode"
    if report.state == "ideal":
        return f"0 Ω: joined without resistance through {route}"
    if report.state == "open":
        return "Open: no beam, bridge, via, or wire joins them"
    if report.state == "unknown":
        count = len(report.unknown)
        return f"Unknown: {count} beam{'s' if count != 1 else ''} on the way {'have' if count != 1 else 'has'} no resistance. {NO_RESISTIVITY}"
    assert report.value is not None and report.path_value is not None
    text = f"{fmt_si(report.value, 'Ω', 4)} through {route}"
    if report.parallel:
        text += f"; that path alone is {fmt_si(report.path_value, 'Ω', 4)}, and parallel paths lower it"
    return text
