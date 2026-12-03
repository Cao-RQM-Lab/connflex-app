"""Resistance between two electrodes through the links of a structure."""

from __future__ import annotations

import math

import pytest

import connflex_core as cf

from connflex_app.resistance import describe, explain, headline, link_counts, resistance_between

STATOR, SHUTTLE, LEFT = (1050e-6, 600e-6), (800e-6, 600e-6), (150e-6, 600e-6)
PAD_TOP_LEFT, PAD_TOP_RIGHT, PAD_STUB = (400e-6, 975e-6), (800e-6, 975e-6), (600e-6, 225e-6)
BEAM = 1e-4 * 150e-6 / (4e-6 * 25e-6)  # ohms of one suspension beam at 1e-4 ohm metres


def _links(*entries) -> list[cf.Link]:
    """Links from (a, b, ohms) or (a, b, ohms, kind); ohms of None is a beam without resistivity."""
    links = []
    for index, entry in enumerate(entries):
        a, b, ohms = entry[:3]
        kind = entry[3] if len(entry) > 3 else "beam"
        links.append(cf.Link(index, (min(a, b), max(a, b)), kind, index, ohms))
    return links


def test_series_and_parallel():
    links = _links((0, 1, 100.0), (1, 2, 50.0), (1, 2, 50.0))
    report = resistance_between(links, 0, 2)
    assert report.state == "resistive" and report.value == pytest.approx(125.0)
    assert report.path == (0, 1) and report.path_value == pytest.approx(150.0)
    assert report.parallel  # a second route lowers it below the path
    alone = resistance_between(links, 0, 1)
    assert alone.value == pytest.approx(100.0) and alone.path == (0,) and not alone.parallel
    assert resistance_between(links, 2, 0).value == pytest.approx(125.0)  # symmetric


def test_a_bridge_that_is_not_balanced():
    # A Wheatstone bridge, which no series and parallel reduction solves.
    # Arms a, b over the top and c, d under it with e across the middle:
    # R = (e (a + b)(c + d) + a b (c + d) + c d (a + b)) / (e (a + b + c + d) + (a + c)(b + d)).
    links = _links((0, 1, 1.0), (1, 3, 3.0), (0, 2, 2.0), (2, 3, 4.0), (1, 2, 5.0))
    assert resistance_between(links, 0, 3).value == pytest.approx(170.0 / 71.0)
    balanced = _links((0, 1, 1.0), (1, 3, 2.0), (0, 2, 3.0), (2, 3, 6.0), (1, 2, 5.0))
    assert resistance_between(balanced, 0, 3).value == pytest.approx(3.0 * 9.0 / 12.0)  # no current in the middle


def test_ideal_links_join_electrodes_into_one_node():
    links = _links((0, 1, 0.0, "bridge"), (1, 2, 30.0), (2, 3, 0.0, "via"))
    same = resistance_between(links, 0, 1)
    assert same.state == "ideal" and same.value == 0.0 and same.path == (0,)
    across = resistance_between(links, 0, 3)
    assert across.value == pytest.approx(30.0) and across.path == (0, 1, 2)
    itself = resistance_between(links, 2, 2)
    assert itself.state == "same" and itself.value == 0.0 and itself.path == ()


def test_electrodes_without_a_path_are_open():
    links = _links((0, 1, 10.0), (2, 3, 10.0))
    report = resistance_between(links, 0, 3)
    assert report.state == "open" and math.isinf(report.value) and report.path == ()
    assert resistance_between(links, 0, 7).state == "open"  # an electrode no link touches


def test_beams_without_resistivity_leave_it_unknown():
    links = _links((0, 1, None), (1, 2, 20.0), (2, 3, 0.0, "via"), (3, 4, None))
    report = resistance_between(links, 0, 2)
    assert report.state == "unknown" and report.value is None and report.unknown == (0,)
    known = resistance_between(links, 1, 3)  # the unknown beams hang off the ends: no current in them
    assert known.state == "resistive" and known.value == pytest.approx(20.0)
    # The path shown for an unknown result keeps to links with a resistance where it can:
    # the bridge beside beam 1, not the beam.
    beside = _links((0, 1, None), (1, 2, None), (1, 2, 0.0, "bridge"), (2, 3, None))
    report = resistance_between(beside, 0, 3)
    assert report.state == "unknown" and report.path == (0, 2, 3) and report.unknown == (0, 3)
    # An unknown beam in parallel with an ideal link does not matter either.
    shorted = _links((0, 1, None), (0, 1, 0.0, "bridge"), (1, 2, 7.0))
    assert resistance_between(shorted, 0, 2).value == pytest.approx(7.0)


def test_describe_names_the_links_on_the_way():
    links = _links((0, 1, 100.0), (1, 2, 50.0), (1, 2, 50.0), (2, 3, 0.0, "via"))
    text = describe(resistance_between(links, 0, 3), links)
    assert text.startswith("125 Ω") and "beam 0 (100 Ω)" in text and "via 3 (ideal)" in text and "parallel" in text
    assert describe(resistance_between(links, 2, 3), links).startswith("0 Ω")
    assert "open" in describe(resistance_between(_links((0, 1, 1.0)), 0, 5), links).lower()
    unknown = _links((0, 1, None))
    assert "resistivity" in describe(resistance_between(unknown, 0, 1), unknown)


def test_headline_and_explanation():
    links = _links((0, 1, 100.0), (1, 2, 50.0), (1, 2, 50.0), (2, 3, 0.0, "via"), (4, 5, None))
    both = resistance_between(links, 0, 2)
    assert headline(both) == "125 Ω" and "150 Ω" in explain(both) and "parallel" in explain(both)
    single = resistance_between(links, 0, 1)
    assert headline(single) == "100 Ω" and "only path" in explain(single)
    assert headline(resistance_between(links, 2, 3)) == "0 Ω" and "without resistance" in explain(resistance_between(links, 2, 3))
    assert headline(resistance_between(links, 1, 1)) == "0 Ω" and "same electrode" in explain(resistance_between(links, 1, 1))
    assert headline(resistance_between(links, 0, 4)) == "Open" and "No beam" in explain(resistance_between(links, 0, 4))
    unknown = resistance_between(links, 4, 5)
    assert headline(unknown) == "Unknown" and "resistivity" in explain(unknown)


def test_link_counts():
    links = _links((0, 1, 100.0), (1, 2, None), (2, 3, 0.0, "via"), (3, 4, 0.0, "bridge"), (4, 5, None))
    assert link_counts(links) == {"beam": 3, "via": 1, "bridge": 1}
    assert link_counts([]) == {}


def test_demo_suspension(resistive_structure):
    resistive = resistive_structure

    def electrode(point, layer="device"):
        return resistive.electrode_at(point, layer).index

    shuttle, pad, other = electrode(SHUTTLE), electrode(PAD_TOP_RIGHT), electrode(PAD_TOP_LEFT)
    one = resistance_between(resistive.links, pad, shuttle)  # two suspension beams side by side
    assert one.value == pytest.approx(BEAM / 2, rel=1e-3) and one.parallel and len(one.path) == 1
    # Pad to pad: two beam pairs in series; the tether that bridges the two masses is ideal.
    assert resistance_between(resistive.links, pad, other).value == pytest.approx(BEAM, rel=1e-3)
    assert resistance_between(resistive.links, electrode(PAD_STUB), shuttle).state == "ideal"
    via = resistance_between(resistive.links, electrode(LEFT), electrode(LEFT, "handle"))
    assert via.value == pytest.approx(5.0) and resistive.links[via.path[0]].kind == "via"
    assert resistance_between(resistive.links, electrode(STATOR), shuttle).state == "open"  # another net


def test_demo_without_resistivity(demo):
    structure = demo["structure"]
    pad = structure.electrode_at(PAD_TOP_RIGHT, "device").index
    shuttle = structure.electrode_at(SHUTTLE, "device").index
    report = resistance_between(structure.links, pad, shuttle)
    assert report.state == "unknown" and all(structure.links[k].kind == "beam" for k in report.unknown)
    stub = structure.electrode_at(PAD_STUB, "device").index
    assert resistance_between(structure.links, stub, shuttle).state == "ideal"  # a bridge needs no resistivity
