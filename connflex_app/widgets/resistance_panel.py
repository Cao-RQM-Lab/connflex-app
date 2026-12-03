"""Right panel of the electrical tab: resistance between two electrodes through their links."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from connflex_core import Link

from connflex_app import paint
from connflex_app.resistance import NO_RESISTIVITY, ResistanceReport, explain, headline, link_counts, link_name, resistance_between
from connflex_app.session import Project
from connflex_app.units import fmt_si
from connflex_app.widgets.chips import Collapsible, dot_icon
from connflex_app.widgets.timeline_panel import net_hex

ROW_HEIGHT = 24
AMBER = "#fbbf24"
CYAN = "#22d3ee"
LINK_ROWS = 2000  # links listed; a layout with more shows its first ones
ICON_LIMIT = 400  # electrodes listed with a colour dot; thousands of dots take seconds to draw
PLURALS = {"beam": "beams", "bridge": "bridges", "via": "vias", "wire": "wires"}


def _cell(text: str, align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setTextAlignment(align)
    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    return item


def _ohms(link: Link) -> str:
    if link.resistance is None:
        return "no resistance"
    return fmt_si(float(link.resistance), "Ω") if link.resistance else "ideal"


def _table(headers: list[str], rows_shown: int) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(ROW_HEIGHT)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    header = table.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
    table.setFixedHeight(rows_shown * ROW_HEIGHT + header.sizeHint().height() + 4)
    return table


class ResistancePanel(QWidget):
    """Reads the resistance a source would see between two electrodes.

    Electrodes are the pieces of silicon that links (beams, bridges, vias, and wires) join.
    The first one picked is A (amber in the views), the second is B (cyan). A click in a view
    selects A; a click with Shift, Ctrl, or Cmd held selects B. The readout comes from the
    structure alone and needs no capacitance model.
    """

    picksChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._a = -1
        self._b = -1
        self._hover = -1
        self._report: ResistanceReport | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.hint = QLabel("Click an electrode in a view to select A; hold Shift or Ctrl (⌘) and click to select B.")
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        picks = QGridLayout()
        layout.addLayout(picks)  # into its parent first: PySide mishandles widgets added to a grid layout that has no parent yet
        picks.setHorizontalSpacing(6)
        picks.setVerticalSpacing(6)
        self.a_combo = QComboBox()
        self.b_combo = QComboBox()
        for row, (name, color, combo) in enumerate((("A", AMBER, self.a_combo), ("B", CYAN, self.b_combo))):
            tag = QLabel(name)
            tag.setStyleSheet(f"color: {color}; font-weight: 700;")
            picks.addWidget(tag, row, 0)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(16)
            combo.currentIndexChanged.connect(lambda _index: self._combo_changed())
            picks.addWidget(combo, row, 1)
        self.swap_button = QPushButton("Swap")
        self.swap_button.clicked.connect(lambda: self.set_picks(self._b, self._a))
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(lambda: self.set_picks(-1, -1))
        picks.addWidget(self.swap_button, 0, 2)
        picks.addWidget(self.clear_button, 1, 2)
        picks.setColumnStretch(1, 1)

        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(4)
        self.title = QLabel("Resistance")
        self.title.setObjectName("muted")
        self.title.setWordWrap(True)
        self.value = QLabel("—")
        self.value.setStyleSheet("font-size: 22px; font-weight: 700;")
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.value.setToolTip(
            "Resistance between the two electrodes through the beams, bridges, vias, and wires that link them.\n"
            "Beams take theirs from the device resistivity, vias and wires as set; bridges are ideal."
        )
        self.detail = QLabel("")
        self.detail.setObjectName("muted")
        self.detail.setWordWrap(True)
        card_layout.addWidget(self.title)
        card_layout.addWidget(self.value)
        card_layout.addWidget(self.detail)
        layout.addWidget(card)

        self.path_title = QLabel("Path of least resistance")
        self.path_title.setObjectName("muted")
        layout.addWidget(self.path_title)
        self.path = _table(["Link", "From → to", "Resistance"], 5)
        self.path.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.path.setToolTip("The links current takes from A to B along the path of fewest ohms, in order")
        layout.addWidget(self.path)

        links = QWidget()
        links_layout = QVBoxLayout(links)
        links_layout.setContentsMargins(0, 0, 0, 0)
        links_layout.setSpacing(4)
        self.links = _table(["Link", "Joins", "Resistance"], 8)
        self.links.setToolTip("Every link of the structure. Click a row to select the two electrodes it joins as A and B.")
        self.links.itemSelectionChanged.connect(self._link_clicked)
        links_layout.addWidget(self.links)
        layout.addWidget(Collapsible("All links", links, expanded=True))

        self.status = QLabel("")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)
        self.set_project(None)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(420, 700)

    # ------------------------------------------------------------------ data
    def set_project(self, project: Project | None) -> None:
        self._project = project
        self._a = self._b = self._hover = -1
        self._fill_combos()
        self._fill_links()
        self._refresh()

    def picks(self) -> tuple[int, int]:
        """Electrode indices of A and B, -1 where none is picked."""
        return self._a, self._b

    def report(self) -> ResistanceReport | None:
        """The resistance between A and B, when both are picked."""
        return self._report

    def set_picks(self, a: int, b: int) -> None:
        count = len(self._project.structure.electrodes) if self._project is not None else 0
        self._a = a if 0 <= a < count else -1
        self._b = b if 0 <= b < count and b != self._a else -1
        self._sync_combos()
        self._refresh()
        self.picksChanged.emit()

    def _electrode_of(self, group: int) -> int:
        """Electrode of a paint group, or -1 for none and for the beams of a net."""
        if self._project is None or not 0 <= group < self._project.groups.electrodes:
            return -1
        return group

    def pick_group(self, group: int, second: bool) -> None:
        """Take a click on paint group ``group`` in a view: A, or B when ``second``.

        A beam or a bridge is a link and no electrode, so a click on one changes nothing; a
        click on nothing clears the selection.
        """
        if self._project is None:
            return
        electrode = self._electrode_of(group)
        if electrode < 0:
            if group < 0 and not second:
                self.set_picks(-1, -1)
            return
        if second:
            if electrode != self._a:
                self.set_picks(self._a, electrode)
        else:
            self.set_picks(electrode, self._b if self._b != electrode else -1)

    def hover_group(self, group: int) -> None:
        electrode = self._electrode_of(group)
        if electrode != self._hover:
            self._hover = electrode
            self.picksChanged.emit()

    def describe_group(self, group: int) -> str:
        """Status-bar text for what is under the pointer."""
        project = self._project
        if project is None or group < 0:
            return ""
        electrode = self._electrode_of(group)
        if electrode < 0:
            return f"Beams and bridges of net {int(project.groups.net[group])}: links between electrodes, not electrodes"
        return self._title(electrode)

    def paint_table(self) -> np.ndarray | None:
        """Colours of every paint group for the views: by net, with electrodes A and B marked."""
        project = self._project
        if project is None:
            return None
        table = paint.by_category(project.groups, "net")
        hover = [self._hover] if self._hover >= 0 and self._hover not in (self._a, self._b) else []
        return paint.with_picks(table, [self._a] if self._a >= 0 else [], [self._b] if self._b >= 0 else [], hover)

    # -------------------------------------------------------------- internals
    def _title(self, electrode: int) -> str:
        e = self._project.structure.electrodes[electrode]
        return f"Electrode {e.index} · {e.layer} · {'anchor' if e.body == 0 else f'body {e.body}'} · net {e.net}"

    def _fill_combos(self) -> None:
        electrodes = self._project.structure.electrodes if self._project is not None else ()
        icons = len(electrodes) <= ICON_LIMIT
        for combo in (self.a_combo, self.b_combo):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("— none —", -1)
            for e in electrodes:
                if icons:
                    combo.addItem(dot_icon(net_hex(e.net)), self._title(e.index), e.index)
                else:
                    combo.addItem(self._title(e.index), e.index)
            combo.setEnabled(bool(electrodes))
            combo.blockSignals(False)
        self._sync_combos()

    def _sync_combos(self) -> None:
        for combo, electrode in ((self.a_combo, self._a), (self.b_combo, self._b)):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(combo.findData(electrode), 0))
            combo.blockSignals(False)

    def _combo_changed(self) -> None:
        a, b = self.a_combo.currentData(), self.b_combo.currentData()
        self.set_picks(-1 if a is None else int(a), -1 if b is None else int(b))

    def _fill_links(self) -> None:
        table = self.links
        table.blockSignals(True)
        table.setRowCount(0)
        links = self._project.structure.links if self._project is not None else ()
        shown = links[:LINK_ROWS]
        table.setRowCount(len(shown))
        for row, link in enumerate(shown):
            name = _cell(link_name(link), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            name.setData(Qt.ItemDataRole.UserRole, link.index)
            table.setItem(row, 0, name)
            table.setItem(row, 1, _cell(f"E{link.electrodes[0]} – E{link.electrodes[1]}", Qt.AlignmentFlag.AlignCenter))
            table.setItem(row, 2, _cell(_ohms(link)))
        table.blockSignals(False)
        if self._project is None:
            self.status.setText("Extract a structure first.")
            return
        counts = link_counts(links)
        parts = ", ".join(f"{count} {kind if count == 1 else PLURALS.get(kind, kind + 's')}" for kind, count in counts.items())
        text = f"{len(links)} link{'s' if len(links) != 1 else ''}" + (f": {parts}." if parts else ".")
        if len(links) > LINK_ROWS:
            text += f" The list shows the first {LINK_ROWS:,}."
        if any(link.resistance is None for link in links):
            text += f" Beams have no resistance: the device material has no resistivity. {NO_RESISTIVITY}"
        self.status.setText(text)

    def _link_clicked(self) -> None:
        rows = self.links.selectionModel().selectedRows()
        if not rows or self._project is None:
            return
        index = self.links.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        link = self._project.structure.links[int(index)]
        if (self._a, self._b) != tuple(link.electrodes):
            self.set_picks(*link.electrodes)

    def _refresh(self) -> None:
        """Fill the readout and the path from the picks."""
        project, a, b = self._project, self._a, self._b
        self.swap_button.setEnabled(a >= 0 and b >= 0)
        self.clear_button.setEnabled(a >= 0 or b >= 0)
        self.path.setRowCount(0)
        self._report = None
        if project is None or a < 0 or b < 0:
            self.value.setText("—")
            self.detail.setText("")
            if project is None:
                self.title.setText("Resistance")
            elif a >= 0:
                self.title.setText(f"Pick a second electrode to read the resistance from E{a}.")
            else:
                self.title.setText("Select two electrodes in a view or above to read the resistance between them.")
            return
        structure = project.structure
        report = resistance_between(structure.links, a, b)
        self._report = report
        self.title.setText(f"Resistance between E{a} and E{b}")
        self.value.setText(headline(report))
        text = explain(report)
        nets = structure.electrodes[a].net, structure.electrodes[b].net
        if report.state == "open" and nets[0] != nets[1]:
            text += f" They are on different nets, nets {nets[0]} and {nets[1]}."
        self.detail.setText(text)
        self.path.setRowCount(len(report.path))
        here = a
        for row, index in enumerate(report.path):
            link = structure.links[index]
            there = link.electrodes[1] if link.electrodes[0] == here else link.electrodes[0]
            self.path.setItem(row, 0, _cell(link_name(link), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter))
            self.path.setItem(row, 1, _cell(f"E{here} → E{there}", Qt.AlignmentFlag.AlignCenter))
            self.path.setItem(row, 2, _cell(_ohms(link)))
            here = there
