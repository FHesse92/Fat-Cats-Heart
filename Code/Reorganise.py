"""
Fat Cat's Heart - re-organise raw CMRI images
=====================================================
Copies raw DICOM files into SAX / LAX (2Ch, 3Ch, 4Ch) / FLOW / MAPPING / DERIVED folders,
grouping SAX and flow images into Phase_XX folders by TriggerTime rank, and writes
grouping_report.csv. Originals are never moved.

Backend: reorganise_dicoms(ctl, input_dir, output_dir, clear_previous)
GUI:     ReorganiseTab (loaded by Main)
"""

import csv
import pydicom
import shutil

from collections import defaultdict
from pathlib import Path

from html import escape

from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QPalette, QTextDocument
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QMessageBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStyleOptionViewItem,
    QStylePainter,
)

# shared code: Main registers itself under this name when run as a script
from Main import (
    APP_NAME,
    RESULT_KEYS,
    TaskTab,
    get_float,
    get_int,
    get_slice_coordinate,
    slot_name,
    slot_raw,
    slot_reorg,
)


# ============================================================
# DICOM CLASSIFICATION AND RE-ORGANISATION
# ============================================================


def safe_name(value):
    for character in '<>:"/\\|?*':
        value = value.replace(character, "_")
    return value.strip().rstrip(".") or "Unknown"


def reorg_metadata(path):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    if not hasattr(ds, "SOPClassUID"):
        return None
    return {
        "path": path,
        "description": str(getattr(ds, "SeriesDescription", "Unknown")).strip(),
        "series_uid": str(getattr(ds, "SeriesInstanceUID", "Unknown")),
        "trigger": get_float(ds, "TriggerTime"),
        "position": get_slice_coordinate(ds),
        "instance": get_int(ds, "InstanceNumber", 0),
    }


def classify_image(item):
    description = item["description"]
    lower = description.lower()

    if "cine_segmented_lax_2ch" in lower:
        return "LAX", "2Ch"
    if "cine_segmented_lax_3ch" in lower:
        return "LAX", "3Ch"
    if "cine_segmented_lax_4ch" in lower:
        return "LAX", "4Ch"
    if lower.startswith("cine_segmented_sax_"):
        return "SAX", "SAX"
    if lower.startswith("flow_250_tp_aov_bh_epat@c"):
        return "FLOW", "AoV"
    if "shmolli" in lower or "t1map" in lower:
        return "MAPPING", safe_name(description)
    if "fitparams" in lower:
        return "DERIVED", safe_name(description)
    return "OTHER", safe_name(description)


REPORT_NAME = "grouping_report.csv"
STATUS_NONE, STATUS_UP_TO_DATE, STATUS_DIFFERENT = "none", "up_to_date", "different"


def reorganisation_status(input_dir, output_dir):
    """Is the output folder already the re-organised copy of the input folder?

    Returns (status, text). STATUS_NONE: nothing re-organised there yet. STATUS_UP_TO_DATE: every
    image of the grouping report is in the output, nothing is missing or extra, and no readable DICOM in
    the input is absent from the report. STATUS_DIFFERENT: the folder has files, but it does not match
    the input (images added or removed, or copies left by an earlier run)."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    report = output_dir / REPORT_NAME
    if not output_dir.is_dir() or not any(output_dir.iterdir()):
        return STATUS_NONE, ""
    if not report.is_file():
        return STATUS_NONE, ""
    try:
        with report.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        sources = {str(Path(r["source_file"])) for r in rows}
        outputs = [Path(r["output_file"]) for r in rows]
    except Exception:  # noqa: BLE001
        return STATUS_DIFFERENT, "the grouping report in it cannot be read"
    missing = [o for o in outputs if not o.is_file()]
    if missing:
        return STATUS_DIFFERENT, f"{len(missing):,} images of the grouping report are missing from it"
    in_output = sum(1 for p in output_dir.rglob("*") if p.is_file()) - 1  # without the report
    if in_output != len(outputs):
        return STATUS_DIFFERENT, (f"it holds {in_output:,} files but the grouping report lists "
                                  f"{len(outputs):,} (copies from an earlier run?)")
    in_res, out_res = input_dir.resolve(), output_dir.resolve()
    unseen = 0
    for path in input_dir.rglob("*"):
        if not path.is_file() or str(path) in sources:
            continue
        if in_res in out_res.parents and out_res in path.resolve().parents:
            continue
        try:
            if reorg_metadata(path) is not None:
                unseen += 1
        except Exception:  # noqa: BLE001 - not a DICOM
            pass
    if unseen:
        return STATUS_DIFFERENT, f"{unseen:,} DICOM images in the raw folder are not in it yet"
    return STATUS_UP_TO_DATE, f"{len(outputs):,} images"


def reorganise_dicoms(ctl, input_dir, output_dir, clear_previous=False):
    """Copy DICOMs into <axis>/<group>/Phase_XX folders (originals are never moved)."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    in_res, out_res = input_dir.resolve(), output_dir.resolve()
    if clear_previous and output_dir.exists():
        if in_res == out_res or out_res in in_res.parents:
            raise ValueError(
                "Refusing to clear the output folder: it contains (or is) the input folder."
            )
        if out_res.parent == out_res:
            raise ValueError("Refusing to clear a drive root.")
        ctl.log(f"Clearing previous output: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_inside_in = in_res in out_res.parents

    files = [p for p in input_dir.rglob("*") if p.is_file()]
    ctl.log(f"Scanning {len(files):,} files in {input_dir}")

    all_images, failed = [], []
    for n, path in enumerate(files):
        if n % 25 == 0:
            ctl.check()
            ctl.progress(n, len(files))
        if out_inside_in and out_res in path.resolve().parents:
            continue
        try:
            item = reorg_metadata(path)
            if item is None:
                continue
            item["axis"], item["group"] = classify_image(item)
            all_images.append(item)
        except Exception as exc:  # noqa: BLE001
            failed.append((str(path), str(exc)))

    # ---- phase index = rank of TriggerTime within each series ----
    series_groups = defaultdict(list)
    for item in all_images:
        series_groups[(item["axis"], item["group"], item["series_uid"])].append(item)

    for images in series_groups.values():
        timed = sorted(
            (i for i in images if i["trigger"] is not None),
            key=lambda i: (i["trigger"], i["instance"], i["path"].name),
        )
        for index, item in enumerate(timed):
            item["phase_index"] = index
        for item in images:
            if item["trigger"] is None:
                item["phase_index"] = None  # never invent a cardiac phase

    # ---- decide destinations ----
    tasks = []  # (item, folder, phase_index)

    def phase_folder(root, phase_index):
        return root / ("Unassigned_Phase" if phase_index is None else f"Phase_{phase_index + 1:02d}")

    sax = [i for i in all_images if i["axis"] == "SAX"]
    sax_phases = defaultdict(list)
    for item in sax:
        if item["phase_index"] is not None:
            sax_phases[item["phase_index"]].append(item)
    for phase_index, images in sorted(sax_phases.items()):
        images.sort(key=lambda i: (i["position"] is None,
                                   i["position"] if i["position"] is not None else 0.0,
                                   i["description"]))
        for item in images:
            tasks.append((item, phase_folder(output_dir / "SAX", phase_index), phase_index))
    for item in sax:
        if item["phase_index"] is None:
            tasks.append((item, phase_folder(output_dir / "SAX", None), None))

    for item in all_images:
        if item["axis"] == "LAX":
            tasks.append((item, phase_folder(output_dir / "LAX" / item["group"],
                                             item["phase_index"]), item["phase_index"]))

    flow = [i for i in all_images if i["axis"] == "FLOW"]
    flow_phases = defaultdict(list)
    for item in flow:
        tasks.append((item, phase_folder(output_dir / "FLOW" / "AoV", item["phase_index"]),
                      item["phase_index"]))
        if item["phase_index"] is not None:
            flow_phases[item["phase_index"]].append(item)

    for item in all_images:
        if item["axis"] in {"MAPPING", "DERIVED", "OTHER"}:
            tasks.append((item, output_dir / item["axis"] / item["group"]
                          / safe_name(item["series_uid"][-20:]), None))

    # ---- copy ----
    report_rows = []
    for n, (item, folder, phase_index) in enumerate(tasks):
        if n % 25 == 0:
            ctl.check()
            ctl.progress(n, len(tasks))
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f"{safe_name(item['description'])}__{item['path'].name}"
        counter = 1
        while destination.exists():
            destination = folder / f"{destination.stem.split('__#')[0]}__#{counter}{item['path'].suffix}"
            counter += 1
        shutil.copy2(item["path"], destination)
        report_rows.append({
            "axis": item["axis"],
            "group": item["group"],
            "series_description": item["description"],
            "series_uid": item["series_uid"],
            "phase_index": "" if phase_index is None else phase_index + 1,   # counted from 1, like the folders
            "trigger_time_ms": "" if item["trigger"] is None else item["trigger"],
            "slice_coordinate": "" if item["position"] is None else item["position"],
            "source_file": str(item["path"]),
            "output_file": str(destination),
        })

    report_path = output_dir / "grouping_report.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()) if report_rows else
                                ["axis", "group", "series_description", "series_uid", "phase_index",
                                 "trigger_time_ms", "slice_coordinate", "source_file", "output_file"])
        writer.writeheader()
        writer.writerows(report_rows)

    ctl.progress(len(tasks), len(tasks))
    ctl.log("")
    ctl.log("=" * 60)
    ctl.log("DICOM ORGANISATION COMPLETE")
    ctl.log("=" * 60)
    ctl.log(f"Readable DICOM images: {len(all_images):,}")
    ctl.log(f"Files copied: {len(tasks):,}")
    ctl.log(f"Series detected: {len(series_groups)}")
    ctl.log(f"Files skipped (not readable as DICOM): {len(failed):,}")
    ctl.log(f"Output: {output_dir}")
    ctl.log(f"CSV report: {report_path}")
    ctl.log("\nImages by category:")
    for axis in ("SAX", "LAX", "FLOW", "MAPPING", "DERIVED", "OTHER"):
        ctl.log(f"  {axis}: {sum(i['axis'] == axis for i in all_images)}")
    ctl.log("\nSAX images per phase:")
    for phase_index, images in sorted(sax_phases.items()):
        ctl.log(f"  Phase {phase_index + 1:02d}: {len(images)}")
    ctl.log("\nLAX images per view:")
    for view in ("2Ch", "3Ch", "4Ch"):
        ctl.log(f"  {view}: {sum(i['axis'] == 'LAX' and i['group'] == view for i in all_images)}")
    ctl.log("\nFlow images per phase:")
    for phase_index, images in sorted(flow_phases.items()):
        ctl.log(f"  Phase {phase_index + 1:02d}: {len(images)}")
    if failed:
        ctl.log("\nFirst unreadable files:")
        for filename, error in failed[:10]:
            ctl.log(f"  {filename}: {error}")
    return {"copied": len(tasks), "images": len(all_images)}


# ============================================================
# COMBO BOX WITH A COLOURED WORD (the "and" between the patient names is red)
# ============================================================

AND_COLOUR = "#8b0000"
RICH_ROLE = 257  # Qt.UserRole + 1: item data holding the item text as HTML


def name_html(name):
    """A patient name inside a drop-down item: bold, dark red (the <b> colour is set when drawing,
    so greyed-out and highlighted items stay readable)."""
    return f"<b>{escape(name)}</b>"


def _document(html, colour, width=-1, name_colour=None):
    document = QTextDocument()
    document.setDefaultStyleSheet(f"body {{ color: {colour}; }} b {{ color: {name_colour or colour}; }}")
    document.setHtml(f"<body>{html}</body>")
    document.setDocumentMargin(0)
    if width > 0:
        document.setTextWidth(width)
    return document


class RichItemDelegate(QStyledItemDelegate):
    """Draws the drop-down list items from their HTML (RICH_ROLE) so one word can have its own colour."""

    def paint(self, painter, option, index):
        html = index.data(RICH_ROLE)
        if not html:
            return super().paint(painter, option, index)
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        item.text = ""
        widget = option.widget
        style = widget.style() if widget is not None else None
        if style is not None:
            style.drawControl(QStyle.CE_ItemViewItem, item, painter, widget)  # background, highlight
        selected = bool(option.state & QStyle.State_Selected)
        if selected:
            colour = option.palette.color(QPalette.HighlightedText).name()
        elif not (option.state & QStyle.State_Enabled):  # greyed-out option
            colour = option.palette.color(QPalette.Disabled, QPalette.Text).name()
        else:
            colour = option.palette.color(QPalette.Text).name()
        usable = bool(option.state & QStyle.State_Enabled) and not selected
        document = _document(html, colour, name_colour=AND_COLOUR if usable else colour)
        painter.save()
        painter.translate(option.rect.left() + 6,
                          option.rect.top() + (option.rect.height() - document.size().height()) / 2)
        document.drawContents(painter)
        painter.restore()

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        html = index.data(RICH_ROLE)
        if html:
            document = _document(html, "black")
            size.setHeight(max(size.height(), int(document.size().height()) + 6))
        return size


class RichComboBox(QComboBox):
    """QComboBox whose current item (and list) can show a coloured word inside the text."""

    def __init__(self):
        super().__init__()
        self.setItemDelegate(RichItemDelegate(self))

    def paintEvent(self, event):
        html = self.itemData(self.currentIndex(), RICH_ROLE)
        if not html:
            return super().paintEvent(event)
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        option.currentText = ""
        painter.drawComplexControl(QStyle.CC_ComboBox, option)
        field = self.style().subControlRect(QStyle.CC_ComboBox, option,
                                            QStyle.SC_ComboBoxEditField, self)
        text_colour = self.palette().color(QPalette.ButtonText).name()
        document = _document(html, text_colour, name_colour=AND_COLOUR if self.isEnabled() else text_colour)
        painter.save()
        painter.translate(field.left() + 4, field.top() + (field.height() - document.size().height()) / 2)
        painter.setClipRect(QRectF(0, 0, field.width() - 4, document.size().height() + 2))
        document.drawContents(painter)
        painter.restore()


# ============================================================
# TAB
# ============================================================


DARK_RED = "#8b0000"


def _red(text):
    return f'<span style="color:{DARK_RED}; font-weight:bold;">{escape(text)}</span>'


class ReorganiseTab(TaskTab):
    ORANGE_SETTINGS = True
    def __init__(self, ctx):
        super().__init__(
            ctx, "Re-Organise the CMRI Data",
            # rich text (the paragraph tag makes Qt treat the whole text as HTML); dark red words
            f"<p>Copies the raw DICOM files into {_red('SAX / LAX (2Ch, 3Ch, 4Ch) / FLOW / MAPPING')} "
            f"folders, with SAX and flow images grouped into {_red('Phase_XX')} folders by "
            f"TriggerTime rank. Originals are never moved. A {_red('grouping_report.csv')} is "
            "written to the output folder.</p>")
        self.slot_combo = RichComboBox()
        for key in RESULT_KEYS:
            self.slot_combo.addItem(slot_name(ctx, key), key)  # the names from the Setup tab
        self.slot_combo.addItem("Both", "AB")
        self.slot_combo.setToolTip("Slot A and B can hold two different patients (set their raw and "
                                   "re-organised folders on the Setup tab).")
        self.form.addRow("Re-organise images of patient(s)", self.slot_combo)
        self.update_slot_names()
        ctx.grid_changed.connect(self.update_slot_names)  # also emitted when a name is edited
        ctx.fields_changed.connect(self.update_slot_names)  # and when any folder is typed in
        self.clear_check = QCheckBox("Delete the previous output folder first")
        self.clear_check.setToolTip("Only tick this if the output folder holds generated results only.")
        self.form.addRow(self.clear_check)

    def update_slot_names(self):
        """Show the patient / model names typed on the Setup tab in the list."""
        names = [slot_name(self.ctx, key) for key in RESULT_KEYS]
        for index, name in enumerate(names):
            self.slot_combo.setItemText(index, name)
            self.slot_combo.setItemData(index, name_html(name), RICH_ROLE)  # name: bold dark red
        self.slot_combo.setItemText(len(names), " and ".join(names))  # plain text (searching, tooltips)
        self.slot_combo.setItemData(len(names), " and ".join(name_html(n) for n in names), RICH_ROLE)
        self.update_slot_availability()
        self.slot_combo.update()

    def slot_has_input(self, key):
        """True when the Setup tab has both image folders typed in for this patient."""
        if key == "A":
            fields = (getattr(self.ctx, "raw_dir", ""), getattr(self.ctx, "reorg_dir", ""))
        else:
            fields = (getattr(self.ctx, "raw_dir_b", ""), getattr(self.ctx, "reorg_dir_b", ""))
        return all(str(value or "").strip() for value in fields)

    def update_slot_availability(self):
        """Grey out the options whose Setup-tab folder fields are empty ('A and B' needs both)."""
        usable = {"A": self.slot_has_input("A"), "B": self.slot_has_input("B")}
        usable["AB"] = usable["A"] and usable["B"]
        model = self.slot_combo.model()
        for index in range(self.slot_combo.count()):
            key = ("A", "B", "AB")[index]
            model.item(index).setEnabled(usable[key])
        if not usable[("A", "B", "AB")[self.slot_combo.currentIndex()]]:
            for index, key in enumerate(("A", "B", "AB")):  # move off a greyed-out choice
                if usable[key]:
                    self.slot_combo.setCurrentIndex(index)
                    break

    def make_job(self):
        jobs, seen = [], set()
        for key in self.slot_combo.currentData():  # "A", "B" or "AB"
            raw, out = slot_raw(self.ctx, key), slot_reorg(self.ctx, key)
            if (raw, out) in seen:  # both slots use the same images: do it once
                continue
            seen.add((raw, out))
            if not str(raw).strip() or not str(out).strip():
                raise ValueError(f"The raw and re-organised folders of {slot_name(self.ctx, key)} "
                                 "are not set. Set them on the Setup tab.")
            if not Path(raw).is_dir():
                raise ValueError(f"Raw DICOM folder of slot {key} not found:\n{raw}\n\n"
                                 "Set it on the Setup tab.")
            jobs.append((key, raw, out))
        for _, _, out in jobs:
            Path(out).mkdir(parents=True, exist_ok=True)  # a missing output folder is created
        clear = self.clear_check.isChecked()
        if not clear:
            # catch: do not copy everything a second time (that doubles every image and phase)
            todo = []
            for key, raw, out in jobs:
                status, detail = reorganisation_status(raw, out)
                name = slot_name(self.ctx, key)
                if status == STATUS_UP_TO_DATE:
                    QMessageBox.information(
                        self, APP_NAME,
                        f"{name}: the re-organised folder is already up to date ({detail}), so it "
                        f"should not be run again.\n\n{out}\n\nRunning it again would copy every "
                        "image a second time and double the number of phases. To redo it from "
                        "scratch, tick 'Delete the previous output folder first'.")
                elif status == STATUS_DIFFERENT:
                    QMessageBox.warning(
                        self, APP_NAME,
                        f"{name}: the output folder already holds re-organised images, but it does "
                        f"not match the raw folder: {detail}.\n\n{out}\n\nRunning it again on top "
                        "would add copies. Tick 'Delete the previous output folder first' and run "
                        "again to rebuild it cleanly.")
                else:
                    todo.append((key, raw, out))
            if not todo:
                return None
            jobs = todo
        if clear and QMessageBox.question(
                self, APP_NAME,
                "This will permanently delete:\n\n" + "\n".join(out for _, _, out in jobs)
                + "\n\nContinue?") != QMessageBox.Yes:
            return None

        def job(ctl):
            summary = {}
            for key, raw, out in jobs:
                ctl.check()
                if len(jobs) > 1:
                    ctl.log(f"\n===== Slot {key} ({slot_name(self.ctx, key)}) =====")
                summary[key] = reorganise_dicoms(ctl, raw, out, clear)
            return summary
        return job
