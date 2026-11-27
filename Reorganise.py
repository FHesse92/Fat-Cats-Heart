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

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QMessageBox,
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
        return root / ("Unassigned_Phase" if phase_index is None else f"Phase_{phase_index:02d}")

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
            "phase_index": "" if phase_index is None else phase_index,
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
        ctl.log(f"  Phase {phase_index:02d}: {len(images)}")
    ctl.log("\nLAX images per view:")
    for view in ("2Ch", "3Ch", "4Ch"):
        ctl.log(f"  {view}: {sum(i['axis'] == 'LAX' and i['group'] == view for i in all_images)}")
    ctl.log("\nFlow images per phase:")
    for phase_index, images in sorted(flow_phases.items()):
        ctl.log(f"  Phase {phase_index:02d}: {len(images)}")
    if failed:
        ctl.log("\nFirst unreadable files:")
        for filename, error in failed[:10]:
            ctl.log(f"  {filename}: {error}")
    return {"copied": len(tasks), "images": len(all_images)}


# ============================================================
# TAB
# ============================================================


class ReorganiseTab(TaskTab):
    def __init__(self, ctx):
        super().__init__(
            ctx, "Re-Organise Raw CMRI Images",
            "Copies the raw DICOM files into SAX / LAX (2Ch, 3Ch, 4Ch) / FLOW / MAPPING / DERIVED "
            "folders, with SAX and flow images grouped into Phase_XX folders by TriggerTime rank. "
            "Originals are never moved. A grouping_report.csv is written to the output folder.")
        self.slot_combo = QComboBox()
        for key in RESULT_KEYS:
            self.slot_combo.addItem(slot_name(ctx, key), key)  # the names from the Setup tab
        self.slot_combo.addItem("Both", "AB")
        self.slot_combo.setToolTip("Slot A and B can hold two different patients (set their raw and "
                                   "re-organised folders on the Setup tab).")
        self.form.addRow("Re-organise images of", self.slot_combo)
        self.update_slot_names()
        ctx.grid_changed.connect(self.update_slot_names)  # also emitted when a name is edited
        self.clear_check = QCheckBox("Delete the previous output folder first")
        self.clear_check.setToolTip("Only tick this if the output folder holds generated results only.")
        self.form.addRow(self.clear_check)

    def update_slot_names(self):
        """Show the patient / model names typed on the Setup tab in the list."""
        names = [slot_name(self.ctx, key) for key in RESULT_KEYS]
        for index, name in enumerate(names):
            self.slot_combo.setItemText(index, name)
        self.slot_combo.setItemText(len(names), " and ".join(names))

    def make_job(self):
        jobs, seen = [], set()
        for key in self.slot_combo.currentData():  # "A", "B" or "AB"
            raw, out = slot_raw(self.ctx, key), slot_reorg(self.ctx, key)
            if (raw, out) in seen:  # both slots use the same images: do it once
                continue
            seen.add((raw, out))
            if not Path(raw).is_dir():
                raise ValueError(f"Raw DICOM folder of slot {key} not found:\n{raw}\n\n"
                                 "Set it on the Setup tab.")
            jobs.append((key, raw, out))
        clear = self.clear_check.isChecked()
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
