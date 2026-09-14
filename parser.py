from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import camelot
import pandas as pd
import pdfplumber

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TIME_RE = re.compile(r"\((\d{2}:\d{2})\s*-\s*(\d{2}:\d{2})\)")
SESSION_RE = re.compile(r"\b(\d{4})\s*-\s*(\d{4})\b")
SEMESTER_RE = re.compile(r"Semester#\s*(\d+)")
DEGREE_RE = re.compile(r"^(BS|MS|PhD)\s+(?:in\s+)?", re.IGNORECASE)
SECTION_RE = re.compile(r"(Regular|Self Support)\s*\d+", re.IGNORECASE)
PROGRAM_CODES = {"computer science - specialization in artificial intelligence": "AI"}
PROGRAM_NAMES = {"computer science - specialization in artificial intelligence": "Artificial Intelligence"}
ROOM_RE = re.compile(r"\b(?:smart room|smart lab|committee room|online|room|hall|lab|cr|l)\b", re.IGNORECASE)
ROW_GAP_THRESHOLD = 80

MIN_ROOM_SEAM_GAP = 20.0

GRID_CLUSTER_TOL = 2.0
GRID_SNAP_TOL = 2.0


@dataclass
class ParsedSession:
    combined_class: str | None
    course_title: str | None
    course_code: str | None
    course_truncated: bool
    program_line: str | None
    program_truncated: bool
    degree: str | None
    program: str | None
    program_code: str | None
    section: str | None
    session: str | None
    semester: int | None
    teacher_name: str | None
    teacher_truncated: bool
    start_time: str | None
    end_time: str | None
    practical: bool
    raw_lines: list[str]

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Candidate:
    page: int
    region: int
    day: str
    top: float
    bottom: float
    room: str | None
    lines: list[str]


@dataclass
class RoomBand:
    label: str
    top: float
    bottom: float


def parse_timetable(
    pdf_path: str, *, resolve_truncated: bool = True, keep_truncated: bool = False
) -> dict:
    timetable, _ = parse_timetable_with_report(
        pdf_path, resolve_truncated=resolve_truncated, keep_truncated=keep_truncated
    )
    return timetable


def parse_timetable_with_report(
    pdf_path: str, *, resolve_truncated: bool = True, keep_truncated: bool = False
) -> tuple[dict, dict]:
    report: dict = {
        "status": "failed",
        "regions": [],
        "rooms": [],
        "warnings": [],
        "page_count": 0,
        "off_grid_cells": 0,
    }
    candidates, report = extract_candidates(pdf_path)
    references = collect_program_references(pdf_path, candidates)
    timetable: dict[str, dict[str, list[dict]]] = {}

    for candidate in candidates:
        room = candidate.room
        if not room:
            report["warnings"].append({
                "type": "unassigned_session",
                "page": candidate.page,
                "region": candidate.region,
                "day": candidate.day,
                "top": round(candidate.top, 1),
                "lines": candidate.lines,
            })
            continue
        sessions = parse_cell(
            "\n".join(candidate.lines),
            references,
            resolve_truncated=resolve_truncated,
            keep_truncated=keep_truncated,
        )
        if not sessions:
            report["warnings"].append({
                "type": "malformed_session",
                "page": candidate.page,
                "region": candidate.region,
                "day": candidate.day,
                "room": room,
                "top": round(candidate.top, 1),
                "lines": candidate.lines,
            })
            continue
        timetable.setdefault(candidate.day, {}).setdefault(room, []).extend(
            item.to_dict() for item in sessions
        )

    infer_missing_semesters(timetable)
    report["summary"] = {
        "pages": report.pop("page_count"),
        "regions": len(report["regions"]),
        "rooms": len({item["room"] for item in report["rooms"]}),
        "sessions": sum(
            len(items)
            for rooms in timetable.values()
            for items in rooms.values()
        ),
        "warnings": len(report["warnings"]),
        "cells_off_grid": report.pop("off_grid_cells", 0),
    }
    report["status"] = (
        "failed" if not candidates else ("partial" if report["warnings"] else "clean")
    )
    return {"timestamp": datetime.now().isoformat(), "rooms": report["rooms"], **timetable}, report


# ---------------------------------------------------------------------------
# Hybrid extraction: camelot grid structure + pdfplumber word positions
# ---------------------------------------------------------------------------


def extract_candidates(pdf_path: str) -> tuple[list[Candidate], dict]:
    report: dict = {
        "status": "failed",
        "regions": [],
        "rooms": [],
        "warnings": [],
        "page_count": 0,
        "off_grid_cells": 0,
    }
    candidates: list[Candidate] = []
    try:
        pdf = pdfplumber.open(pdf_path)
    except Exception as exc:
        report["warnings"].append({"type": "pdf_open_error", "message": str(exc)})
        return candidates, report

    camelot_grids = _build_camelot_grids(pdf_path)

    with pdf:
        report["page_count"] = len(pdf.pages)
        for page_number, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(use_text_flow=True, keep_blank_chars=False)
            lines = make_lines(words)
            headers = find_day_headers(lines)
            page_height = page.height
            grid = camelot_grids.get(page_number)

            for region_idx, header in enumerate(headers, start=1):
                next_top = (
                    headers[region_idx]["top"]
                    if region_idx < len(headers)
                    else page_height
                )
                day_bounds = day_boundaries(header["days"], page_width=page.width)
                report["regions"].append({
                    "page": page_number,
                    "region": region_idx,
                    "top": round(header["top"], 1),
                    "days": [day for day, _ in header["days"]],
                })

                region_lines = [
                    line
                    for line in lines
                    if line["top"] > header["top"] + 1 and line["top"] < next_top - 1
                ]

                if grid and grid["room_labels"]:
                    region_bands = _word_bands(
                        region_lines, day_bounds, page_number, region_idx
                    )
                    region_bands = _remap_labels(region_bands, grid["room_labels"])
                else:
                    region_bands = _word_bands(
                        region_lines, day_bounds, page_number, region_idx
                    )

                for rb in region_bands:
                    report["rooms"].append({
                        "page": page_number,
                        "region": region_idx,
                        "room": rb.label,
                        "top": round((rb.top + rb.bottom) / 2, 1),
                    })
                if not region_bands:
                    report["warnings"].append({
                        "type": "missing_room_label",
                        "page": page_number,
                        "region": region_idx,
                    })

                region_cands: list[Candidate] = []
                for day, (left, right) in day_bounds.items():
                    day_lines = crop_lines(region_lines, left, right)
                    region_cands.extend(
                        make_candidates(page_number, region_idx, day, day_lines)
                    )
                grid = _slot_grid(
                    region_cands, words, day_bounds, header["top"] + 1, next_top - 1
                )
                region_bands = _refine_room_boundaries(region_cands, region_bands, grid)

                for day, (left, right) in day_bounds.items():
                    day_lines = crop_lines(region_lines, left, right)
                    day_cands = [
                        cand
                        for cand in region_cands
                        if cand.day == day
                    ]
                    assign_rooms(day_cands, region_bands)
                    candidates.extend(day_cands)

                for cand in region_cands:
                    _flag_boundary_adjacent(
                        cand, region_bands, page_number, region_idx, report
                    )
                    if _snap_to_grid(cand.top, grid) is None:
                        report["off_grid_cells"] += 1
                        report["warnings"].append({
                            "type": "off_grid_cell",
                            "page": page_number,
                            "region": region_idx,
                            "day": cand.day,
                            "top": round(cand.top, 1),
                            "lines": cand.lines,
                        })

    return candidates, report


# ---------------------------------------------------------------------------
# Camelot grid: extract row/column geometry
# ---------------------------------------------------------------------------


def _build_camelot_grids(pdf_path: str) -> dict[int, dict]:
    grids: dict[int, dict] = {}
    for flavor in ("lattice", "stream"):
        try:
            tables = list(camelot.read_pdf(pdf_path, pages="1-end", flavor=flavor))
        except Exception:
            tables = []
        for table in tables:
            page = table.page
            if page in grids and grids[page].get("flavor") == "lattice":
                continue
            grid = _grid_from_table(table)
            if grid:
                grids[page] = grid
    return grids


def _grid_from_table(table) -> dict | None:
    df = table.df
    header_row = find_header_row(df)
    header = [str(v).strip() for v in df.iloc[header_row].tolist()]

    if sum(1 for value in header if normalize_day(value)) < 2:
        return None

    cells = table.cells

    # Camelot emits room labels in reading order but fragmented across rows,
    # e.g. ["Department", "of", "Physics", "IAH", "CR-", "182"].  Segment the
    # column-0 fragments at each new label marker and rejoin the pieces with
    # spaces.  Only the label *string* is used here; candidate-to-room
    # assignment is driven by pdfplumber word bands.
    segments: list[list[str]] = []
    current: list[str] = []
    for r in range(header_row + 1, len(cells)):
        row_cells = cells[r]
        if not row_cells:
            continue
        col0 = row_cells[0]
        text = normalize_spacing(str(col0.text or "").replace("\n", " ")).strip()
        if not text or text.lower() == "nan":
            continue
        if current and _starts_new_label(text):
            segments.append(current)
            current = []
        current.append(text)
    if current:
        segments.append(current)

    room_labels = [
        normalize_spacing(" ".join(segment))
        for segment in segments
        if looks_like_room(normalize_spacing(" ".join(segment)))
    ]
    if not room_labels:
        return None
    return {"room_labels": room_labels, "flavor": getattr(table, "flavor", None)}


def _starts_new_label(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if re.match(r"^Department\b", t, re.IGNORECASE):
        return True
    if t.startswith("("):
        return False
    if re.match(r"^(?:CR-?|L-?)\s*[-\s]*\d+\b", t, re.IGNORECASE):
        return False
    return _label_complete(t) and len(t.split()) >= 2


def _label_complete(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if re.search(r"\b(?:CR-?|L-?|Hall-?)\s*[-\s]*\d+\b", t, re.IGNORECASE):
        return True
    if re.search(r"\b(?:Committee Room|Smart Lab|MPH Seminar Hall)\b", t, re.IGNORECASE):
        return True
    if re.search(r"\b(?:Online(?:\s+Hall\s*\d+)?|Jinnah Block Hall)\b", t, re.IGNORECASE):
        return True
    if re.search(r"\b(?:Hall|Room|Lab)\b\s*\)?\s*$", t, re.IGNORECASE):
        return True
    return False


# ---------------------------------------------------------------------------
# Word-position room band fallback
# ---------------------------------------------------------------------------


def _word_bands(
    lines: list[dict],
    day_bounds: dict[str, tuple[float, float]],
    page: int,
    region: int,
) -> list[RoomBand]:
    first_day_left = min(left for left, _ in day_bounds.values()) if day_bounds else 0
    left_lines: list[tuple[float, list[dict]]] = []
    for line in lines:
        words = [w for w in line["words"] if (w["x0"] + w["x1"]) / 2 < first_day_left]
        if words:
            left_lines.append((line["top"], words))

    blocks: list[list[dict]] = []
    for item in left_lines:
        if blocks and item[0] - blocks[-1][-1]["top"] <= 14:
            blocks[-1].extend(item[1])
        else:
            blocks.append(list(item[1]))

    centers: list[tuple[float, str]] = []
    for block in blocks:
        # pdfplumber may split one printed line into baseline-shifted word
        # rows (e.g. "Physics IAH"); cluster words by a loose top tolerance so
        # they sort left to right and reproduce the reading order.
        ordered = _cluster_order(block)
        text = normalize_spacing(" ".join(w["text"] for w in ordered))
        if looks_like_room(text):
            label = normalize_room_label(text)
            top_val = sum(w["top"] for w in block) / len(block)
            centers.append((top_val, label))

    if not centers:
        return []

    bands: list[RoomBand] = []
    for i, (top_val, label) in enumerate(centers):
        prev_mid = (centers[i - 1][0] + top_val) / 2 if i > 0 else 0
        next_mid = (top_val + centers[i + 1][0]) / 2 if i < len(centers) - 1 else 1e9
        bands.append(RoomBand(label, prev_mid, next_mid))
    return bands


def _cluster_order(block: list[dict]) -> list[dict]:
    """Order words in a room-label block as they are printed.

    pdfplumber reports near-baseline-shifted words as separate y values even
    though they belong to one printed line.  Cluster the words by a loose top
    tolerance, then sort by (cluster top, x) within each cluster.
    """
    tolerance = 2.5
    words = sorted(block, key=lambda w: w["top"])
    cluster_starts: list[float] = []
    cluster_ids: list[int] = []
    for w in words:
        if cluster_starts and w["top"] - cluster_starts[-1] <= tolerance:
            cluster_ids.append(cluster_ids[-1])
        else:
            cluster_starts.append(w["top"])
            cluster_ids.append(len(cluster_starts) - 1)
    return [
        words[i]
        for i in sorted(
            range(len(words)),
            key=lambda i: (cluster_ids[i], words[i]["x0"]),
        )
    ]


def _slot_grid(
    candidates: list[Candidate],
    words: list[dict],
    day_bounds: dict[str, tuple[float, float]],
    top0: float,
    top1: float,
) -> list[float]:
    """Recover the generator's row grid from content tops + \\uf1f8 fillers.

    The timetable generator emits one text row per grid slot.  Occupied slots
    carry the course text whose top marks the slot's top edge; empty slots
    carry a "\\uf1f8" placeholder drawn at a constant offset below the slot
    top.  Intersecting the two sources yields every slot top in the region,
    which is the grid the generator used but never draws as lines.
    """
    content = sorted({cand.top for cand in candidates})
    if not day_bounds:
        return _cluster_tops(content)
    xs = [x for (l, r) in day_bounds.values() for x in (l, r)]
    x0, x1 = min(xs), max(xs)
    fillers = sorted(
        w["top"]
        for w in words
        if w["text"] == "\uf1f8" and top0 < w["top"] < top1 and x0 <= (w["x0"] + w["x1"]) / 2 <= x1
    )
    if not fillers or not content:
        return _cluster_tops(content)
    deltas: list[float] = []
    for top in fillers:
        below = [c for c in content if c < top]
        if below and top - below[-1] <= 40:
            deltas.append(top - below[-1])
    if not deltas:
        return _cluster_tops(content)
    offset = sorted(deltas)[len(deltas) // 2]
    return _cluster_tops(content + [top - offset for top in fillers])


def _cluster_tops(tops: list[float], tolerance: float = GRID_CLUSTER_TOL) -> list[float]:
    """Merge near-identical slot-top measurements (e.g. per-column fillers)."""
    result: list[list[float]] = []
    for value in sorted(tops):
        if result and value - result[-1][-1] <= tolerance:
            result[-1].append(value)
        else:
            result.append([value])
    return [sum(group) / len(group) for group in result]


def _snap_to_grid(value: float, grid: list[float], tolerance: float = GRID_SNAP_TOL) -> float | None:
    """Snap a proposed seam to the grid; return None if it is off-grid."""
    nearest = min(grid, key=lambda g: abs(g - value))
    if abs(nearest - value) <= tolerance:
        return nearest
    return None


def _refine_room_boundaries(
    candidates: list[Candidate], bands: list[RoomBand], grid: list[float]
) -> list[RoomBand]:
    """Anchor ambiguous boundaries at the start of a room-number run.

    At the *start* of a consecutive room-number run (CR-164, CR-165, ...) the
    labels alone cannot position the first boundary: the run's first room can
    be nearly empty while its neighbouring cell rows straddle the seam.  When
    every candidate that falls inside the upper band hugs its bottom edge and
    is separated from the rows above by a real gap (MIN_ROOM_SEAM_GAP), the
    band otherwise has no content of its own -- re-anchor the seam just below
    those candidates so they belong to the lower room.

    The re-anchored seam must land exactly on the generator's row grid
    (._slot_grid): a "row" that is not a slot start is text inside a slot,
    not the beginning of a new room.
    """
    refined = list(bands)
    for i in range(len(refined) - 1):
        upper, lower = refined[i], refined[i + 1]
        upper_num, _ = _room_number(upper.label)
        lower_num, _ = _room_number(lower.label)
        if upper_num is None or lower_num != upper_num + 1:
            continue
        previous_num, _ = _room_number(refined[i - 1].label) if i > 0 else (None, "")
        if previous_num == upper_num - 1:
            continue
        in_band = [
            cand
            for cand in candidates
            if upper.top <= cand.top < upper.bottom
        ]
        if not in_band:
            continue
        span = upper.bottom - upper.top
        huggers = [
            cand for cand in in_band if cand.top - upper.top > 0.8 * span
        ]
        if not huggers:
            continue
        cluster_top = min(cand.top for cand in huggers)
        seam = _snap_to_grid(cluster_top, grid)
        if seam is None:
            continue
        # A room cannot start below its first occupied row: snapping to a
        # slot above the cluster's own top puts the seam inside the row's
        # text block.  Prefer the (snap-consistent) row top in that case.
        seam = min(seam, cluster_top)
        if any(cand.top >= seam and cand not in huggers for cand in in_band):
            continue
        # Only treat the cluster as starting a new room if it is separated
        # from the rows above by a real gap: a class that merely sits at the
        # bottom of its own band (e.g. the last session of the day) is not a
        # seam.  If the band has content above the cluster at all, its bottom
        # edge must leave at least MIN_ROOM_SEAM_GAP of clear space.
        above = [cand for cand in in_band if cand.top < seam]
        if above and seam - max(cand.bottom for cand in above) < MIN_ROOM_SEAM_GAP:
            continue
        if not (upper.top < seam < lower.bottom):
            continue
        refined[i] = RoomBand(upper.label, upper.top, seam)
        refined[i + 1] = RoomBand(lower.label, seam, lower.bottom)
    return refined


def _room_number(label: str) -> tuple[int | None, str]:
    match = re.search(r"\b(?:CR-?|L-?)\s*[-\s]*(\d+)\b", label, re.IGNORECASE)
    if not match:
        return None, label
    return int(match.group(1)), label


def _flag_boundary_adjacent(
    cand: Candidate, bands: list[RoomBand], page: int, region: int, report: dict
) -> None:
    """Warn when a candidate sits within a few points of a room-band seam.

    Borderless timetable pages have no ruled lines, so sessions whose text
    lands almost exactly on a room boundary cannot be resolved by geometry
    alone.  Surfacing these in the report turns "verify all N sessions" into
    "verify the handful that are structurally ambiguous."
    """
    if not cand.room:
        return
    band = next((rb for rb in bands if rb.label == cand.room), None)
    if band is None:
        return
    distances = [cand.top - band.top, band.bottom - cand.top]
    if band.bottom == float("inf") or band.bottom > 10**8:
        distances.pop()
    closest = min(distances)
    if closest <= 2.0:
        report["warnings"].append({
            "type": "boundary_adjacent",
            "page": page,
            "region": region,
            "day": cand.day,
            "room": cand.room,
            "session": " ".join(line for line in cand.lines if line.strip() != "\uf1f8"),
            "top": round(cand.top, 1),
            "distance_to_boundary": round(closest, 1),
        })


def _remap_labels(bands: list[RoomBand], camelot_labels: list[str]) -> list[RoomBand]:
    """Replace word-band labels with camelot's reading-order labels.

    Only applied when the counts agree and the two label token sets match, so
    camelot text is used solely to correct word order without losing tokens the
    word bands captured (e.g. a truncated camelot label never wins).
    """
    if len(camelot_labels) != len(bands):
        return bands
    remapped: list[RoomBand] = []
    for band, label in zip(bands, camelot_labels):
        if sorted(band.label.split()) == sorted(label.split()):
            remapped.append(RoomBand(label, band.top, band.bottom))
        else:
            remapped.append(band)
    return remapped


def assign_rooms(candidates: list[Candidate], bands: list[RoomBand]) -> None:
    for cand in candidates:
        best_dist = float("inf")
        for rb in bands:
            if rb.top <= cand.top < rb.bottom:
                cand.room = rb.label
                best_dist = -1
                break
            center = (rb.top + rb.bottom) / 2
            dist = abs(cand.top - center)
            if dist < best_dist:
                best_dist = dist
                cand.room = rb.label


# ---------------------------------------------------------------------------
# Word-position utilities
# ---------------------------------------------------------------------------


def make_lines(words: list[dict], tolerance: float = 1.5) -> list[dict]:
    groups: list[list[dict]] = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if groups and abs(groups[-1][0]["top"] - word["top"]) <= tolerance:
            groups[-1].append(word)
        else:
            groups.append([word])
    return [
        {
            "top": min(w["top"] for w in group),
            "bottom": max(w["bottom"] for w in group),
            "x0": min(w["x0"] for w in group),
            "x1": max(w["x1"] for w in group),
            "words": sorted(group, key=lambda w: w["x0"]),
        }
        for group in groups
    ]


def find_day_headers(lines: list[dict]) -> list[dict]:
    headers: list[dict] = []
    for line in lines:
        days = []
        for word in line["words"]:
            day = normalize_day(word["text"])
            if day:
                days.append((day, (word["x0"] + word["x1"]) / 2))
        if len(days) >= 2:
            headers.append({"top": line["top"], "days": days})
    selected: list[dict] = []
    for header in headers:
        if selected and header["top"] - selected[-1]["top"] < 25:
            if len(header["days"]) > len(selected[-1]["days"]):
                selected[-1] = header
        else:
            selected.append(header)
    return selected


def day_boundaries(
    days: list[tuple[str, float]], page_width: float
) -> dict[str, tuple[float, float]]:
    days = sorted(days, key=lambda item: item[1])
    result: dict[str, tuple[float, float]] = {}
    for index, (day, center) in enumerate(days):
        left = (
            max(0, center - (days[index + 1][1] - center) / 2)
            if index == 0
            else (days[index - 1][1] + center) / 2
        )
        right = (
            min(page_width, center + (center - days[index - 1][1]) / 2)
            if index == len(days) - 1
            else (center + days[index + 1][1]) / 2
        )
        result[day] = (left, right)
    return result


def crop_lines(
    lines: list[dict], left: float, right: float
) -> list[tuple[float, str]]:
    result = []
    for line in lines:
        words = [w for w in line["words"] if left <= (w["x0"] + w["x1"]) / 2 < right]
        if words:
            result.append((line["top"], " ".join(w["text"] for w in words)))
    return result


def make_candidates(
    page: int, region: int, day: str, lines: list[tuple[float, str]]
) -> list[Candidate]:
    result: list[Candidate] = []
    pending: list[str] = []
    pending_bottom = 0.0
    top = 0.0
    previous_top: float | None = None
    for line_top, text in lines:
        text = normalize_spacing(text)
        if not text or text == "\uf1f8":
            continue
        if previous_top is not None and line_top - previous_top > ROW_GAP_THRESHOLD:
            pending = []
        if not pending:
            top = line_top
        pending.append(text)
        pending_bottom = line_top
        previous_top = line_top
        if TIME_RE.search(text):
            result.append(Candidate(page, region, day, top, pending_bottom, None, list(pending)))
            pending = []
            pending_bottom = 0.0
            previous_top = None
    return result


# ---------------------------------------------------------------------------
# Header detection (for camelot grid)
# ---------------------------------------------------------------------------


def find_header_row(df: pd.DataFrame) -> int:
    best_row = 0
    best_score = 0
    max_rows = min(len(df), 10)
    for r in range(max_rows):
        row = [str(v).strip() for v in df.iloc[r].tolist()]
        score = sum(1 for v in row if normalize_day(v))
        if score > best_score:
            best_score = score
            best_row = r
    return best_row


# ---------------------------------------------------------------------------
# Reference program collection
# ---------------------------------------------------------------------------


def collect_program_references(
    pdf_path: str, candidates: Iterable[Candidate]
) -> list[str]:
    references: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        value = normalize_spacing(value)
        if value and looks_like_program_line(value) and value not in seen:
            seen.add(value)
            references.append(value)

    try:
        with pdfplumber.open(pdf_path) as pdf:
            if pdf.pages:
                text = pdf.pages[0].extract_text() or ""
                for line in text.splitlines():
                    line = line.strip()
                    if line and SESSION_RE.search(line) and SEMESTER_RE.search(line):
                        add(line)
    except Exception:
        pass

    for c in candidates:
        for line in c.lines:
            add(line.strip())
    return references


# ---------------------------------------------------------------------------
# Room / label helpers
# ---------------------------------------------------------------------------


def looks_like_room(value: str) -> bool:
    text = value.lower()
    if re.match(r"^room\s*/\s*lab\b", text):
        return False
    return bool(ROOM_RE.search(text))


def normalize_room_label(value: str) -> str:
    value = normalize_spacing(value)
    department = re.search(
        r"\bDepartment of [A-Za-z ]+?(?=\s+(?:CR-|L-|Lab|Room|Hall)|\s+\d+$|$)",
        value,
    )
    if not department or department.start() == 0:
        return value
    prefix = value[: department.start()].strip()
    suffix = value[department.end() :].strip()
    return normalize_spacing(f"{department.group(0)} {prefix} {suffix}")


def normalize_day(value: str) -> str | None:
    return next(
        (day for day in DAY_NAMES if value.strip().lower().startswith(day.lower())),
        None,
    )


def normalize_spacing(value: str) -> str:
    return " ".join(value.split())


# ---------------------------------------------------------------------------
# Session parsing
# ---------------------------------------------------------------------------


def parse_cell(
    cell_value: str,
    reference_programs: Iterable[str],
    *,
    resolve_truncated: bool,
    keep_truncated: bool,
) -> list[ParsedSession]:
    lines = [
        line.strip()
        for line in str(cell_value or "").split("\n")
        if line.strip()
        and line.strip() != "\uf1f8"
        and line.strip().lower() != "swap"
        and not line.strip().lower().startswith("was:")
        and "delete" not in line.strip().lower()
    ]
    sessions: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        current.append(line)
        if TIME_RE.search(line):
            sessions.append(current)
            current = []
    return [
        parse_session(
            item,
            reference_programs,
            resolve_truncated=resolve_truncated,
            keep_truncated=keep_truncated,
        )
        for item in sessions
    ]


def parse_session(
    raw_lines: list[str],
    reference_programs: Iterable[str],
    *,
    resolve_truncated: bool,
    keep_truncated: bool,
) -> ParsedSession:
    lines = [line.strip() for line in raw_lines if line.strip()]
    teacher_index = next(
        (i for i in range(len(lines) - 1, -1, -1) if TIME_RE.search(lines[i])),
        None,
    )
    teacher_line = lines.pop(teacher_index) if teacher_index is not None else None
    practical = any("practical" in line.lower() for line in lines)
    lines = [line for line in lines if line.lower() != "practical"]
    combined = lines.pop(0) if lines and is_combined_header(lines[0]) else None
    program_index = next(
        (i for i, line in enumerate(lines) if looks_like_program_line(line)), None
    )
    program_line = lines.pop(program_index) if program_index is not None else None
    course_line = next((line for line in lines if "#" in line), lines[0] if lines else None)
    course_title, course_code = split_course_line(course_line)
    raw_program_line = program_line
    program_truncated = has_ellipsis(raw_program_line)
    if resolve_truncated and raw_program_line and program_truncated and not keep_truncated:
        program_line = resolve_program_line(raw_program_line, reference_programs)
    degree, program, section, session, semester = parse_program_fields(program_line)
    program_code = get_program_code(degree, program)
    if program_code and program:
        program = PROGRAM_NAMES.get(normalize_spacing(program).lower(), program)
    match = TIME_RE.search(teacher_line or "")
    teacher_name = (teacher_line or "").split("(")[0].strip() or None
    return ParsedSession(
        combined,
        course_title,
        course_code,
        has_ellipsis(course_title),
        program_line,
        program_truncated,
        degree,
        program,
        program_code,
        section,
        session,
        semester,
        teacher_name,
        has_ellipsis(teacher_name),
        match.group(1) if match else None,
        match.group(2) if match else None,
        practical,
        raw_lines,
    )


def split_course_line(value: str | None) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    if "#" not in value:
        return value.strip(), None
    title, code = value.rsplit("#", 1)
    return title.strip() or None, code.strip() or None


def has_ellipsis(value: str | None) -> bool:
    return bool(value and ("\u2026" in value or value.endswith("...")))


def resolve_program_line(program_line: str, references: Iterable[str]) -> str:
    prefix = program_line.replace("\u2026", "").strip()
    session = SESSION_RE.search(program_line)
    semester = SEMESTER_RE.search(program_line)
    for candidate in references:
        if prefix and candidate.startswith(prefix):
            return candidate
        if (
            session
            and session.group(0) in candidate
            and semester
            and semester.group(1) in candidate
        ):
            return candidate
    return program_line


def parse_program_fields(
    value: str | None,
) -> tuple[str | None, str | None, str | None, str | None, int | None]:
    if not value:
        return None, None, None, None, None
    cleaned = normalize_spacing(value.replace("(", " ( ").replace(")", " ) "))
    degree_match = DEGREE_RE.match(cleaned)
    if not degree_match:
        return None, None, None, None, None
    degree = degree_match.group(1)
    remainder = cleaned[degree_match.end() :]
    section_match = SECTION_RE.search(remainder)
    program = remainder[: section_match.start()].strip() if section_match else None
    section = normalize_spacing(section_match.group(0)) if section_match else None
    session_match = SESSION_RE.search(cleaned)
    semester_match = SEMESTER_RE.search(cleaned)
    return (
        degree,
        program or None,
        section,
        session_match.group(0).replace(" ", "") if session_match else None,
        int(semester_match.group(1)) if semester_match else None,
    )


def looks_like_program_line(value: str) -> bool:
    return bool(DEGREE_RE.match(value.strip()) and SESSION_RE.search(value))


def get_program_code(degree: str | None, program: str | None) -> str | None:
    return (
        PROGRAM_CODES.get(normalize_spacing(program).lower()) if degree and program else None
    )


def is_combined_header(value: str) -> bool:
    text = value.strip().lower()
    return text.startswith("combined class") or bool(
        re.match(r"^combined\s*\(\d+\)", text)
    )


def infer_missing_semesters(timetable: dict) -> None:
    known: dict[tuple[str, str, str, str], set[int]] = defaultdict(set)
    for rooms in timetable.values():
        for sessions in rooms.values():
            for session in sessions:
                key = semester_key(session)
                if key and session["semester"] is not None:
                    known[key].add(session["semester"])
    for rooms in timetable.values():
        for sessions in rooms.values():
            for session in sessions:
                key = semester_key(session)
                if key and session["semester"] is None and len(known[key]) == 1:
                    session["semester"] = next(iter(known[key]))


def semester_key(session: dict) -> tuple[str, str, str, str] | None:
    values = (
        session.get("degree"),
        session.get("program"),
        session.get("section"),
        session.get("session"),
    )
    return (
        tuple(normalize_spacing(str(v)) for v in values) if all(values) else None
    )
