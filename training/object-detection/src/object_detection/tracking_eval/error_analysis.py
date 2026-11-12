"""Diagnostic framewise matching, separate from TrackEval CLEAR/HOTA assignments.

One-to-one matching maximizes eligible match count, then total IoU. Species are
compared AFTER matching. Candidate labels are heuristics, not adjudicated causes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from .count_metrics import CountSettings, count_track_events, load_class_names, load_gt_tracks
from .eval_common import (csv_rows, predictions_by_video, select_sequences,
                          write_csv, write_json)
from .mot_format import CanonicalGtRow, _rotated_aabb_zero_based

ERROR_COLUMNS = ["split", "site", "video_stem", "frame_idx", "source", "track_id",
                 "class_id", "class_name", "confidence", "category", "max_iou",
                 "matched_gt_track_id", "matched_gt_class_id", "matched_iou",
                 "x_px", "y_px", "width_px", "height_px", "episode", "counted_segment"]
RANK_COLUMNS = ["video_stem", "site", "gt_count", "pred_count", "signed_error",
                "group_excess", "group_absolute_error"]
EVENT_COLUMNS = ["video_stem", "source", "track_id", "segment", "class_id",
                 "class_name", "direction", "start_frame", "end_frame"]
METHOD = "diagnostic class-agnostic framewise max-cardinality then max-IoU assignment; NOT TrackEval CLEAR/HOTA"


def bbox(row, width, height, ground_truth=False):
    """Return clipped zero-based XYXY, using the canonical MOT GT geometry."""
    if ground_truth:
        x, y, w, h = _rotated_aabb_zero_based(CanonicalGtRow(
            str(row.get("video_stem", "")), int(row["frame_idx"])+1,
            int(row["track_id"]), float(row["x_px"]), float(row["y_px"]),
            float(row["width_px"]), float(row["height_px"]), float(row.get("rotation_deg", 0))))
    else:
        x, y, w, h = [float(row[k]) for k in ("x_px", "y_px", "width_px", "height_px")]
    result = (max(0., x), max(0., y), min(float(width), x+w), min(float(height), y+h))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"Box outside frame: {row}")
    return result


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=float)
    a, b = np.asarray(a), np.asarray(b)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.maximum(0, hi-lo), axis=2)
    areas_a = np.prod(a[:, 2:]-a[:, :2], axis=1)
    areas_b = np.prod(b[:, 2:]-b[:, :2], axis=1)
    return intersection / (areas_a[:, None]+areas_b[None, :]-intersection)


def classify_frame(pred, gt, width, height, threshold=.5, background_iou=.1):
    """Return (pred index/category/GT index/max IoU/matched IoU), unmatched GT."""
    if not 0 <= background_iou < threshold <= 1:
        raise ValueError("Require 0 <= background_iou < match_iou <= 1")
    overlaps = iou_matrix([bbox(r, width, height) for r in pred],
                          [bbox(r, width, height, True) for r in gt])
    matches = {}
    if pred and gt:
        valid = overlaps >= threshold
        # Bonus exceeds any possible sum of IoUs, prioritizing match cardinality.
        score = valid * (min(len(pred), len(gt))+1+overlaps)
        pi, gi = linear_sum_assignment(-score)
        matches = {int(p): int(g) for p, g in zip(pi, gi) if valid[p, g]}
    rows = []
    for p, row in enumerate(pred):
        best = float(overlaps[p].max()) if gt else 0.
        g = matches.get(p)
        if g is not None:
            category = "matched" if int(row["class_id"]) == int(gt[g]["class_id"]) else "species_confusion"
        elif best >= threshold:
            category = "duplicate_candidate"
        elif best >= background_iou and best > 0:
            category = "localization_candidate"
        else:
            category = "background_candidate"
        rows.append((p, category, g, best, float(overlaps[p, g]) if g is not None else None))
    return rows, [g for g in range(len(gt)) if g not in set(matches.values())]


def by_frame(rows):
    result = defaultdict(list)
    for row in rows:
        result[int(row["frame_idx"])].append(row)
    for frame in result.values():
        frame.sort(key=lambda r: int(r["track_id"]))
    return result


def load_inputs(args):
    selected, ledger = select_sequences(sequence_csv=args.sequences_csv,
        inference_status_csv=args.inference_status_csv, split=args.split,
        scope=args.annotation_scope, coverage_csv=args.coverage_csv)
    if not selected:
        raise ValueError("No eligible sequences")
    pred = predictions_by_video(args.predictions_parquet, split=args.split,
        selected=selected, inference_status_csv=args.inference_status_csv)
    gt = load_gt_tracks(args.gt_csv, selected, args.split)
    names = load_class_names(args.data_yaml)
    for source in (pred, gt):
        for rows in source.values():
            for r in rows:
                if int(r["class_id"]) not in names:
                    raise ValueError(f"Unknown species ID: {r['class_id']}")
    return selected, ledger, pred, gt, names


def analyze(args, out):
    if not 0 <= args.background_iou < args.match_iou <= 1 or args.episode_gap < 0:
        raise ValueError("Invalid IoU thresholds or episode gap")
    selected, ledger, preds, ground, names = load_inputs(args)
    count_summary = json.loads(args.count_summary.read_text())
    if count_summary["split"] != args.split or count_summary["annotation_scope"] != args.annotation_scope:
        raise ValueError("Count summary split/coverage differs from diagnostic selection")
    settings = CountSettings(**count_summary["settings"])
    settings.validate()
    supplied = csv_rows(args.count_events, set(EVENT_COLUMNS)-{"class_name"})
    # Recompute and verify events: prevents stale count files silently decorating new predictions.
    events = []
    ranking = []
    errors = []
    counts = Counter()
    category_groups = Counter()
    episode_state = {}
    for stem, seq in sorted(selected.items()):
        w, h = int(seq["width"]), int(seq["height"])
        per_source = {}
        for source, rows in (("gt", ground.get(stem, [])), ("pred", preds.get(stem, []))):
            ev = count_track_events(rows, frame_width=w, frame_height=h,
                                    settings=settings, ground_truth=source == "gt")
            per_source[source] = ev
            events.extend(dict(video_stem=stem, source=source,
                class_name=names[e["class_id"]], **e) for e in ev)
        grouped = {s: Counter((e["class_id"], e["direction"]) for e in ev)
                   for s, ev in per_source.items()}
        keys = grouped["gt"].keys() | grouped["pred"].keys()
        differences = [grouped["pred"][k]-grouped["gt"][k] for k in keys]
        ranking.append(dict(video_stem=stem, site=seq.get("site", ""),
            gt_count=len(per_source["gt"]), pred_count=len(per_source["pred"]),
            signed_error=len(per_source["pred"])-len(per_source["gt"]),
            group_excess=sum(max(0, d) for d in differences),
            group_absolute_error=sum(abs(d) for d in differences)))
        event_ranges = defaultdict(list)
        for source, ev in per_source.items():
            for e in ev:
                event_ranges[source, e["track_id"]].append(e)
        pf, gf = by_frame(preds.get(stem, [])), by_frame(ground.get(stem, []))
        for f in sorted(pf.keys() | gf.keys()):
            pr, gr = pf[f], gf[f]
            classified, missed = classify_frame(pr, gr, w, h, args.match_iou, args.background_iou)
            counts.update({"pred_boxes": len(pr), "gt_boxes": len(gr), "missed_gt": len(missed)})
            records = []
            for p, category, g, max_iou, match_iou in classified:
                counts[category] += 1
                if category != "matched":
                    records.append(("pred", pr[p], category, max_iou, gr[g] if g is not None else None, match_iou))
            for g in missed:
                overlaps = iou_matrix([bbox(gr[g], w, h, True)], [bbox(r, w, h) for r in pr])
                best = float(overlaps.max()) if pr else 0.
                records.append(("gt", gr[g], "missed_gt", best, None, None))
            for source, row, category, max_iou, match, match_iou in records:
                key = stem, source, int(row["track_id"]), category
                last, episode = episode_state.get(key, (-10**12, 0))
                if f-last-1 > args.episode_gap:
                    episode += 1
                episode_state[key] = f, episode
                category_groups[seq.get("site", ""), int(row["class_id"]), category] += 1
                counted = [e["segment"] for e in event_ranges[source, int(row["track_id"])]
                           if e["start_frame"] <= f <= e["end_frame"]]
                errors.append(dict(split=args.split, site=seq.get("site", ""), video_stem=stem,
                    frame_idx=f, source=source, track_id=int(row["track_id"]), class_id=int(row["class_id"]),
                    class_name=names[int(row["class_id"])], confidence=row.get("confidence", ""),
                    category=category, max_iou=max_iou,
                    matched_gt_track_id=match["track_id"] if match else "",
                    matched_gt_class_id=match["class_id"] if match else "", matched_iou=match_iou,
                    **{k: row[k] for k in ("x_px", "y_px", "width_px", "height_px")},
                    episode=episode, counted_segment=";".join(map(str, counted))))
    def signature(rows):
        return Counter(tuple(str(r[k]) for k in EVENT_COLUMNS if k != "class_name") for r in rows)
    if signature(events) != signature(supplied):
        raise ValueError("Count events disagree with canonical predictions/GT/settings; rerun evaluate_fish_counts")
    if sum(r["pred_count"] for r in ranking) != count_summary["pred_events"] or sum(r["gt_count"] for r in ranking) != count_summary["gt_events"]:
        raise ValueError("Count summary totals disagree with recomputed events")
    write_csv(out / "errors.csv", errors, ERROR_COLUMNS)
    write_csv(out / "count_events.csv", events, EVENT_COLUMNS)
    write_csv(out / "count_ranking.csv", sorted(ranking, key=lambda r: (-r["signed_error"], -r["group_excess"], r["video_stem"])), RANK_COLUMNS)
    write_csv(out / "coverage.csv", ledger, ["split", "video_stem", "site", "n_gt_rows", "status", "reason", "annotation_verified"])
    write_csv(out / "error_totals.csv", [dict(site=s, class_id=c, class_name=names[c], category=k, boxes=n)
        for (s, c, k), n in sorted(category_groups.items())], ["site", "class_id", "class_name", "category", "boxes"])
    write_json(out / "summary.json", dict(split=args.split, annotation_scope=args.annotation_scope,
        method=METHOD, match_iou=args.match_iou, background_iou=args.background_iou,
        episode_gap=args.episode_gap, sequences=len(selected), counts=dict(counts),
        count_settings=vars(settings), count_summary=count_summary))


def common_arguments(p):
    for key in ("gt-csv", "sequences-csv", "inference-status-csv", "predictions-parquet", "data-yaml", "coverage-csv"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--annotation-scope", choices=["verified", "observed"], default="verified")
    p.add_argument("--output-dir", type=Path, required=True)


def atomic_directory(destination, callback):
    """Build separately; retain previous report on failure. Only replace owned output dirs."""
    destination = destination.resolve()
    if destination.exists() and not (destination / ".salmon-error-report").is_file():
        raise ValueError(f"Refusing to replace non-report directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".error-report-", dir=destination.parent) as tmp:
        out = Path(tmp) / "result"
        out.mkdir()
        callback(out)
        (out / ".salmon-error-report").write_text("1\n")
        if destination.exists():
            backup = Path(tmp) / "previous"
            destination.rename(backup)
            try:
                out.rename(destination)
            except BaseException:
                backup.rename(destination)
                raise
        else:
            out.rename(destination)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    common_arguments(p)
    p.add_argument("--count-events", type=Path, required=True)
    p.add_argument("--count-summary", type=Path, required=True)
    p.add_argument("--match-iou", type=float, default=.5)
    p.add_argument("--background-iou", type=float, default=.1)
    p.add_argument("--episode-gap", type=int, default=10)
    args = p.parse_args(argv)
    atomic_directory(args.output_dir, lambda out: analyze(args, out))
    print(f"Diagnostic manifest: {args.output_dir / 'errors.csv'}")


if __name__ == "__main__":
    main()
