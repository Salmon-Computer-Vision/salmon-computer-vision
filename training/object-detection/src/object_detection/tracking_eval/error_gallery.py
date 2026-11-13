"""CPU error contact sheets, crossing storyboards and H.264 annotated videos.

Sequential decoding uses the same frame indexing as inference. No YOLO rerun.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import hashlib
import html
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .count_metrics import CountSettings, _center, count_track_events
from .error_analysis import atomic_directory, bbox, by_frame, common_arguments, load_inputs
from .eval_common import csv_rows, write_csv, write_json

COLORS = {"matched": (70, 180, 255), "species_confusion": (235, 100, 235),
          "duplicate_candidate": (255, 165, 60), "localization_candidate": (255, 225, 60),
          "background_candidate": (255, 75, 75), "missed_gt": (255, 75, 75)}
GREEN = (80, 235, 120)


@lru_cache(maxsize=16)
def font(size=16):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def text(draw, xy, value, fill="white", size=16):
    draw.text(xy, str(value), font=font(size), fill=fill, stroke_width=1, stroke_fill="black")


def sample_errors(errors, per_species, max_per_video, seed):
    """One frame per track/category/episode; round-robin site/category/confidence bins.

    Random and highest-confidence galleries are distinct views (may share samples).
    Balanced samples are for inspection, not prevalence estimation.
    """
    episodes = defaultdict(list)
    for r in errors:
        if r["source"] == "pred":
            key = (r["video_stem"], r["track_id"], r["category"], r["episode"])
            episodes[key].append(r)
    rng = random.Random(seed)
    representatives = defaultdict(list)
    high = defaultdict(list)
    for key in sorted(episodes):
        rows = sorted(episodes[key], key=lambda r: int(r["frame_idx"]))
        r = rng.choice(rows)
        representatives[int(r["class_id"])].append(r)
        high[int(r["class_id"])].append(max(rows, key=lambda r: float(r["confidence"])))
    result = []
    for mode, groups in (("random", representatives), ("high_confidence", high)):
        for cls, rows in sorted(groups.items()):
            if mode == "random":
                buckets = defaultdict(list)
                for r in rows:
                    buckets[r["site"], r["category"], min(3, int(float(r["confidence"])*4))].append(r)
                for bucket in buckets.values():
                    rng.shuffle(bucket)
                keys = sorted(buckets)
                rng.shuffle(keys)
                ordered = []
                while any(buckets.values()):
                    for key in keys:
                        if buckets[key]:
                            ordered.append(buckets[key].pop())
            else:
                ordered = sorted(rows, key=lambda r: (-float(r["confidence"]), r["video_stem"], int(r["frame_idx"])))
            used, chosen = Counter(), 0
            for r in ordered:
                if used[r["video_stem"]] >= max_per_video:
                    continue
                result.append(dict(r, sampling_mode=mode))
                chosen += 1
                used[r["video_stem"]] += 1
                if chosen >= per_species:
                    break
    return result


def select_videos(ranking, top_total, top_groups):
    chosen = {}
    for metric, limit in (("signed_error", top_total), ("group_excess", top_groups)):
        rows = sorted(ranking, key=lambda r: (-int(r[metric]), -int(r["signed_error"]), r["video_stem"]))
        for r in [r for r in rows if int(r[metric]) > 0][:limit]:
            chosen.setdefault(r["video_stem"], dict(r, reasons=[]))["reasons"].append(metric)
    return chosen


def event_frames(event, rows, width, height, settings, ground_truth=False):
    """First, actual adjacent crossing evidence (if any), and last eligible frames."""
    points = []
    for r in rows:
        f = int(r["frame_idx"])
        if int(r["track_id"]) != int(event["track_id"]) or not int(event["start_frame"]) <= f <= int(event["end_frame"]):
            continue
        x, y = _center(r, ground_truth=ground_truth)
        if not settings.drop_bounding_boxes or y <= int(height*settings.bound_line_ratio):
            points.append((f, x))
    points.sort()
    if not points:
        return []
    frames = [points[0][0], points[-1][0]]
    boundary = width/2
    for a, b in zip(points, points[1:]):
        crosses = a[1] < boundary <= b[1] if event["direction"] == "r" else a[1] > boundary >= b[1]
        if crosses:
            frames.extend([a[0], b[0]])
            break
    return sorted(set(frames))


def gt_return_candidates(rows, width, height, settings, names):
    """Find non-counted GT segments with opposite-side observations and a return.

    Use the counting code's gap segmentation and ROI, and exclude emitted events.
    Strict opposite-side evidence is required; touching the line is not a crossing.
    Crossing times are brackets between observations, not interpolated timestamps.
    """
    settings.validate()
    counted = {(e["track_id"], e["segment"]) for e in count_track_events(
        rows, frame_width=width, frame_height=height, settings=settings, ground_truth=True)}
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["track_id"])].append(row)
    result = []
    boundary = width/2
    for tid, track in sorted(groups.items()):
        segments = [[]]
        for row in sorted(track, key=lambda r: int(r["frame_idx"])):
            if segments[-1] and int(row["frame_idx"])-int(segments[-1][-1]["frame_idx"])-1 > settings.tracking_thresh:
                segments.append([])
            segments[-1].append(row)
        for part, segment in enumerate(segments):
            if (tid, part) in counted:
                continue
            points = []
            votes = Counter()
            for row in segment:
                x, y = _center(row, ground_truth=True)
                if not settings.drop_bounding_boxes or y <= int(height*settings.bound_line_ratio):
                    points.append((int(row["frame_idx"]), x))
                if settings.vote_method != "ignore_thin" or float(row["width_px"]) > float(row["height_px"]):
                    votes[int(row["class_id"])] += 1
            if len(points) < 3 or not votes:
                continue
            def side(x):
                return -1 if x < boundary else (1 if x > boundary else 0)
            start_side = side(points[0][1])
            if not start_side or side(points[-1][1]) != start_side:
                continue
            crossings = []
            previous = points[0]
            for point in points[1:]:
                current_side = side(point[1])
                if not current_side:  # line touches carry no opposite-side evidence
                    continue
                if current_side != side(previous[1]):
                    crossings.append(dict(before_frame=previous[0], after_frame=point[0],
                                          direction="r" if current_side == 1 else "l"))
                previous = point
            if len(crossings) < 2:
                continue
            cls = max(votes, key=votes.get)
            # Bound the contact sheet to six frames; retain ALL crossings in JSON.
            frames = {points[0][0], points[-1][0]}
            for c in crossings[:2]:
                frames.update((c["before_frame"], c["after_frame"]))
            result.append(dict(source="gt", kind="gt_return", track_id=tid, segment=part,
                class_id=cls, class_name=names[cls], direction="r_then_l" if start_side == -1 else "l_then_r",
                start_frame=points[0][0], end_frame=points[-1][0], frames=sorted(frames),
                crossings=crossings, crossing_count=len(crossings),
                crossings_shown=min(2, len(crossings)), counted=False, net_contribution=0))
    return sorted(result, key=lambda e: (e["start_frame"], e["track_id"], e["segment"]))


def annotated(image, pred, gt, errors, width, height, names, settings, trails=None, event_lookup=None, frame_idx=0, labels=True):
    im = image.copy()
    draw = ImageDraw.Draw(im)
    draw.line((width/2, 0, width/2, height), fill="white", width=2)
    if settings.drop_bounding_boxes:
        y = int(height*settings.bound_line_ratio)
        draw.line((0, y, width, y), fill=(120, 180, 255), width=2)
    occupied_labels = []
    for source, rows in (("gt", gt), ("pred", pred)):
        for row in rows:
            tid = int(row["track_id"])
            category = errors.get((source, tid), "matched")
            color = GREEN if source == "gt" else COLORS[category]
            x1, y1, x2, y2 = bbox(row, width, height, source == "gt")
            draw.rectangle((x1, y1, x2, y2), outline=color, width=3 if source == "pred" else 2)
            label = f"{source.upper()} {tid} {names[int(row['class_id'])]}"
            if source == "pred":
                short_category = {"matched": "OK", "species_confusion": "SPECIES", "duplicate_candidate": "DUP?",
                                  "localization_candidate": "LOC?", "background_candidate": "BG?"}[category]
                label += f" {float(row['confidence']):.2f} {short_category}"
            if source == "gt" and category == "missed_gt":
                label += " MISSED"
            if event_lookup:
                for event in event_lookup.get((source, tid), []):
                    if int(event["start_frame"]) <= frame_idx <= int(event["end_frame"]):
                        label += f" | count seg {event['segment']} {event['direction']} {event['class_name']}"
            if labels:
                # Stack nearby labels so duplicate/GT boxes remain readable.
                bounds = draw.textbbox((0, 0), label, font=font(14))
                tw = min(width-4, bounds[2]-bounds[0]+6)
                tx = max(2, min(x1, width-tw-2))
                ty = max(2, y1-22)
                for _ in range(len(occupied_labels)+1):
                    rect = (tx, ty, tx+tw, ty+20)
                    if not any(rect[0] < b[2] and rect[2] > b[0] and rect[1] < b[3] and rect[3] > b[1] for b in occupied_labels):
                        break
                    ty = ty-22 if ty >= 24 else min(height-22, y2+22*(_+1))
                occupied_labels.append((tx, ty, tx+tw, ty+20))
                draw.rectangle(occupied_labels[-1], fill=(15,20,25))
                text(draw, (tx+2, ty), label, color, 14)
            if trails is not None:
                points = trails.get((source, tid), [])
                if len(points) > 1:
                    draw.line(list(points), fill=color, width=2)
    return im


def fit(im, size):
    return ImageOps.pad(im, size, color=(20, 23, 29))


def grid(tiles, labels, output, columns=5, tile_size=(480, 350)):
    rows = max(1, math.ceil(len(tiles)/columns))
    sheet = Image.new("RGB", (tile_size[0]*columns, tile_size[1]*rows), (20, 23, 29))
    draw = ImageDraw.Draw(sheet)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        x, y = (i % columns)*tile_size[0], (i // columns)*tile_size[1]
        sheet.paste(fit(tile, (tile_size[0], tile_size[1]-90)), (x, y))
        for j, line in enumerate(label.splitlines()[:5]):
            text(draw, (x+6, y+tile_size[1]-88+j*17), line, size=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


class VideoWriter:
    """Stream frames to FFmpeg. Keep diagnostics in a file to avoid pipe deadlock."""
    def __init__(self, path, fps, size):
        self.path = path
        self.size = size
        self.log = (path.with_suffix(".ffmpeg.log")).open("wb")
        self.proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
            "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)

    def write(self, image):
        try:
            self.proc.stdin.write(image.resize(self.size).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError("FFmpeg failed; verify ffmpeg has the libx264 encoder") from exc

    def close(self, abort=False):
        try:
            if not self.proc.stdin.closed:
                try:
                    self.proc.stdin.close()
                except BrokenPipeError:
                    pass
            if abort:
                self.proc.kill()
            code = self.proc.wait()
        finally:
            self.log.close()
        if code and not abort:
            raise RuntimeError(f"FFmpeg failed: {self.path.with_suffix('.ffmpeg.log').read_text()}")


def render(args, out):
    for value in (args.samples_per_species, args.max_per_video, args.columns, args.max_events_per_video,
                  args.video_max_width, args.trail_frames, args.max_return_tracks_per_video):
        if value <= 0:
            raise ValueError("Sample, layout, event and trail limits must be positive")
    if args.video_max_width < 160 or min(args.top_total_videos, args.top_group_videos, args.top_return_videos) < 0 or not 0 <= args.crop_padding <= 2:
        raise ValueError("Invalid video limits or crop padding")
    selected, ledger, preds, ground, names = load_inputs(args)
    summary = json.loads((args.analysis_dir / "summary.json").read_text())
    if summary["split"] != args.split or summary["annotation_scope"] != args.annotation_scope:
        raise ValueError("Analysis split/coverage mismatch")
    expected = {r["video_stem"] for r in csv_rows(args.analysis_dir / "coverage.csv", {"status", "video_stem"}) if r["status"] == "included"}
    if expected != set(selected):
        raise ValueError("Analysis selection differs from rendering inputs; rerun analysis")
    settings = CountSettings(**summary["count_settings"])
    errors = csv_rows(args.analysis_dir / "errors.csv", {"video_stem", "category", "source", "episode"})
    samples = sample_errors(errors, args.samples_per_species, args.max_per_video, args.seed)
    ranking = csv_rows(args.analysis_dir / "count_ranking.csv", {"video_stem", "signed_error", "group_excess"})
    videos = select_videos(ranking, args.top_total_videos, args.top_group_videos)
    events = csv_rows(args.analysis_dir / "count_events.csv", {"video_stem", "source", "track_id", "start_frame", "end_frame"})
    by_video_events = defaultdict(list)
    for e in events:
        by_video_events[e["video_stem"]].append(e)
    return_candidates = []
    returns_by_video = defaultdict(list)
    for stem, seq in selected.items():
        for candidate in gt_return_candidates(ground.get(stem, []), int(seq["width"]),
                                              int(seq["height"]), settings, names):
            candidate = dict(video_stem=stem, **candidate)
            return_candidates.append(candidate)
            returns_by_video[stem].append(candidate)
    # Add return-only sequences even when no total-count overcount ranked them.
    return_rank = sorted(returns_by_video, key=lambda stem: (-len(returns_by_video[stem]), stem))
    ranking_by_stem = {r["video_stem"]: r for r in ranking}
    for stem in return_rank[:args.top_return_videos]:
        videos.setdefault(stem, dict(ranking_by_stem[stem], reasons=[]))["reasons"].append("gt_cross_and_return")
    snapshot_requests = defaultdict(lambda: defaultdict(list))
    storyboards = []
    for stem in videos:
        seq = selected[stem]
        for source in ("gt", "pred"):
            # Separate source limits: prediction volume must never crowd out GT.
            eligible = [e for e in by_video_events[stem] if e["source"] == source]
            gt_groups = Counter((e["class_id"], e["direction"]) for e in by_video_events[stem] if e["source"] == "gt")
            pr_groups = Counter((e["class_id"], e["direction"]) for e in by_video_events[stem] if e["source"] == "pred")
            def event_order(e):
                return int(e["start_frame"]), int(e["end_frame"]), int(e["track_id"]), int(e["segment"])
            # Preserve prediction prioritization, then present each chosen source chronologically.
            eligible.sort(key=lambda e: ((-(pr_groups[e["class_id"], e["direction"]]-gt_groups[e["class_id"], e["direction"]]))
                                        if source == "pred" else 0, *event_order(e)))
            chosen = sorted(eligible[:args.max_events_per_video], key=event_order)
            videos[stem][source+"_storyboards_total"] = len(eligible)
            videos[stem][source+"_storyboards_shown"] = len(chosen)
            source_rows = ground.get(stem, []) if source == "gt" else preds.get(stem, [])
            for e in chosen:
                frames = event_frames(e, source_rows, int(seq["width"]), int(seq["height"]),
                                      settings, ground_truth=source == "gt")
                if not frames:
                    raise ValueError(f"No eligible frames for {source} count event: {stem} ID {e['track_id']}")
                key = f"{source}_event_{len(storyboards):04d}"
                item = dict(e, key=key, frames=frames, kind="count_event")
                storyboards.append(item)
                for f in frames:
                    snapshot_requests[stem][f].append(key)
        candidates = returns_by_video.get(stem, [])
        videos[stem]["gt_return_total"] = len(candidates)
        chosen_returns = candidates[:args.max_return_tracks_per_video]
        videos[stem]["gt_return_shown"] = len(chosen_returns)
        for candidate in chosen_returns:
            key = f"gt_return_{len(storyboards):04d}"
            item = dict(candidate, key=key)
            storyboards.append(item)
            for f in item["frames"]:
                snapshot_requests[stem][f].append(key)
    wanted_samples = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(samples):
        r["image_path"] = f"crops/sample_{i:05d}.jpg"
        wanted_samples[r["video_stem"]][int(r["frame_idx"])].append(r)
    needed = set(videos) | set(wanted_samples)
    paths = {}
    for stem in sorted(needed):
        path = Path(selected[stem].get("local_video_path", ""))
        if not path.is_file():
            raise FileNotFoundError(f"Materialized video missing for {stem}: {path}. Rerun materialize_tracking_videos for this split.")
        paths[stem] = path
    if videos and not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg with libx264 is required for annotated videos")
    for sub in ("crops", "grids", "videos", "events", "event_frames"):
        (out / sub).mkdir()
    err_lookup = defaultdict(lambda: defaultdict(dict))
    for r in errors:
        err_lookup[r["video_stem"]][int(r["frame_idx"])][r["source"], int(r["track_id"])] = r["category"]
    render_status = []
    for stem in sorted(needed):
        seq = selected[stem]
        w, h, total = int(seq["width"]), int(seq["height"]), int(seq["nb_frames"])
        fps = float(seq["fps"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid metadata FPS for {stem}")
        pf, gf = by_frame(preds.get(stem, [])), by_frame(ground.get(stem, []))
        ev_lookup = defaultdict(list)
        ended = defaultdict(list)
        for e in by_video_events[stem]:
            ev_lookup[e["source"], int(e["track_id"])].append(e)
            ended[int(e["end_frame"])].append(e)
        cap = cv2.VideoCapture(str(paths[stem]))
        if not cap.isOpened():
            raise OSError(f"Cannot open {paths[stem]}")
        writer = None
        uid = hashlib.sha256(stem.encode()).hexdigest()[:16]
        video_rel = f"videos/{uid}.mp4" if stem in videos else ""
        if stem in videos:
            scale = min(1., args.video_max_width/w)
            output_width = max(2, int(w*scale)//2*2)
            output_size = (output_width, max(2, int((h+116)*output_width/w)//2*2))
            writer = VideoWriter(out/video_rel, fps, output_size)
            videos[stem]["video_path"] = video_rel
        latest_request = max(set(wanted_samples[stem]) | set(snapshot_requests[stem]), default=-1)
        trails = defaultdict(lambda: deque(maxlen=args.trail_frames))
        last_seen = {}
        completed = Counter()
        frames_read = 0
        try:
            for f in range(total):
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Decode ended early: {stem} at {f}/{total}")
                frames_read += 1
                if frame.shape[:2] != (h, w):
                    raise ValueError(f"Video dimensions changed for {stem}")
                need_image = writer is not None or f in wanted_samples[stem] or f in snapshot_requests[stem]
                for source, rows in (("pred", pf[f]), ("gt", gf[f])):
                    for r in rows:
                        key = source, int(r["track_id"])
                        # Never join a trail across an absent observation (avoids invented motion).
                        if last_seen.get(key) != f-1:
                            trails[key].clear()
                        trails[key].append(_center(r, ground_truth=source == "gt"))
                        last_seen[key] = f
                for e in ended[f]:
                    completed[e["source"]] += 1
                if need_image:
                    raw = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    im = annotated(raw, pf[f], gf[f], err_lookup[stem][f], w, h, names,
                                   settings, trails, ev_lookup, f)
                    # Header is separate from the image, preserving boxes near the top edge.
                    display = Image.new("RGB", (w, h+116), (20, 23, 29))
                    display.paste(im, (0, 116))
                    d = ImageDraw.Draw(display)
                    text(d, (8, 5), f"{stem} | frame {f} | {f/fps:.2f}s", size=16)
                    if stem in videos:
                        r = videos[stem]
                        text(d, (8, 27), f"FINAL counts GT {r['gt_count']} / PRED {r['pred_count']} | total error {int(r['signed_error']):+d} | group excess {r['group_excess']}")
                    text(d, (8, 49), f"Events ended by frame: GT {completed['gt']} / PRED {completed['pred']} (offline segment endpoints)", size=14)
                    text(d, (8, 69), "GT green | PRED blue=matched red=background orange=duplicate yellow=localization purple=species", size=13)
                    text(d, (8, 89), "Diagnostic candidates; counted segment labels use final whole-segment votes. No event-level FP matching.", size=13)
                    if writer:
                        # Preserve header aspect ratio in encoded output.
                        target_h = max(2, int((h+116)*output_size[0]/w)//2*2)
                        if writer.size[1] != target_h:
                            # Writer is initialized below to this exact geometry; defensive assertion.
                            raise ValueError("Unexpected output geometry")
                        writer.write(display)
                    for r in wanted_samples[stem].get(f, []):
                        row = next(x for x in pf[f] if int(x["track_id"]) == int(r["track_id"]))
                        x1,y1,x2,y2 = bbox(row,w,h)
                        dx,dy = (x2-x1)*args.crop_padding,(y2-y1)*args.crop_padding
                        crop_image = annotated(raw, pf[f], gf[f], err_lookup[stem][f], w, h, names, settings, labels=False)
                        crop = crop_image.crop((max(0,int(x1-dx)),max(0,int(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))))
                        tile = Image.new("RGB", (480,260), (20,23,29))
                        tile.paste(fit(crop,(320,260)),(0,0))
                        tile.paste(fit(im,(160,130)),(320,0))
                        text(ImageDraw.Draw(tile),(325,138),"Full frame",size=13)
                        tile.save(out/r["image_path"])
                    for key in snapshot_requests[stem].get(f, []):
                        target = next(e for e in storyboards if e["key"] == key)
                        snapshot = display.copy()
                        draw = ImageDraw.Draw(snapshot)
                        target_is_gt = target["source"] == "gt"
                        for r in (gf[f] if target_is_gt else pf[f]):
                            if int(r["track_id"]) == int(target["track_id"]):
                                x1, y1, x2, y2 = bbox(r, w, h, ground_truth=target_is_gt)
                                draw.rectangle((x1, y1+116, x2, y2+116), outline="white", width=6)
                        if target["kind"] == "gt_return":
                            draw.rectangle((0, snapshot.height-24, w, snapshot.height), fill=(15,20,25))
                            text(draw, (8, snapshot.height-22),
                                 f"GT return candidate ID {target['track_id']}: crosses and returns; NOT a count event; net 0", size=14)
                        snapshot.save(out/f"event_frames/{key}_{f}.jpg")
                if writer is None and f >= latest_request:
                    break
            if writer:
                if cap.read()[0]:
                    raise ValueError(f"Video has more frames than evaluation metadata: {stem}")
                writer.close()
                writer = None
        finally:
            cap.release()
            if writer is not None:
                writer.close(abort=True)
        render_status.append(dict(video_stem=stem, frames_decoded=frames_read, video_path=video_rel))
        print(f"Rendered {stem}: {frames_read} frames", flush=True)
    grids = []
    groups = defaultdict(list)
    for r in samples:
        groups[r["sampling_mode"], int(r["class_id"])].append(r)
    for (mode, cls), rows in sorted(groups.items()):
        rel = f"grids/{mode}_class_{cls}.jpg"
        tiles = []
        for r in rows:
            with Image.open(out/r["image_path"]) as im:
                tiles.append(im.copy())
        labels = [f"{r['class_name']} | {r['category']}\nconf {float(r['confidence']):.3f} | max IoU {float(r['max_iou']):.3f}\n{r['video_stem'][:65]}\nframe {r['frame_idx']} | ID {r['track_id']} | site {r['site']}\ncount segment: {r['counted_segment'] or 'none'}" for r in rows]
        grid(tiles, labels, out/rel, args.columns)
        grids.append(dict(mode=mode, class_name=names[cls], path=rel, samples=len(rows)))
    for e in storyboards:
        tiles = []
        for f in e["frames"]:
            with Image.open(out/f"event_frames/{e['key']}_{f}.jpg") as im:
                tiles.append(im.copy())
        e["image_path"] = f"events/{e['key']}.jpg"
        labels = [f"frame {f}\n{e['source'].upper()} {e['track_id']} / segment {e['segment']}\n{e['class_name']} direction {e['direction']}"
                  + ("\nReturn candidate: not counted; net 0" if e["kind"] == "gt_return" else "") for f in e["frames"]]
        grid(tiles, labels, out/e["image_path"], min(3, max(1, len(tiles))) if e["kind"] == "gt_return" else max(1, len(tiles)), (640,490))
    if samples:
        write_csv(out/"sample_manifest.csv", samples, list(samples[0]))
    else:
        write_csv(out/"sample_manifest.csv", [], ["video_stem", "frame_idx", "sampling_mode", "image_path"])
    write_csv(out/"render_status.csv", render_status, ["video_stem", "frames_decoded", "video_path"])
    directions = directional_counts(events)
    write_csv(out/"directional_counts.csv", directions,
              ["video_stem", "class_name", "gt_left", "gt_right", "gt_total", "gt_net_right_minus_left",
               "pred_left", "pred_right", "pred_total", "pred_net_right_minus_left", "total_error", "net_flow_error"])
    net_summary = net_error_summary(directions, len(selected))
    write_json(out/"net_count_metrics.json", net_summary)
    write_json(out/"gt_return_candidates.json", dict(candidates=return_candidates,
        definition="Non-counted GT segments with strict opposite-side observations and same-side first/last eligible centers"))
    write_json(out/"gallery.json", dict(settings=vars_as_json(args), grids=grids,
        selected_videos=list(videos.values()), storyboards=storyboards, directional_counts=directions, net_count_metrics=net_summary))
    write_html(out, summary, grids, videos, storyboards, ranking, directions, net_summary)


def directional_counts(events):
    """Report gross event counts and R-L separately, both overall and per species.

    Derived solely from existing count events; no new counting policy is applied.
    Empty-event videos get no rows (their zero totals remain in count_ranking.csv).
    """
    groups = defaultdict(Counter)
    for e in events:
        if e["source"] not in {"gt", "pred"} or e["direction"] not in {"l", "r"}:
            raise ValueError(f"Invalid count event: {e}")
        for name in (None, e["class_name"]):
            groups[e["video_stem"], name][e["source"], e["direction"]] += 1
    result = []
    for (stem, name), counts in sorted(groups.items(), key=lambda pair: (pair[0][0], pair[0][1] is not None, pair[0][1] or "")):
        row = dict(video_stem=stem, class_name="All species" if name is None else name)
        for source in ("gt", "pred"):
            left, right = counts[source, "l"], counts[source, "r"]
            row.update({source+"_left": left, source+"_right": right,
                        source+"_total": left+right, source+"_net_right_minus_left": right-left})
        row["total_error"] = row["pred_total"]-row["gt_total"]
        row["net_flow_error"] = row["pred_net_right_minus_left"]-row["gt_net_right_minus_left"]
        result.append(row)
    return result


def net_error_summary(directions, num_videos):
    """Net error per video/species; normalize by GT R+L, never by net GT flow.

    All-species subtotal rows must not be added to per-species rows. The average
    sums species errors per video then averages across ALL selected videos.
    """
    if num_videos <= 0:
        raise ValueError("num_videos must be positive")
    rows = [r for r in directions if r["class_name"] != "All species"]
    absolute = sum(abs(r["net_flow_error"]) for r in rows)
    total_gt = sum(r["gt_total"] for r in rows)
    return dict(sequences_evaluated=num_videos, gt_total_events=total_gt,
        absolute_net_error_sum_species=absolute,
        MAE_net_species_sum_per_video=absolute/num_videos,
        nMAE_net_species_gt_total_normalized=absolute/total_gt if total_gt else None,
        definition="sum_video_species abs((pred_R-pred_L)-(gt_R-gt_L)) / sum_video_species(gt_R+gt_L)",
        interpretation="Endpoint-event-derived net error; no cancellation across species or videos; denominator is total GT events, not net flow")


def vars_as_json(args):
    return {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}


def write_html(out, summary, grids, videos, storyboards, ranking, directions, net_summary):
    esc = lambda s: html.escape(str(s), quote=True)
    link = lambda p: quote(str(p), safe="/")
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Salmon counting diagnostics</title>',
        '<style>body{font:16px system-ui;background:#10151d;color:#e9eef6;max-width:1400px;margin:auto;padding:28px}a{color:#89c7ff}img,video{max-width:100%;height:auto}section{margin:30px 0;padding:18px;background:#1b2532;border-radius:10px}td,th{padding:8px;text-align:left;border-bottom:1px solid #475365}table{border-collapse:collapse}.event-columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.event-columns>div{min-width:0}details{margin:10px 0}summary{cursor:pointer;padding:8px;background:#263447}.table-scroll{overflow-x:auto}@media(max-width:850px){.event-columns{grid-template-columns:1fr}}small{color:#b9c5d5}</style>',
        '<h1>Salmon tracking and counting diagnostics</h1>',
        f'<p>Split: <b>{esc(summary["split"])}</b>; coverage: <b>{esc(summary["annotation_scope"])}</b>; {summary["sequences"]} sequences.</p>',
        '<p>Framewise spatial matches are diagnostic and do not reproduce TrackEval CLEAR/HOTA assignments. Error labels are candidates. Video ranking does not identify individual false count events.</p>',
        '<p>Grids sample distinct error episodes, balanced across site, category and confidence bins. Their proportions are not error prevalence. Missed GT boxes remain in the error manifest and video overlays.</p>',
        '<p>Counts use whole-segment votes and first/last eligible positions. “Events ended” is an offline endpoint timeline, not live deployment timing.</p>',
        '<p><a href="sample_manifest.csv">Sample manifest</a> · <a href="gallery.json">Selection details</a> · <a href="render_status.csv">Rendering status</a> · <a href="directional_counts.csv">Directional counts</a> · <a href="net_count_metrics.json">Net-count metrics</a> · <a href="gt_return_candidates.json">GT return candidates</a></p>',
        '<h2>Frame-level diagnostic totals</h2><table><tr><th>Category</th><th>Boxes</th></tr>']
    for k,v in sorted(summary["counts"].items()):
        parts.append(f'<tr><td>{esc(k)}</td><td>{v}</td></tr>')
    parts.append('</table><h2>Net count error by video and species</h2>')
    value = net_summary["nMAE_net_species_gt_total_normalized"]
    ratio = f"{value:.4f}" if value is not None else "undefined (zero GT total events)"
    parts.append(f'<p>Absolute net error sum: <b>{net_summary["absolute_net_error_sum_species"]}</b>; GT total events: <b>{net_summary["gt_total_events"]}</b>; normalized net error: <b>{ratio}</b>.</p>')
    parts.append('<p>Sum |(pred R−L) − (GT R−L)| separately for each video/species, then divide by GT R+L. No cancellation across species or videos. This is an additional diagnostic metric; existing directional nMAE is unchanged.</p>')
    parts.append('<h2>Overcount ranking</h2><table><tr><th>Video</th><th>GT</th><th>Pred</th><th>Total-count error</th><th>Species/direction excess</th></tr>')
    for r in ranking:
        parts.append('<tr>'+''.join(f'<td>{esc(r[k])}</td>' for k in ("video_stem","gt_count","pred_count","signed_error","group_excess"))+'</tr>')
    parts.append('</table><h2>Annotated count-review videos</h2>')
    if not videos:
        parts.append('<p>No overcount or GT-return videos selected; no annotated videos generated.</p>')
    for stem,r in videos.items():
        parts.append(f'<section><h3>{esc(stem)}</h3><p>Selected by {esc(", ".join(r["reasons"]))}. Total-count error {esc(r["signed_error"])}; group excess {esc(r["group_excess"])}.</p><video controls preload="metadata" src="{link(r["video_path"])}"></video>')
        parts.append('<p>Total count = R + L; net flow = R − L. These are counts from the existing endpoint-based rule, not a tally of every physical crossing.</p>')
        parts.append('<div class="table-scroll"><table><tr><th>Species</th><th>GT L</th><th>GT R</th><th>GT total</th><th>GT R−L</th><th>Pred L</th><th>Pred R</th><th>Pred total</th><th>Pred R−L</th><th>Δ total</th><th>Δ R−L</th></tr>')
        for d in directions:
            if d["video_stem"] == stem:
                parts.append('<tr>'+''.join(f'<td>{esc(d[k])}</td>' for k in
                    ("class_name", "gt_left", "gt_right", "gt_total", "gt_net_right_minus_left",
                     "pred_left", "pred_right", "pred_total", "pred_net_right_minus_left", "total_error", "net_flow_error"))+'</tr>')
        parts.append('</table></div><p>GT and prediction IDs are independent; columns are not matched event pairs. White outlines identify the selected event track.</p><div class="event-columns">')
        for source, heading in (("gt", "Ground-truth count events"), ("pred", "Predicted count-event candidates")):
            items = [e for e in storyboards if e["video_stem"] == stem and e["source"] == source and e["kind"] == "count_event"]
            total = int(r[source+"_storyboards_total"])
            parts.append(f'<div><h4>{heading}</h4><p>Showing {len(items)} of {total} events.</p>')
            if not total:
                parts.append('<p>No count events under the current endpoint rule. Cross-and-return candidates are listed separately below.</p>')
            elif len(items) < total:
                parts.append('<p>Limited by max_events_per_video (applied separately to each source).</p>')
            for e in items:
                direction = "right" if e["direction"] == "r" else "left"
                parts.append(f'<details><summary>{source.upper()} ID {esc(e["track_id"])} · segment {esc(e["segment"])} · {esc(e["class_name"])} {direction} · frames {esc(e["start_frame"])}–{esc(e["end_frame"])}</summary><a href="{link(e["image_path"])}"><img loading="lazy" alt="{source.upper()} count event storyboard" src="{link(e["image_path"])}"></a></details>')
            parts.append('</div>')
        parts.append('</div>')
        items = [e for e in storyboards if e["video_stem"] == stem and e["kind"] == "gt_return"]
        parts.append(f'<h4>GT cross-and-return candidates — not counted</h4><p>Showing {len(items)} of {r["gt_return_total"]} segments. Net contribution 0; these are not added to the GT event total.</p>')
        if not items:
            parts.append('<p>No eligible non-counted GT cross-and-return segments.</p>')
        elif len(items) < r["gt_return_total"]:
            parts.append('<p>Limited by max_return_tracks_per_video; all candidates are recorded in gt_return_candidates.json.</p>')
        for e in items:
            label = "right then left" if e["direction"] == "r_then_l" else "left then right"
            crossings = "; ".join(f"{c['direction'].upper()}: frames {c['before_frame']}–{c['after_frame']}" for c in e["crossings"])
            parts.append(f'<details><summary>GT RETURN ID {e["track_id"]} · segment {e["segment"]} · {esc(e["class_name"])} · {label} · net 0 · frames {e["start_frame"]}–{e["end_frame"]}</summary><p>{e["crossing_count"]} strict side changes. Crossing brackets: {esc(crossings)}.</p><p>Images show endpoints and the first outward/return pair. Crossings are inferred between eligible GT observations; exact crossing times and identity links to predicted tracks are not established.</p><a href="{link(e["image_path"])}"><img loading="lazy" alt="GT cross-and-return storyboard, not a count event" src="{link(e["image_path"])}"></a></details>')
        parts.append('</section>')
    parts.append('<h2>Error grids</h2>')
    if not grids:
        parts.append('<p>No predicted error candidates to sample.</p>')
    for g in grids:
        parts.append(f'<section><h3>{esc(g["class_name"])} — {esc(g["mode"])} ({g["samples"]})</h3><a href="{link(g["path"])}"><img loading="lazy" src="{link(g["path"])}"></a></section>')
    parts.append('</html>')
    (out/"index.html").write_text('\n'.join(parts), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    common_arguments(p)
    p.add_argument("--analysis-dir", type=Path, required=True)
    p.add_argument("--samples-per-species", type=int, default=25)
    p.add_argument("--max-per-video", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--columns", type=int, default=5)
    p.add_argument("--crop-padding", type=float, default=.3)
    p.add_argument("--top-total-videos", type=int, default=3)
    p.add_argument("--top-group-videos", type=int, default=3)
    p.add_argument("--max-events-per-video", type=int, default=12,
                   help="Maximum storyboards per video PER SOURCE (GT and prediction independently)")
    p.add_argument("--top-return-videos", type=int, default=3,
                   help="Additional ranking: top videos by number of non-counted GT return segments (0 disables)")
    p.add_argument("--max-return-tracks-per-video", type=int, default=12,
                   help="Independent cap for non-counted GT return storyboards")
    p.add_argument("--video-max-width", type=int, default=1280)
    p.add_argument("--trail-frames", type=int, default=30)
    args = p.parse_args(argv)
    atomic_directory(args.output_dir, lambda out: render(args, out))
    print(f"Open {args.output_dir / 'index.html'}")


if __name__ == "__main__":
    main()
