"""Replay and benchmark NanoTrack V3 on UAV123_10fps."""
import argparse
import csv
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from nanotrack_models import Models
from uav_data import DATASET, sequences


def valid(box):
    return box is not None and all(np.isfinite(box)) and min(box[2:]) > 0


def iou(a, b):
    x, y, w, h = a
    u, v, p, q = b
    overlap_width = max(0, min(x + w, u + p) - max(x, u))
    overlap_height = max(0, min(y + h, v + q) - max(y, v))
    overlap = overlap_width * overlap_height
    return overlap / (w * h + p * q - overlap)


def held_out(folder):
    return int(hashlib.sha256(folder.encode()).hexdigest(), 16) % 5 == 0


def replay(dataset, record, models):
    from nanotracker.core import TrackerCore

    class TimedTracker(TrackerCore):
        def _run_backbone(self, image):
            models.timings["crop"] = perf_counter() - start
            return super()._run_backbone(image)

        def _run_head(self, template, search):
            outputs = super()._run_head(template, search)
            self.update_start = perf_counter()
            return outputs

    tracker = TimedTracker(models)
    folder = dataset / "data_seq/UAV123_10fps" / record.folder
    if len(record.boxes) != record.end - record.start + 1:
        raise ValueError(f"{record.name}: annotation count differs from configured frame range")
    initialized = False
    for number, truth in enumerate(record.boxes, record.start):
        truth = truth if valid(truth) else None
        start = perf_counter()
        frame = cv2.imread(str(folder / f"{number:06d}.jpg"))
        decode = perf_counter() - start
        if frame is None:
            raise ValueError(f"{record.name}: missing or invalid image {number}")
        if not initialized and truth is None:
            continue
        models.timings.clear()
        start = perf_counter()
        initialization = not initialized
        if initialization:
            tracker.initialize(frame, truth)
            estimated = truth
            initialized = True
        else:
            estimated, _ = tracker.track(frame)
            models.timings["update"] = perf_counter() - tracker.update_start
        elapsed = perf_counter() - start
        if not valid(estimated):
            raise RuntimeError(f"{record.name}/{number}: invalid estimate {estimated}")
        row = dict(sequence=record.name, frame=number, initialization=initialization,
                   estimated=list(map(float, estimated)), ground_truth=truth,
                   iou=iou(estimated, truth) if truth and not initialization else None,
                   fps=1/elapsed, decode=decode, tracking=elapsed, **models.timings)
        yield frame, row


def cpu_ticks():
    fields = Path("/proc/stat").read_text().splitlines()[0].split()
    ticks = list(map(int, fields[1:9]))
    return sum(ticks), ticks[3] + ticks[4]


def npu_load():
    for path in ("/proc/rknpu/load", "/sys/kernel/debug/rknpu/load"):
        try:
            value = Path(path).read_text()
        except OSError:
            continue
        percentages = [int(number) for number in re.findall(r"(\d+)%", value)]
        if percentages:
            return sum(percentages) / len(percentages)
    return None


class Usage:
    def __init__(self, hardware):
        self.hardware = hardware
        self.started = perf_counter()
        self.cpu = cpu_ticks()
        self.runtime = 0.0
        self.label = "CPU sampling"

    def sample(self, row):
        self.runtime += sum(row.get(stage, 0.0) for stage in ("template", "search", "head", "fused"))
        now = perf_counter()
        elapsed = now - self.started
        if elapsed >= 0.5:
            total, idle = cpu_ticks()
            ticks = total - self.cpu[0]
            active = ticks - (idle - self.cpu[1])
            self.label = f"CPU {100 * active / ticks:.0f}%" if ticks > 0 else "CPU n/a"
            if self.hardware:
                load = npu_load()
                if load is None:
                    # shortcut: include runtime overhead until the driver load counter is readable.
                    self.label += f"   NPU runtime ~{100 * min(1.0, self.runtime / elapsed):.0f}%"
                else:
                    self.label += f"   NPU {load:.0f}%"
            self.started, self.cpu, self.runtime = now, (total, idle), 0.0
        return self.label


def display(frame, row, metrics_only=False, box_outlines=False, usage=None):
    lime = (0, 255, 0)
    orange = (0, 165, 255)
    boxes = (
        ("Ground truth", row["ground_truth"], lime, 4),
        ("Estimate", row["estimated"], orange, 2),
    )
    overlap = row["iou"]
    score = "n/a" if overlap is None else f"{overlap:.3f}"
    speed = "init" if row["initialization"] else f'{row["fps"]:.1f} FPS'
    lines = [(f'{row["sequence"]} #{row["frame"]}  {speed}  IoU {score}', (255, 255, 255))]
    if metrics_only or box_outlines:
        lines = [(f"{speed}  IoU {score}", (255, 255, 255))]
    if metrics_only:
        boxes = ()
    if usage is not None:
        lines.append((usage, (255, 255, 255)))
    for name, box, color, thickness in boxes:
        label = "missing"
        if box is not None:
            x, y, w, h = map(round, box)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
            label = str(np.round(box, 1))
        if not box_outlines:
            lines.append((f"{name} {label}", color))
    for index, (line, color) in enumerate(lines):
        position = (8, 22 + 22 * index)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    cv2.imshow("NanoTrack V3", frame)
    return cv2.waitKey(1) not in (27, ord("q")) and cv2.getWindowProperty("NanoTrack V3", cv2.WND_PROP_VISIBLE) >= 1


def calibrate(dataset, records, source, output, fused=False):
    output.mkdir(parents=True, exist_ok=True)
    models = Models("onnx", source, output, "split")
    files = []
    original = models.backbone
    original_head = models.head
    capture_next = False

    def capture(image):
        if capture_next and image.shape[-1] == 255:
            path = output / f"search_{len(files):04d}.npy"
            np.save(path, np.ascontiguousarray(image))
            files.append(str(path.resolve()))
        return original(image)

    def capture_head(template, search):
        if capture_next:
            path = output / f"template_{len(files)-1:04d}.npy"
            np.save(path, np.ascontiguousarray(template))
            files[-1] += f" {path.resolve()}"
        return original_head(template, search)

    models.backbone = capture
    if fused:
        models.head = capture_head
    by_folder = {}
    for record in records:
        by_folder.setdefault(record.folder, []).append(record)
    for group in by_folder.values():
        for index in np.linspace(0, sum(len(r.boxes) for r in group) - 1, num=3, dtype=int):
            for record in group:
                if index < len(record.boxes):
                    break
                index -= len(record.boxes)
            start = min(int(index), len(record.boxes) - 6)
            while start >= 0 and not valid(record.boxes[start]):
                start -= 1
            if start < 0:
                continue
            window = replace(record, start=record.start + start, end=record.start + start + 5,
                             boxes=record.boxes[start:start + 6])
            capture_next = False
            for offset, _ in enumerate(replay(dataset, window, models)):
                capture_next = offset == 4
    if not files:
        raise RuntimeError("No calibration crops collected")
    (output / "search.txt").write_text("\n".join(files) + "\n")
    models.close()
    print(f"Saved {len(files)} real search crops to {output}")


def summarize(rows):
    tracking = [row for row in rows if not row["initialization"]]
    scores = [row["iou"] for row in tracking if row["iou"] is not None]
    stages = {}
    for key in ("decode", "tracking", "crop", "search", "head", "fused", "update"):
        values = [row[key] * 1000 for row in tracking if key in row]
        if values:
            stages[key] = dict(zip(("median_ms", "p95_ms"), map(float, np.percentile(values, [50, 95]))))
    return dict(frames=len(tracking), scored_frames=len(scores), mean_iou=float(np.mean(scores)) if scores else None,
                fps=len(tracking)/sum(row["tracking"] for row in tracking) if tracking else None, stages=stages,
                initialization_ms=[row["tracking"] * 1000 for row in rows if row["initialization"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("onnx", "simulator", "rk3566"), default="simulator")
    parser.add_argument("--variant", choices=("split", "int8", "fused", "fused-int8"), default="split")
    parser.add_argument("--sequence", default="bike1", help="Exact sequence, video folder, held-out, or all")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent / "nano_tracker/models/nanotrackv3")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/nanotrack"))
    parser.add_argument("--gui", action="store_true")
    overlays = parser.add_mutually_exclusive_group()
    overlays.add_argument("--metrics-only", action="store_true", help="Hide boxes and coordinates")
    overlays.add_argument("--box-outlines", action="store_true", help="Draw boxes without coordinate labels")
    parser.add_argument("--usage", action="store_true", help="Show system CPU and board NPU usage")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--profile-device", action="store_true")
    parser.add_argument("--native-nhwc", action="store_true", help="Pass NHWC buffers directly to Lite2")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Frame limit per sequence for smoke tests")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("repeats and frame limit must be positive")
    if args.profile_device and (args.engine != "rk3566" or not args.limit):
        parser.error("--profile-device requires --engine rk3566 and --limit")
    if args.native_nhwc and (args.engine != "rk3566" or args.profile_device):
        parser.error("--native-nhwc requires Lite2 on RK3566")
    records = sequences(args.dataset)
    if args.calibrate:
        fused = args.variant == "fused-int8"
        calibration = [r for r in records if not held_out(r.folder) and (not fused or r.folder not in ("car1", "car9"))]
        calibrate(args.dataset, calibration, args.source, args.output_dir, fused)
        return
    records = [r for r in records if args.sequence == "all" or args.sequence in (r.name, r.folder)
               or (args.sequence == "held-out" and held_out(r.folder))]
    if not records:
        parser.error(f"No sequence matches {args.sequence}")
    if args.gui and (len({record.folder for record in records}) != 1 or args.repeats != 1):
        parser.error("GUI requires one video folder and one run")
    if args.engine == "onnx" and args.variant in ("int8", "fused-int8"):
        parser.error("INT8 requires an RKNN engine")
    model_dir = args.model_dir or Path("models") / f"nanotrack_{args.variant}_rk3566"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = Models(args.engine, args.source, model_dir, args.variant, args.calibration, args.profile_device, args.native_nhwc)
    reports = []
    usage = Usage(args.engine == "rk3566") if args.gui and args.usage else None
    fields = ("sequence", "frame", "initialization", "estimated", "ground_truth", "iou", "fps",
              "decode", "tracking", "template", "crop", "search", "head", "fused", "update")
    try:
        for repeat in range(args.repeats):
            npu_samples = []
            next_npu_sample = None
            if not args.gui and args.engine == "rk3566" and npu_load() is not None:
                next_npu_sample = perf_counter() + 1
            before_cpu = cpu_ticks() if not args.gui else None
            start = perf_counter()
            with (args.output_dir / f"frames_{repeat+1}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fields)
                writer.writeheader()
                rows = []
                per_sequence = {}
                stopped = False
                for record in records:
                    batch = []
                    for index, (frame, row) in enumerate(replay(args.dataset, record, models), 1):
                        batch.append(row)
                        writer.writerow(row)
                        if next_npu_sample is not None and perf_counter() >= next_npu_sample:
                            load = npu_load()
                            if load is not None:
                                npu_samples.append(load)
                            next_npu_sample = perf_counter() + 1
                        if args.gui and not display(
                            frame, row, args.metrics_only, args.box_outlines,
                            usage.sample(row) if usage is not None else None,
                        ):
                            stopped = True
                            break
                        if index == args.limit:
                            break
                    rows.extend(batch)
                    per_sequence[record.name] = summarize(batch)
                    if stopped:
                        break
                elapsed = perf_counter() - start
                report = summarize(rows)
                if before_cpu is not None:
                    total, idle = cpu_ticks()
                    ticks = total - before_cpu[0]
                    report["cpu_percent"] = 100 * (1 - (idle - before_cpu[1]) / ticks) if ticks > 0 else None
                    report["processing_fps"] = report["frames"] / elapsed
                    if npu_samples:
                        report["npu_load_percent_mean"] = float(np.mean(npu_samples))
                    if args.engine == "rk3566":
                        stages = ("template", "search", "head", "fused")
                        report["npu_runtime_percent_estimate"] = 100 * sum(
                            row.get(stage, 0.0) for row in rows for stage in stages
                        ) / elapsed
                report["sequences"] = per_sequence
                reports.append(report)
                print(f"{args.engine}/{args.variant} run {repeat+1}: "
                      f'IoU={report["mean_iou"]}, FPS={report["fps"]}', flush=True)
        if args.profile_device:
            for name, session in models.sessions.items():
                print(f"Profile for {name}", flush=True)
                session.eval_perf(fix_freq=False)
        result = dict(engine=args.engine, variant=args.variant, native_nhwc=args.native_nhwc,
                      artifact_bytes={name: (model_dir / f"{name}.rknn").stat().st_size
                                      for name in models.sessions if args.engine != "onnx"},
                      runs=reports)
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        models.close()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
