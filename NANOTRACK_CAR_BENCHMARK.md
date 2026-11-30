# NanoTrack V3 car benchmark on Radxa Zero 3W

This benchmark compares the deployed split INT8 search model against two candidates on the RK3566.

| Candidate | Per-frame model path |
| --- | --- |
| Baseline | INT8 search and FP16 head with Lite2 converting NCHW inputs |
| Direct NHWC | Same weights and graphs with contiguous NHWC inputs supplied by the runner |
| Fused INT8 | One quantized search and head graph with a cached FP16 template |

## Reproduce

Use the Python and NanoTrack checkout described in [the original benchmark](NANOTRACK_RK3566.md). The fused calibration uses 225 matched search crops and cached FP32 template features from other UAV123 videos. Both car folders are excluded. Input list order follows the fused graph's search image and template feature inputs.

```sh
export PYTHONPATH="$PWD/../nano_tracker/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
uv run --locked rknn-nanotrack --calibrate --variant fused-int8 \
  --output-dir runs/carbench/calibration
uv run --locked rknn-nanotrack --variant fused-int8 --sequence car9 --limit 12 \
  --calibration runs/carbench/calibration/search.txt \
  --output-dir runs/carbench/simulator
```

The emulator completed the fused graph smoke test. Toolkit2 warned about weight outliers during quantization. Direct NHWC matched the baseline boxes within `rtol=1e-6, atol=1e-5` over a 12-frame board smoke test.

On the board, stage the four annotations and the two frame folders under `~/projects/nanotracker/carbench`. Run the following for both `car1` and `car9` without GUI or frame limits. For direct NHWC, add `--native-nhwc`. For fused INT8, use `--variant fused-int8 --model-dir models/fused-int8`. Use a separate output directory for each run.

```sh
cd ~/projects/nanotracker
.venv/bin/python rknn_nanotrack.py --engine rk3566 --variant int8 \
  --model-dir models/int8 --dataset carbench --sequence car1 \
  --output-dir runs/carbench/1/baseline/car1
```

The `car1` folder selects three independently initialized official segments, including their annotated overlap frames. IoU excludes initialization and invalid ground truth, and the tracker continues through missing annotations. Promotion requires at least 95% of baseline mean IoU on every segment and at least 5% higher median end-to-end processing FPS across the two folders.

End-to-end FPS includes initialization, JPEG decode, tracking, and per-frame CSV logging. Tracker FPS measures tracking updates. CPU utilization comes from aggregate `/proc/stat` deltas. The board's hardware NPU load counter was unavailable to the `radxa` account. NPU runtime share is the fraction of elapsed time spent preparing inputs and calling RKNN, including host overhead.

## Board results

Three headless rounds rotated candidate order. Per-folder logs and JSON summaries are under `~/projects/nanotracker/runs/carbench` on the board.
Both folders were replayed in each round. Across-folder FPS divides the combined update count by combined time, then takes the median across rounds.

| Candidate | Tracker FPS | End-to-end FPS | Change | Median tracking ms | p95 tracking ms | CPU % | RKNN runtime % estimate | RKNN MiB | IoU gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 25.36 | 17.38 | +0.0% | 38.67 | 42.43 | 23.00 | 56.09 | 2.54 | Pass |
| nhwc | 31.63 | 20.37 | +17.2% | 30.91 | 34.23 | 22.33 | 49.68 | 2.54 | Pass |
| fused-int8 | 29.90 | 19.57 | +12.6% | 32.79 | 36.61 | 23.25 | 52.36 | 2.29 | Pass |

Latency and utilization cells are medians of the six per-folder run summaries.

| Segment | baseline | nhwc | fused-int8 |
| --- | ---: | ---: | ---: |
| car1_1 | 0.8631 | 0.8631 | 0.8649 |
| car1_2 | 0.7437 | 0.7437 | 0.7487 |
| car1_3 | 0.5874 | 0.5874 | 0.5842 |
| car9 | 0.3478 | 0.3478 | 0.3479 |

| Candidate | car1 tracker FPS | car1 end-to-end FPS | car9 tracker FPS | car9 end-to-end FPS |
| --- | ---: | ---: | ---: | ---: |
| baseline | 25.43 | 17.35 | 25.21 | 17.40 |
| nhwc | 31.96 | 20.59 | 31.23 | 20.05 |
| fused-int8 | 30.19 | 19.62 | 29.60 | 19.51 |

| Candidate | Decode | Crop | Search + input preparation | Head + input preparation | Fused + input preparation | Update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 16.10 | 4.30 | 23.27 | 8.65 | — | 1.52 |
| nhwc | 15.76 | 4.33 | 17.32 | 6.78 | — | 1.56 |
| fused-int8 | 15.89 | 4.36 | — | — | 26.33 | 1.57 |

Stage timings are in milliseconds.

SoC temperature at run boundaries was baseline 56.7–65.0 °C, nhwc 60.6–66.2 °C, fused-int8 62.2–65.0 °C.

Selected **nhwc** for the Radxa GUI task.

The selected task keeps the deployed split INT8 artifacts and supplies contiguous NHWC input buffers directly. Remove `--native-nhwc` from the task command to restore the baseline input path. Fused INT8 remains available for experiments in `models/fused-int8`.

A 12-frame SSH X11 smoke test used the selected task flags on `person8_2`, with box outlines and the CPU/NPU activity overlay enabled. Tracking measured 19.36 FPS during the smoke test, while forwarded GUI refresh measured 2.06 FPS. Use the headless results above to compare board processing throughput.
