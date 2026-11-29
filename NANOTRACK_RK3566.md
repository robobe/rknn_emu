# NanoTrack V3 on Radxa Zero 3W

The Zero 3W uses Rockchip RK3566. Build the model on Linux x86-64 with RKNN Toolkit2 2.3.2. The PC simulator runs the graphs locally and provides host latency measurements. On the Zero 3W, Toolkit-Lite2 loads the exported RKNN graphs and uses the NPU. [Radxa RKNN setup](https://docs.radxa.com/en/zero/zero3/app-development/ai/rknn-install)

## Setup and playback

The runner uses the tracking core and pretrained V3 ONNX files from the sibling `nano_tracker` checkout. The benchmark uses revision `c31c9fc9d232c826af9e0e88f150e4ae4d2ba64b`. The upstream weights are Apache-2.0 and the sibling checkout contains the license and model notice. [NanoTrack V3 source](https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack)

```sh
uv sync --locked
export PYTHONPATH="$PWD/../nano_tracker/src${PYTHONPATH:+:$PYTHONPATH}"
rknn_data="$HOME/datasets/Dataset_UAV123_10fps/UAV123_10fps"

uv run rknn-nanotrack --dataset "$rknn_data" --sequence person8_2 --gui
uv run rknn-nanotrack --dataset "$rknn_data" --sequence person8_2 \
  --output-dir runs/person8_2
```

The GUI plays as quickly as inference and drawing allow. Green is ground truth and orange is the estimate. Press Q or Escape to stop. Use exact annotation names such as `person8_2` or `car1_1` for segmented videos. Headless mode prints mean IoU and FPS and saves `frames_1.csv` with frame number, both boxes, IoU, FPS, and timings in seconds. `summary.json` contains aggregate and per-sequence metrics, percentiles in milliseconds, and model sizes in bytes. Use separate output directories for runs you want to keep. Point `--source` at the original ONNX directory if the checkout is elsewhere.

## Benchmark and optimization

NanoTrack computes the template once from a 127×127 crop. Each update uses a 255×255 search crop and the cached template. The shared tracking core handles cropping, candidate scoring, and box updates. All variants use BGR pixel values from 0 to 255. The two split backbones output NCHW feature maps of shape `1×96×8×8` and `1×96×16×16`. The tracking head returns classification logits and box distances on a 15×15 grid.

The reference uses ONNX Runtime FP32 on one CPU thread. Split FP16 builds three static graphs. INT8 quantizes only the search backbone and supplies dequantized float features to the FP16 head. Fused FP16 connects the search graph directly to the head and takes the cached template as its second input. It removes the per-frame search-feature handoff across the runtime API.

The split assigns a video folder to held-out evaluation when its SHA-256 digest modulo five is zero. The remaining folders supply calibration, with all segments of a folder kept together. This assigned 77 of 91 video folders to calibration and 14 to evaluation, yielding 16 held-out sequences and 5,226 configured frames. Calibration collects the fifth update crop from up to three short runs per calibration folder, spread across the annotated span. It produced 231 tensors. Each held-out sequence starts from its first valid annotation. The tracker continues through missing annotations with no resets. Mean IoU is weighted by the number of valid scored frames, excluding initialization.

```sh
export OMP_NUM_THREADS=1
uv run rknn-nanotrack --calibrate --output-dir runs/nanotrack/calibration

uv run rknn-nanotrack --engine onnx --sequence held-out --repeats 3 \
  --output-dir runs/nanotrack/onnx
uv run rknn-nanotrack --sequence held-out --repeats 3 \
  --output-dir runs/nanotrack/split
uv run rknn-nanotrack --sequence held-out --variant int8 --repeats 3 \
  --calibration runs/nanotrack/calibration/search.txt --output-dir runs/nanotrack/int8
uv run rknn-nanotrack --sequence held-out --variant fused --repeats 3 \
  --output-dir runs/nanotrack/fused
```

When comparing latency, use identical CPU settings and keep GUI playback off. Tracker FPS is the number of updates divided by total tracking time. Decode is measured separately. Tracking includes preprocessing, inference and output checks, and box updates. Fused inference has one timing because its backbone and head share a runtime call. Initialization is reported separately.

## Simulator results

Three complete headless passes per variant on an Intel Core Ultra 9 285H, with 5,210 updates and 5,025 scored frames per pass.
RKNN variants ran concurrently on separate, non-overlapping pairs of performance cores, with one OpenMP thread per process. ONNX used a separate efficiency core. The ONNX results provide the accuracy reference, and the RKNN timings compare the simulator variants.
The ONNX mean IoU was 0.6244, so the 95% accuracy gate was 0.5932. All three RKNN variants passed.

| Variant | Mean IoU | Baseline retained | FPS | Median update | p95 update | RKNN size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ONNX FP32 | 0.6244 | 100.0% | 131.24 | 7.45 ms | 9.72 ms | — |
| Split FP16 | 0.6279 | 100.5% | 35.14 | 28.37 ms | 29.99 ms | 2.83 MiB |
| Fused FP16 | 0.6279 | 100.5% | 36.17 | 27.55 ms | 29.15 ms | 2.82 MiB |
| INT8 search | 0.6221 | 99.6% | 36.66 | 27.19 ms | 28.61 ms | 2.54 MiB |

Use **fused FP16** as the first board candidate. It preserved split FP16's mean IoU and cut simulator median tracking latency by 2.9%. INT8 search is worth testing on the board when model size matters. It reduced artifact size by 10.1%, with a small IoU loss versus split FP16.
The INT8 compiler reported weight outliers. The full-sequence IoU check determined whether the quantized model met the target.

The table reports the median of the three run summaries. Stage values below are medians in milliseconds. Crop includes search geometry and preprocessing. Runtime timings include tensor preparation and the synchronous inference call.

| Variant | Init | Decode | Crop | Search | Head | Fused | Box update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ONNX FP32 | 19.23 | 4.77 | 0.81 | 3.67 | 2.59 | — | 0.24 |
| Split FP16 | 38.58 | 4.04 | 0.66 | 17.56 | 9.72 | — | 0.23 |
| Fused FP16 | 38.34 | 4.06 | 0.67 | — | — | 26.58 | 0.23 |
| INT8 search | 38.44 | 4.04 | 0.65 | 16.45 | 9.76 | — | 0.23 |

### Mean IoU by sequence

| Sequence | ONNX FP32 | Split FP16 | Fused FP16 | INT8 search |
| --- | ---: | ---: | ---: | ---: |
| bike3 | 0.1698 | 0.1715 | 0.1715 | 0.1610 |
| boat4 | 0.8237 | 0.8219 | 0.8219 | 0.8131 |
| building4 | 0.6906 | 0.6896 | 0.6896 | 0.7112 |
| car4 | 0.2468 | 0.2473 | 0.2473 | 0.2479 |
| car10 | 0.8479 | 0.8489 | 0.8489 | 0.8519 |
| car14 | 0.5155 | 0.5143 | 0.5143 | 0.5265 |
| person9 | 0.5469 | 0.5404 | 0.5404 | 0.5460 |
| person16 | 0.7652 | 0.7682 | 0.7682 | 0.7687 |
| person19_1 | 0.8232 | 0.8220 | 0.8220 | 0.7981 |
| person19_2 | 0.8983 | 0.8973 | 0.8973 | 0.8889 |
| person19_3 | 0.1874 | 0.1879 | 0.1879 | 0.1852 |
| person20 | 0.8009 | 0.8009 | 0.8009 | 0.7951 |
| person21 | 0.3405 | 0.4549 | 0.4549 | 0.3390 |
| uav4 | 0.0351 | 0.0199 | 0.0199 | 0.0132 |
| wakeboard4 | 0.7473 | 0.7503 | 0.7503 | 0.7528 |
| person3_s | 0.7761 | 0.7752 | 0.7752 | 0.7563 |

The fused FP32 graph was checked against the split FP32 graph on real bike3 tracker crops. The maximum absolute differences were 0.0000019 for logits and 0.000042 for box distances. A 10-frame simulator GUI and headless run for person8_2 produced identical boxes and IoUs.

## Zero 3W deployment and profiling

Copy the three runner source files (`rknn_nanotrack.py`, `nanotrack_models.py`, and `uav_data.py`), the pinned NanoTracker checkout, the dataset, and the selected model directory to the board. Use a Radxa image with the RK3566 NPU enabled. Install the ARM64 Toolkit-Lite2 wheel matching the board's Python and runtime, plus NumPy, Pillow, and OpenCV. A headless OpenCV build is sufficient. The x86 project environment is only needed on the conversion host.

```sh
export PYTHONPATH="$PWD/../nano_tracker/src${PYTHONPATH:+:$PYTHONPATH}"
python3 rknn_nanotrack.py --engine rk3566 --variant split \
  --model-dir models/nanotrack_split_rk3566 --sequence held-out --repeats 3 \
  --output-dir runs/nanotrack/board-split
```

For INT8 or fused runs, pass the matching variant and directory. Keep the comparison on the same board, power settings, and thermal conditions. Compare board mean IoU to the same ONNX reference used on the host before selecting a candidate.

For per-layer profiling, connect the board to the x86 Toolkit2 host using Rockchip's configured device connection (`adb devices` should list one board). Run a short, separate device profiling session. This initializes the target with `perf_debug=True` and calls `eval_perf` for each graph after inference. Use the regular Lite2 run for end-to-end latency. [RKNN Toolkit2 documentation](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/doc)

```sh
uv run rknn-nanotrack --engine rk3566 --profile-device \
  --variant split --sequence bike3 --limit 20 \
  --output-dir runs/nanotrack/device-profile
```

Toolkit2 simulator mode requires loading ONNX and building each graph in the same process. Loading a precompiled RKNN file into the simulator and calling `eval_perf` there both failed with explicit unsupported-operation errors. No physical board was attached for this benchmark.
