# NanoTrack V3 model notice

These ONNX and RKNN artifacts are derived from the NanoTrack V3 models published by [HonglinChu/SiamTrackers](https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack), under the [Apache License 2.0](NanoTrack-LICENSE).

The source checkout changed the backbone's spatial metadata to permit 127×127 template and 255×255 search crops. This repository exports static graphs for RK3566, fuses the search backbone and head in the fused variants, and applies INT8 quantization in the INT8 variants. See the [conversion documentation](../NANOTRACK_RK3566.md) and [car benchmark](../NANOTRACK_CAR_BENCHMARK.md).
