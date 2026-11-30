"""Compile and run NanoTrack graphs for RK3566."""
from pathlib import Path

import numpy as np

TEMPLATE = (1, 96, 8, 8)
SEARCH = (1, 96, 16, 16)
BACKBONE = "nanotrack_backbone"
HEAD = "nanotrack_head"


def fuse(source, output):
    import onnx
    from onnx import compose, shape_inference

    backbone = onnx.load(source / f"{BACKBONE}.onnx")
    for dim, size in zip(backbone.graph.input[0].type.tensor_type.shape.dim, (1, 3, 255, 255)):
        dim.dim_value = size
    for dim, size in zip(backbone.graph.output[0].type.tensor_type.shape.dim, SEARCH):
        dim.dim_value = size
    head = onnx.load(source / f"{HEAD}.onnx")
    # Compatibility is checked by ONNX compose, including common opset versions.
    model = compose.merge_models(backbone, head, [("output", "input2")], prefix1="search_", prefix2="head_")
    onnx.checker.check_model(model)
    onnx.save(shape_inference.infer_shapes(model), output)


class Models:
    def __init__(self, engine, source, artifacts, variant, calibration=None, profile=False, native_nhwc=False):
        self.engine = engine
        self.fused = variant in ("fused", "fused-int8")
        self.native_nhwc = native_nhwc
        self.sessions = {}
        self.inputs = {}
        self.timings = {}
        self.profile = profile
        if engine == "simulator":
            artifacts.mkdir(parents=True, exist_ok=True)
        fused_path = artifacts / "search_head.onnx"
        if self.fused and engine != "rk3566":
            artifacts.mkdir(parents=True, exist_ok=True)
            fuse(source, fused_path)
        specs = [
            ("template", source / f"{BACKBONE}.onnx", ["input"], [(1, 3, 127, 127)]),
            ("search", source / f"{BACKBONE}.onnx", ["input"], [(1, 3, 255, 255)]),
            ("head", source / f"{HEAD}.onnx", ["input1", "input2"], [TEMPLATE, SEARCH]),
        ]
        if self.fused:
            specs[1:] = [("fused", fused_path, ["search_input", "head_input1"], [(1, 3, 255, 255), TEMPLATE])]
        try:
            for key, path, names, shapes in specs:
                self.inputs[key] = names
                artifact = artifacts / f"{key}.rknn"
                if engine == "onnx":
                    import onnxruntime as ort

                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 1
                    self.sessions[key] = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                    continue
                if engine == "rk3566" and not profile:
                    from rknnlite.api import RKNNLite

                    session = RKNNLite()
                else:
                    from rknn.api import RKNN

                    session = RKNN()
                self.sessions[key] = session
                if engine == "simulator":
                    quantize = (variant, key) in (("int8", "search"), ("fused-int8", "fused"))
                    if quantize and (calibration is None or not calibration.is_file()):
                        raise ValueError("Quantization requires a calibration list")
                    self.check(session.config(target_platform="rk3566"), key, "config")
                    self.check(session.load_onnx(model=str(path), inputs=names, input_size_list=[list(shape) for shape in shapes]), key, "load ONNX")
                    self.check(session.build(do_quantization=quantize, dataset=str(calibration) if quantize else None), key, "build")
                    self.check(session.export_rknn(str(artifact)), key, "export")
                else:
                    self.check(session.load_rknn(str(artifact)), key, "load RKNN")
                status = session.init_runtime(target="rk3566", perf_debug=True) if profile else session.init_runtime()
                self.check(status, key, "init")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(status, key, operation):
        if status != 0:
            raise RuntimeError(f"{key}: {operation} failed ({status})")

    def close(self):
        if self.engine != "onnx":
            for session in reversed(list(self.sessions.values())):
                session.release()
        self.sessions.clear()

    def run(self, key, *values):
        from time import perf_counter

        start = perf_counter()
        if self.native_nhwc:
            values = [np.ascontiguousarray(value.transpose(0, 2, 3, 1), dtype=np.float32) for value in values]
        else:
            values = [np.ascontiguousarray(value, dtype=np.float32) for value in values]
        session = self.sessions[key]
        if self.engine == "onnx":
            outputs = session.run(None, dict(zip(self.inputs[key], values, strict=True)))
        elif self.native_nhwc:
            outputs = session.inference(inputs=values, data_format=["nhwc"] * len(values))
        else:
            outputs = session.inference(inputs=values, data_format=["nchw"] * len(values))
        self.timings[key] = perf_counter() - start
        shapes = {"template": [TEMPLATE], "search": [SEARCH], "head": [(1, 2, 15, 15), (1, 4, 15, 15)]}
        if outputs is None or [o.shape for o in outputs] != shapes["head" if key == "fused" else key]:
            raise RuntimeError(f"{key}: unexpected inference outputs")
        if not all(np.isfinite(output).all() for output in outputs):
            raise RuntimeError(f"{key}: non-finite output")
        return outputs

    def backbone(self, image):
        if image.shape[-1] == 127:
            return self.run("template", image)[0]
        return image if self.fused else self.run("search", image)[0]

    def head(self, template, search):
        return self.run("fused", search, template) if self.fused else self.run("head", template, search)
