"""Write the runtime's test models, all with the Contract 2 signature.

uv run python runtime/tools/make_models.py identity <out.onnx>
uv run python runtime/tools/make_models.py standin <out.onnx>   # random weights, realistic size
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BINS = 481
OPSET = 17


def tensor_info(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def build(nodes, weights, state_size):
    graph = helper.make_graph(
        nodes,
        "denoiser",
        [tensor_info("spec", [1, BINS, 2]), tensor_info("state", [1, state_size])],
        [tensor_info("enh", [1, BINS, 2]), tensor_info("state_out", [1, state_size])],
        [numpy_helper.from_array(value, name) for name, value in weights.items()],
    )
    opset = [helper.make_opsetid("", OPSET)]
    model = helper.make_model(graph, opset_imports=opset, ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model


def identity():
    nodes = [
        helper.make_node("Identity", ["spec"], ["enh"]),
        helper.make_node("Identity", ["state"], ["state_out"]),
    ]
    return build(nodes, {}, 1)


def standin():
    """Log-power bands, three causal convolutions, one GRU, sigmoid mask."""
    rng = np.random.default_rng(0)
    weights, nodes = {}, []

    def node(op, inputs, outputs, **attributes):
        nodes.append(helper.make_node(op, inputs, outputs, **attributes))

    def weight(name, shape, fan_in):
        scale = 1.0 / np.sqrt(fan_in)
        weights[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
        return name

    def constant(name, values, dtype=np.int64):
        weights[name] = np.array(values, dtype=dtype)
        return name

    def dense(prefix, source, inputs, outputs):
        w = weight(f"{prefix}_w", (inputs, outputs), inputs)
        b = weight(f"{prefix}_b", (outputs,), outputs)
        node("Gemm", [source, w, b], [prefix])

    bands, hidden = 64, 160
    convs = [(1, 16, 64, 1), (16, 16, 64, 2), (16, 24, 32, 2)]  # in, out, freq, stride
    state_sizes = [2 * c_in * freq for c_in, _, freq, _ in convs] + [hidden]
    state_size = sum(state_sizes)
    node("Split", ["state", constant("sizes", state_sizes)], ["s0", "s1", "s2", "h"], axis=1)

    node("Mul", ["spec", "spec"], ["squared"])
    node("ReduceSum", ["squared", constant("last", [2])], ["power"], keepdims=0)
    node("Add", ["power", constant("eps", 1e-6, np.float32)], ["power_eps"])
    node("Log", ["power_eps"], ["log_power"])
    node("Mul", ["log_power", constant("gain", 0.1, np.float32)], ["features"])
    dense("bands", "features", BINS, bands)

    node("Reshape", ["bands", constant("band_shape", [1, 1, 1, bands])], ["x0"])
    for i, (c_in, c_out, freq, stride) in enumerate(convs):
        shape = constant(f"past_shape{i}", [1, c_in, 2, freq])
        node("Reshape", [f"s{i}", shape], [f"past{i}"])
        node("Concat", [f"past{i}", f"x{i}"], [f"window{i}"], axis=2)
        starts, ends, axes = (
            constant(f"st{i}", [1]),
            constant(f"en{i}", [3]),
            constant(f"ax{i}", [2]),
        )
        node("Slice", [f"window{i}", starts, ends, axes], [f"tail{i}"])
        node("Reshape", [f"tail{i}", constant(f"flat{i}", [1, -1])], [f"s{i}_out"])
        w = weight(f"conv{i}_w", (c_out, c_in, 3, 3), c_in * 9)
        b = weight(f"conv{i}_b", (c_out,), c_out)
        node(
            "Conv",
            [f"window{i}", w, b],
            [f"conv{i}"],
            kernel_shape=[3, 3],
            strides=[1, stride],
            pads=[0, 1, 0, 1],
        )
        node("Relu", [f"conv{i}"], [f"x{i + 1}"])
    node("Reshape", ["x3", constant("conv_flat", [1, -1])], ["encoded"])
    dense("squeeze", "encoded", 24 * 16, 128)
    node("Relu", ["squeeze"], ["squeezed"])

    node("Reshape", ["squeezed", constant("seq_shape", [1, 1, 128])], ["seq"])
    node("Reshape", ["h", constant("h_shape", [1, 1, hidden])], ["h_in"])
    w = weight("gru_w", (1, 3 * hidden, 128), 128)
    r = weight("gru_r", (1, 3 * hidden, hidden), hidden)
    b = weight("gru_b", (1, 6 * hidden), hidden)
    node(
        "GRU",
        ["seq", w, r, b, "", "h_in"],
        ["", "h_next"],
        hidden_size=hidden,
        linear_before_reset=1,
    )
    node("Reshape", ["h_next", constant("h_flat", [1, hidden])], ["h_out"])

    dense("expand", "h_out", hidden, 128)
    node("Relu", ["expand"], ["expanded"])
    dense("logits", "expanded", 128, BINS)
    node("Sigmoid", ["logits"], ["mask"])
    node("Unsqueeze", ["mask", constant("mask_axis", [2])], ["mask_wide"])
    node("Mul", ["spec", "mask_wide"], ["enh"])
    node("Concat", ["s0_out", "s1_out", "s2_out", "h_out"], ["state_out"], axis=1)

    parameters = sum(v.size for v in weights.values() if v.dtype == np.float32)
    print(f"parameters {parameters}, state {state_size}")
    return build(nodes, weights, state_size)


if __name__ == "__main__":
    kind, out = sys.argv[1], Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save({"identity": identity, "standin": standin}[kind](), out)
    print(f"wrote {out}")
