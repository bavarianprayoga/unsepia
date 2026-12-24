"""Export a fine-tuned checkpoint to the ONNX file web/worker.js loads (fixed 512x512 input).

Weights are stored as int8 to keep the download small (56 MB instead of 220), but every calculation runs in float32.
A float16 model won't load on GPUs without the shader-f16 feature, and it loses accuracy on hardware that has it.

Usage: python export_onnx.py finetuned.pt ../web/model.onnx
"""
import sys

import numpy as np
import onnx
import onnxruntime
import torch
from ddcolor import DDColor
from onnx import TensorProto, helper, numpy_helper

weights, target = sys.argv[1:]

model = DDColor(encoder_name="convnext-t", input_size=(512, 512), num_output_channels=2, last_norm="Spectral",
                num_queries=100, num_scales=3, dec_layers=9)
state = torch.load(weights, map_location="cpu", weights_only=True)
model.load_state_dict(state.get("params", state))
model.eval()
for module in model.modules():  # bake the spectral norm division into the weights, so it isn't redone for every photo
    if hasattr(module, "weight_orig"):
        torch.nn.utils.remove_spectral_norm(module)

ramp = torch.linspace(0, 1, 512).repeat(512, 1)
sample = (ramp * ramp.T).expand(1, 3, 512, 512).contiguous()
with torch.no_grad():
    expected = model(sample).numpy()
    torch.onnx.export(model, (sample,), target, opset_version=17, input_names=["input"], output_names=["output"], dynamo=False)

graph = onnx.load(target)
nodes, tensors = [], []
for tensor in graph.graph.initializer:
    if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) <= 1024:
        tensors.append(tensor)
        continue
    name, values = tensor.name, numpy_helper.to_array(tensor)
    scale = np.abs(values).max(axis=tuple(range(1, values.ndim)), keepdims=True) / 127  # one scale per output channel
    scale[scale == 0] = 1
    tensors += [numpy_helper.from_array(np.round(values / scale).astype(np.int8), name + "_int8"),
                numpy_helper.from_array(scale.astype(np.float32), name + "_scale")]
    nodes += [helper.make_node("Cast", [name + "_int8"], [name + "_float"], to=TensorProto.FLOAT),
              helper.make_node("Mul", [name + "_float", name + "_scale"], [name])]
nodes += graph.graph.node
del graph.graph.node[:], graph.graph.initializer[:]
graph.graph.node.extend(nodes)
graph.graph.initializer.extend(tensors)
onnx.checker.check_model(graph)
onnx.save(graph, target)

actual = onnxruntime.InferenceSession(target, providers=["CPUExecutionProvider"]).run(None, {"input": sample.numpy()})[0]
error = np.abs(actual - expected).mean()
print(f"{target}: average color difference from PyTorch is {error:.2f} (visible from about 2)")
if error > 1:
    sys.exit("The export changed the colors. Don't ship this file.")
