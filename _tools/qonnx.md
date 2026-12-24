---
layout: gallery-item
title: "QONNX: Deploying Quantized ONNX Models with hls4ml"
summary: >-
  QONNX extends ONNX with a small set of operators to represent quantization at
  arbitrary bit widths. This post explains the format, how hls4ml ingests it,
  and walks through a complete example: training a 6-bit model with Brevitas,
  exporting it to QONNX and converting it with hls4ml for the LHC jet tagging task.
submitter: Marius Snella Köppel
domain: QAT
image: https://xilinx.github.io/finn/img/TFC_1W2A.onnx.png
image_alt: Netron view of the TFC-w1a2 model in QONNX, with Quant and BipolarQuant nodes
affiliation: ETH Zurich
tools_used:
  - hls4ml
  - QONNX
  - Brevitas
tags:
  - Quantization-aware training
  - QONNX
review_status: draft
---
Quantization-aware training (QAT) is the standard way to obtain low-precision networks for FPGA and ASIC deployment with hls4ml. The trained model has to be passed from the training framework to the hardware compiler, and ideally this should not depend on a specific framework. QONNX provides such an exchange format based on ONNX.

This post covers:

1. what QONNX is and which tools produce and consume it,
2. how hls4ml handles QONNX models and which restrictions apply,
3. a step-by-step example from training to synthesis.

---

## 1. The QONNX format

ONNX on its own can describe quantized networks, but its standard operators (`QuantizeLinear`, `DequantizeLinear`, `QLinearConv`, ...) are built around 8-bit integers. QONNX ([Pappalardo et al., 2022](https://arxiv.org/abs/2206.07527)) extends ONNX with three custom operators to describe uniform quantization at arbitrary bit widths:

| Operator | Purpose |
|---|---|
| `Quant` | Uniform quantization with a given `scale`, `zeropt` and `bitwidth`, plus flags for signedness, narrow range and rounding mode. The output stays in floating point (fused quantize–dequantize). |
| `BipolarQuant` | Binary quantization to {-1, +1}. |
| `Trunc` | Truncation of least significant bits, e.g. after average pooling. |

Because the output of `Quant` is a (quantized) floating-point tensor, the rest of the graph can use standard ONNX operators such as `MatMul`, `Conv` or `Relu`. The graph therefore remains executable with ordinary ONNX tooling plus the QONNX custom-op implementations, which is useful for validation.

<figure>
    <img src="https://xilinx.github.io/finn/img/TFC_1W2A.onnx.png" alt="Netron view of the TFC-w1a2 model in QONNX" class="img-fluid rounded" loading="lazy">
    <figcaption>
        Part of the TFC-w1a2 model (1-bit weights, 2-bit activations) in QONNX, viewed in Netron.
        The input activations pass through a <code>Quant</code> node before the <code>MatMul</code>;
        the binary weights are described by <code>BipolarQuant</code> nodes.
        Image: <a href="https://xilinx.github.io/finn/2021/11/03/qonnx-and-finn.html">FINN project</a>.
    </figcaption>
</figure>

Note that this particular model uses `BipolarQuant` for its weights, which hls4ml supports since v1.2.0 (see Section 2). It can also be processed with FINN.

QONNX is a joint effort of the hls4ml and FINN teams together with the Brevitas developers. The `qonnx` Python package provides:

- `ModelWrapper`, a convenience wrapper around an ONNX `ModelProto`,
- graph transformations, including *cleaning* (constant folding, shape inference, readable node names) and conversion to a channels-last layout,
- `execute_onnx`, a reference executor that can also return intermediate tensors,
- command line tools such as `qonnx-exec` and `qonnx-inference-cost`.

A collection of pre-trained models is available in the [QONNX model zoo](https://github.com/fastmachinelearning/QONNX_model_zoo).

### Producers and consumers

| Framework | Role | Notes |
|---|---|---|
| Brevitas (PyTorch) | producer | Native export via `brevitas.export.export_qonnx`. Currently the most widely used route. |
| HAWQ (PyTorch) | producer | QONNX export added in [Campos et al. (2023)](https://arxiv.org/abs/2304.06745). |
| QKeras (Keras 2) | producer | Converter in `qonnx.converters`. It is being moved to a separate repository; until then, `qonnx==0.4` is recommended for it. |
| hls4ml | consumer | QONNX frontend since v1.0. |
| FINN | consumer | Converts QONNX to its own FINN-ONNX dialect. |

<!-- TODO: add QKerasV3 here once a QONNX exporter exists. -->

---

## 2. How hls4ml handles QONNX

Implementing `Quant` nodes literally, as a quantization followed by a dequantization, would not map well to hardware. Instead, the hls4ml QONNX frontend uses a set of optimizer passes that fold the quantization information into the precision of the surrounding layers. In the hls4ml internal representation, the precision is derived from the `Quant` nodes and then enforced.

The practical consequences are:

- `Quant` and, since hls4ml v1.2.0, `BipolarQuant` are supported. `Trunc` is not.
- The `scale`, `zeropt` and `bitwidth` of `Quant` and the `scale` of `BipolarQuant` must be constants. `scale` and `zeropt` do not need to be scalars.
- When `zeropt = 0` and `scale` is a scalar power of two, the quantizer maps directly onto `ap_fixed` / `ac_fixed` types. This is the most robust case.
- Other configurations need explicit scaling/unscaling in the generated design and are more likely to fail. Not every legal QONNX model can be parsed or synthesized.
- The graph must be cleaned and converted to channels-last before conversion (Step 5 below).

When training with Brevitas for hls4ml, it is therefore advisable to use the *fixed-point* quantizers (power-of-two scales), as in the example below.

---

## 3. Tutorial: from Brevitas to hls4ml

We build a 6-bit classifier for the [hls4ml LHC jet dataset](https://openml.org/search?type=data&id=42468) ([Duarte et al., 2018](https://arxiv.org/abs/1804.06913)). Each jet is described by 16 high-level substructure observables and belongs to one of five classes: gluon (`g`), light quark (`q`), W boson (`w`), Z boson (`z`) or top quark (`t`). The architecture is a small fully connected network, 16 → 64 → 32 → 32 → 5.

### Requirements

```bash
pip install torch brevitas qonnx hls4ml scikit-learn
```

Synthesis additionally requires Vitis HLS.

<!-- TODO: pin the exact versions used for testing (torch, brevitas, qonnx, hls4ml). -->

### Step 1: Data preparation

```python
import os
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

np.random.seed(0)

data = fetch_openml('hls4ml_lhc_jets_hlf')
X, y = data['data'], data['target']

le = LabelEncoder()
y = np.eye(5)[le.fit_transform(y)]

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_val = scaler.fit_transform(X_train_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)
```

### Step 2: Define the quantized model in Brevitas

Input, weights and activations are quantized to 6 bits. The `*FixedPoint` quantizers restrict the scale factors to powers of two, which hls4ml maps directly onto fixed-point types.

```python
import torch
import torch.nn as nn
import brevitas.nn as qnn
from brevitas.quant import (
    Int8ActPerTensorFixedPoint,
    Int8WeightPerTensorFixedPoint,
    Uint8ActPerTensorFixedPoint,
)

BITS = 6

class JetTagger(nn.Module):
    def __init__(self, bits=BITS):
        super().__init__()
        self.inp = qnn.QuantIdentity(act_quant=Int8ActPerTensorFixedPoint, bit_width=bits)

        self.fc1 = qnn.QuantLinear(16, 64, bias=True,
                                   weight_quant=Int8WeightPerTensorFixedPoint, weight_bit_width=bits)
        self.relu1 = qnn.QuantReLU(act_quant=Uint8ActPerTensorFixedPoint, bit_width=bits)

        self.fc2 = qnn.QuantLinear(64, 32, bias=True,
                                   weight_quant=Int8WeightPerTensorFixedPoint, weight_bit_width=bits)
        self.relu2 = qnn.QuantReLU(act_quant=Uint8ActPerTensorFixedPoint, bit_width=bits)

        self.fc3 = qnn.QuantLinear(32, 32, bias=True,
                                   weight_quant=Int8WeightPerTensorFixedPoint, weight_bit_width=bits)
        self.relu3 = qnn.QuantReLU(act_quant=Uint8ActPerTensorFixedPoint, bit_width=bits)

        self.out = qnn.QuantLinear(32, 5, bias=True,
                                   weight_quant=Int8WeightPerTensorFixedPoint, weight_bit_width=bits)

    def forward(self, x):
        x = self.inp(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.relu3(self.fc3(x))
        return self.out(x)  # logits; softmax is applied in the loss
```

Two remarks:

- The biases are left unquantized. In the exported graph they appear as floating-point constants, and hls4ml assigns them the default precision from the configuration. For fully specified bias precision, add a `bias_quant` to each `QuantLinear`.
- The network returns logits. For classification on hardware the `argmax` is sufficient, so no softmax is exported.

### Step 3: Train

```python
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)

X_t = torch.from_numpy(X_train_val)
y_t = torch.from_numpy(np.argmax(y_train_val, axis=1)).long()

n_val = len(X_t) // 4
train_ds = TensorDataset(X_t[n_val:], y_t[n_val:])
val_ds = TensorDataset(X_t[:n_val], y_t[:n_val])
train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=4096)

model = JetTagger()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(30):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            correct += (model(xb).argmax(dim=1) == yb).sum().item()
    print(f'epoch {epoch:2d}  val. accuracy {correct / len(val_ds):.4f}')
```

An accuracy of roughly 75% is expected for this dataset; gluon and light-quark jets in particular are physically similar and hard to separate.

<!-- TODO: insert the measured accuracy after running the tutorial. -->

### Step 4: Export to QONNX

```python
from brevitas.export import export_qonnx

os.makedirs('../models', exist_ok=True)
model.eval()
export_qonnx(model, input_t=torch.randn(1, 16), export_path='../models/jet_tagger_qonnx.onnx')
```

The exported file can be inspected with [Netron](https://netron.app). There should be a `Quant` node on every weight tensor and after every `Relu`, each with constant `scale`, `zeropt` and `bitwidth` inputs.

### Step 5: Clean the graph

```python
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.cleanup import cleanup_model
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
from qonnx.transformation.gemm_to_matmul import GemmToMatMul

qonnx_model = ModelWrapper('../models/jet_tagger_qonnx.onnx')
qonnx_model = cleanup_model(qonnx_model)
qonnx_model = qonnx_model.transform(ConvertToChannelsLastAndClean())
qonnx_model = qonnx_model.transform(GemmToMatMul())
qonnx_model = cleanup_model(qonnx_model)
qonnx_model.save('../models/jet_tagger_qonnx_clean.onnx')
```

What each step does:

- `cleanup_model` performs shape inference and constant folding, and gives the nodes readable names.
- `ConvertToChannelsLastAndClean` converts the graph to the channels-last layout used by hls4ml. For a purely dense model this has no effect, but it is required as soon as convolutions are present, so it is good practice to always include it.
- `GemmToMatMul` splits `Gemm` nodes into `MatMul` and `Add`, the form hls4ml expects.
- The final `cleanup_model` removes leftovers from the previous transformations.

The same steps are available from the command line:

```bash
qonnx-cleanup jet_tagger_qonnx.onnx
qonnx-to-channels-last jet_tagger_qonnx_clean.onnx
qonnx-cleanup jet_tagger_qonnx_clean_channels_last.onnx
```

### Step 6: Validate the QONNX graph

Before converting, check that the cleaned graph reproduces the PyTorch model. `execute_onnx` runs the graph including the QONNX custom operators:

```python
from qonnx.core.onnx_exec import execute_onnx

inp_name = qonnx_model.graph.input[0].name
out_name = qonnx_model.graph.output[0].name

n_check = 1000
y_qonnx = np.concatenate([
    execute_onnx(qonnx_model, {inp_name: X_test[i:i + 1]})[out_name]
    for i in range(n_check)
])

with torch.no_grad():
    y_torch = model(torch.from_numpy(X_test[:n_check])).numpy()

print('max. abs. difference:', np.max(np.abs(y_qonnx - y_torch)))
```

The differences should be at the level of floating-point rounding. With `return_full_exec_context=True`, `execute_onnx` returns all intermediate tensors, which helps to locate a mismatch layer by layer.

### Step 7: Convert with hls4ml

```python
import hls4ml

config = hls4ml.utils.config.config_from_onnx_model(
    qonnx_model,
    granularity='name',
    backend='Vitis',
    default_precision='fixed<16,6>',
)

hls_model = hls4ml.converters.convert_from_onnx_model(
    qonnx_model,
    output_dir='../hls4ml_prjs/hls4ml_prj_qonnx',
    io_type='io_parallel',
    backend='Vitis',
    part='xcu200-fsgd2104-2-e',
    hls_config=config,
)
hls_model.compile()
```

For QONNX models, `granularity='name'` is required (unlike the Keras frontend, where it is optional). The precisions taken from the `Quant` nodes are enforced; `default_precision` applies only to tensors without quantization information, such as the unquantized biases and the accumulators. Print the configuration to check that the 6-bit precisions were picked up:

```python
import pprint
pprint.pprint(config)
```

### Step 8: Compare accuracies

```python
from sklearn.metrics import accuracy_score

with torch.no_grad():
    y_torch = model(torch.from_numpy(X_test)).numpy()
y_hls = hls_model.predict(np.ascontiguousarray(X_test))

y_true = np.argmax(y_test, axis=1)
print('Accuracy Brevitas: {:.4f}'.format(accuracy_score(y_true, np.argmax(y_torch, axis=1))))
print('Accuracy hls4ml:   {:.4f}'.format(accuracy_score(y_true, np.argmax(y_hls, axis=1))))
```

The two numbers should agree closely. A larger gap usually points to an accumulator or bias precision that is too narrow; increase the precision of the affected layer in `config['LayerName']` and recompile.

<!-- TODO: insert the measured accuracies. -->

### Step 9: Synthesis

```python
hls_model.build(csim=False)
hls4ml.report.read_vivado_report('../hls4ml_prjs/hls4ml_prj_qonnx')
```

The resource numbers reported after C-synthesis are estimates and often overestimate LUT usage considerably. For reliable numbers, run Vivado logic synthesis:

```python
hls_model.build(reset=False, csim=False, vsynth=True)
hls4ml.report.read_vivado_report('../hls4ml_prjs/hls4ml_prj_qonnx')
```

<!-- TODO: add resource and latency numbers. -->

---

## Summary

QONNX gives a framework-independent, inspectable representation of a quantized network that can be consumed by both hls4ml and FINN. The workflow consists of exporting from the training framework, cleaning the graph with the `qonnx` utilities, validating it with `execute_onnx`, and converting it with `convert_from_onnx_model`. For robust conversion, use power-of-two scales with zero offset.

Issues and feature requests are welcome on [hls4ml](https://github.com/fastmachinelearning/hls4ml) and [qonnx](https://github.com/fastmachinelearning/qonnx).

---

### Further reading

* Pappalardo, Umuroglu, Blott, Mitrevski et al., *"QONNX: Representing Arbitrary-Precision Quantized Neural Networks"*, 4th Workshop on Accelerated Machine Learning (2022), [arXiv:2206.07527](https://arxiv.org/abs/2206.07527)
* Campos et al., *"End-to-end codesign of Hessian-aware quantized neural networks for FPGAs"*, [arXiv:2304.06745](https://arxiv.org/abs/2304.06745)
* *"hls4ml: A Flexible, Open-Source Platform for Deep Learning Acceleration on Reconfigurable Hardware"*, [arXiv:2512.01463](https://arxiv.org/abs/2512.01463)
* Duarte, Han, Harris et al., *"Fast inference of deep neural networks in FPGAs for particle physics"*, JINST 13 P07027 (2018), [arXiv:1804.06913](https://arxiv.org/abs/1804.06913)
* hls4ml documentation: [QONNX frontend](https://fastmachinelearning.org/hls4ml/advanced/qonnx.html)
