---
layout: gallery-item
title: "QKerasV3: Quantization-Aware Training with Keras 3 for hls4ml"
summary: >-
  QKerasV3 is a Keras 3–compatible continuation of QKeras. This post describes
  its current status, including supported layers and known limitations, and
  walks through training a 6-bit model for LHC jet tagging and converting it
  with hls4ml.
submitter: Marius Snella Köppel
domain: QAT
image: https://koeppel123.de/assets/img/qkeras-logo-1400.webp
image_alt: QKerasV3 provides quantized layers for the Keras 3 ecosystem
affiliation: ETH Zurich
tools_used:
  - hls4ml
  - QKeras
tags:
  - Quantization-aware training
review_status: draft
---
QKeras has been the main Keras-based library for quantization-aware training (QAT) in the hls4ml community. With Keras 3, the Keras API was rewritten around a backend-independent `keras.ops` interface and a new serialization format. Existing QKeras models were no longer compatible, and the established QKeras → hls4ml workflow stopped working with current TensorFlow versions.

QKerasV3 addresses this. The quantized layers were reimplemented against the Keras 3 API while keeping the quantization semantics that hls4ml relies on. This post covers:

1. the current status of QKerasV3,
2. a step-by-step example from training to synthesis.

<div class="row justify-content-sm-center">
    <div class="col-sm-10 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="/images/tools/qkeras-logo-1400.webp" title="QKerasV3 Logo" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    QKerasV3 provides quantized layers for the Keras 3 ecosystem.
</div>

---

## 1. Current status

### Multi-backend support

Because QKerasV3 is built on `keras.ops`, the same model definition can be trained with the TensorFlow, JAX or PyTorch backend. The backend is selected with the `KERAS_BACKEND` environment variable before Keras is imported; TensorFlow is the default.

### hls4ml integration

hls4ml v1.2 added a frontend for Keras 3, and v1.4.0 added support for QKerasV3 models to it. Unlike the Keras 2 frontend, which parses the serialized JSON representation of a model, the Keras 3 frontend inspects the model object directly. QKerasV3 models are converted with the usual `hls4ml.converters.convert_from_keras_model` call.

### Layer and quantizer support

The table below summarizes the state as of this writing. See the [QKerasV3 documentation](https://qkerasv3.readthedocs.io/) for the up-to-date support matrix.

| Category | Status |
|---|---|
| `QDense`, `QConv1D`, `QConv2D`, `QDepthwiseConv2D`, `QSeparableConv1D/2D`, `QConv1DTranspose/2DTranspose` | supported on all backends |
| `QActivation`, `QAdaptiveActivation` | supported on all backends |
| Quantized RNN layers, `QBidirectional` | supported on all backends |
| `quantized_bits`, `quantized_relu`, `quantized_po2`, quantized `sigmoid`/`tanh`, binary and ternary quantizers | supported on all backends |
| `QAveragePooling2D` | partial on PyTorch (asymmetric `"same"` padding not available for all shapes) |
| `QOctaveConv2D` | partial on JAX and PyTorch |
| `QBatchNormalization`, `QConv2DBatchnorm` | experimental |
| Magnitude pruning (`qkeras.pruning`) | supported on all backends since v1.3.0, except for recurrent layers |
| AutoQKeras | not included in QKerasV3; see [qlearn](https://github.com/makoeppel/qlearn) for automatic quantization |
| Export to QONNX | not available |

The following Keras 3 layers and activations have no quantized counterpart yet: `MultiHeadAttention`, `GroupQueryAttention`, `ConvLSTM1D/2D/3D`, `LayerNormalization`, `GroupNormalization`, `RMSNormalization`, `PReLU`, `ELU`, `LeakyReLU`, `AlphaDropout`, `GaussianNoise`, `GaussianDropout`, and the `mish`, `swish`, `gelu`, `exponential` and `silu` activations.

<!-- TODO: add install command and current version (pip package name). -->

---

## 2. Tutorial: LHC jet tagging

We use the [hls4ml LHC jet dataset](https://openml.org/search?type=data&id=42468) introduced by [Duarte et al. (2018)](https://arxiv.org/abs/1804.06913). Jets are collimated sprays of particles produced in proton–proton collisions at the LHC. Identifying their origin is a typical task for the LHC trigger systems, which have to make decisions within a few microseconds. Each jet is described by 16 high-level substructure observables and belongs to one of five classes: gluon (`g`), light quark (`q`), W boson (`w`), Z boson (`z`) or top quark (`t`).

We train two models with the same architecture:

1. a floating-point (FP32) Keras 3 baseline,
2. a 6-bit quantized model using QKerasV3,

and then convert the quantized model with hls4ml.

### Step 1: Data preparation

```python
import os
os.environ['KERAS_BACKEND'] = 'tensorflow'

import numpy as np
import tensorflow as tf
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

np.random.seed(0)
tf.random.set_seed(seed=0)

data = fetch_openml('hls4ml_lhc_jets_hlf')
X, y = data['data'], data['target']

le = LabelEncoder()
y = np.eye(5)[le.fit_transform(y)]

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_val = scaler.fit_transform(X_train_val)
X_test = scaler.transform(X_test)
```

The backend could equally be set to `'jax'` or `'torch'`; the remaining code is unchanged. The hls4ml conversion in Step 4 is independent of the training backend.

<!-- TODO: confirm that hls4ml conversion has been tested with JAX- and PyTorch-trained models. -->

### Step 2: FP32 baseline

```python
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import Adam

baseline_model = Sequential([
    Input(shape=(16,)),
    Dense(64, name='fc1', activation='relu'),
    Dense(32, name='fc2', activation='relu'),
    Dense(32, name='fc3', activation='relu'),
    Dense(5, name='output', activation='softmax'),
])

baseline_model.compile(optimizer=Adam(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
baseline_model.fit(X_train_val, y_train_val, batch_size=1024, epochs=20, validation_split=0.25, shuffle=True)

os.makedirs('../models', exist_ok=True)
baseline_model.save('../models/keras_baseline.keras')
```

An accuracy of about 75% is expected. Some classes, in particular gluon and light-quark jets, are physically similar and hard to separate.

### Step 3: Quantized model with QKerasV3

Applying post-training quantization to the baseline degrades accuracy noticeably below about 8 bits. With QAT, the quantization is part of the forward pass during training, so the network can adapt to it. We replace `Dense` with `QDense` and the activations with `QActivation`, quantizing weights, biases and activations to 6 bits:

```python
from keras.layers import Activation
from qkeras.qlayers import QDense, QActivation
from qkeras.quantizers import quantized_bits, quantized_relu

def qdense(units, name):
    return QDense(
        units,
        name=name,
        kernel_quantizer=quantized_bits(6, 0, alpha=1),
        bias_quantizer=quantized_bits(6, 0, alpha=1),
    )

quantized_model = Sequential([
    Input(shape=(16,)),
    qdense(64, 'fc1'), QActivation(quantized_relu(6), name='relu1'),
    qdense(32, 'fc2'), QActivation(quantized_relu(6), name='relu2'),
    qdense(32, 'fc3'), QActivation(quantized_relu(6), name='relu3'),
    qdense(5, 'output'),
    Activation('softmax', name='softmax'),
])

quantized_model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
quantized_model.fit(X_train_val, y_train_val, batch_size=1024, epochs=30, validation_split=0.25, shuffle=True)
quantized_model.save('../models/qkeras_6bit.keras')
```

`quantized_bits(6, 0, alpha=1)` defines a signed 6-bit fixed-point quantizer with zero integer bits (excluding the sign) and a fixed scale of 1, so the quantized values map directly onto `ap_fixed<6,1>` in hls4ml. The final softmax is left unquantized; hls4ml implements it with lookup tables configured in the next step.

<!-- TODO: confirm the .keras format and the custom-object handling when reloading (e.g. whether load_model needs custom_objects). -->

### Step 4: Conversion with hls4ml

```python
import hls4ml

config = hls4ml.utils.config_from_keras_model(quantized_model, granularity='name', backend='Vitis')
config['LayerName']['softmax']['exp_table_t'] = 'ap_fixed<18,8>'
config['LayerName']['softmax']['inv_table_t'] = 'ap_fixed<18,4>'

hls_model = hls4ml.converters.convert_from_keras_model(
    quantized_model,
    hls_config=config,
    backend='Vitis',
    output_dir='../hls4ml_prjs/hls4ml_prj_qkerasv3',
    part='xcu200-fsgd2104-2-e',
)
hls_model.compile()
```

With `granularity='name'`, hls4ml takes the precision of each layer from its QKerasV3 quantizers. Inspect the configuration to check this:

```python
import pprint
pprint.pprint(config)
```

### Step 5: Compare accuracies

```python
from sklearn.metrics import accuracy_score

X_test_c = np.ascontiguousarray(X_test)
y_ref = baseline_model.predict(X_test_c)
y_q = quantized_model.predict(X_test_c)
y_hls = hls_model.predict(X_test_c)

y_true = np.argmax(y_test, axis=1)
print('Accuracy baseline:  {:.4f}'.format(accuracy_score(y_true, np.argmax(y_ref, axis=1))))
print('Accuracy QKerasV3:  {:.4f}'.format(accuracy_score(y_true, np.argmax(y_q, axis=1))))
print('Accuracy hls4ml:    {:.4f}'.format(accuracy_score(y_true, np.argmax(y_hls, axis=1))))
```

The QKerasV3 and hls4ml accuracies should agree closely. Compared to the baseline, a small drop is expected.

<!-- TODO: insert the measured accuracies. -->

### Step 6: Synthesis

```python
hls_model.build(csim=False)
hls4ml.report.read_vivado_report('../hls4ml_prjs/hls4ml_prj_qkerasv3')
```

With 6-bit weights and activations, the multiplications are narrow enough that they are typically implemented in LUTs rather than DSP slices, which reduces DSP usage substantially compared to a model at 16-bit precision.

The resource numbers reported after C-synthesis are estimates from Vitis HLS and often overestimate LUT usage considerably. For reliable numbers, run Vivado logic synthesis (this takes about 10–20 minutes for this model):

```python
hls_model.build(reset=False, csim=False, vsynth=True)
hls4ml.report.read_vivado_report('../hls4ml_prjs/hls4ml_prj_qkerasv3')
```

<!-- TODO: add resource and latency numbers. -->

---

## Summary

QKerasV3 restores the QKeras → hls4ml workflow for Keras 3. The common layers and quantizers are supported on all three Keras backends, and hls4ml ≥ 1.4.0 converts the models directly. Attention and normalization layers and QONNX export are not available yet. Feedback and contributions are welcome on GitHub.

<!-- TODO: add link to the QKerasV3 repository. -->

---

### Further reading

* Coelho Jr., Kuusela, Zhuang et al., *"Ultra Low-latency, Low-area Inference Accelerators using Heterogeneous Deep Quantization with QKeras and hls4ml"*, Nature Machine Intelligence 3, 675 (2021), [arXiv:2006.10159](https://arxiv.org/abs/2006.10159)
* Duarte, Han, Harris et al., *"Fast inference of deep neural networks in FPGAs for particle physics"*, JINST 13 P07027 (2018), [arXiv:1804.06913](https://arxiv.org/abs/1804.06913)
* *"hls4ml: A Flexible, Open-Source Platform for Deep Learning Acceleration on Reconfigurable Hardware"*, [arXiv:2512.01463](https://arxiv.org/abs/2512.01463)
* [QKerasV3 documentation](https://qkerasv3.readthedocs.io/)
* hls4ml documentation: [Keras frontend](https://fastmachinelearning.org/hls4ml/frontend/keras.html)
