<div align="center">

# Quantum Encoding Atlas

**The comprehensive library for quantum data encodings in machine learning**

[![PyPI version](https://img.shields.io/pypi/v/encoding-atlas.svg)](https://pypi.org/project/encoding-atlas/)
[![Python versions](https://img.shields.io/pypi/pyversions/encoding-atlas.svg)](https://pypi.org/project/encoding-atlas/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://img.shields.io/github/actions/workflow/status/encoding-atlas/quantum-encoding-atlas/ci.yml?branch=master&logo=github&label=CI)](https://github.com/encoding-atlas/quantum-encoding-atlas/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/encoding-atlas/quantum-encoding-atlas/branch/master/graph/badge.svg)](https://codecov.io/gh/encoding-atlas/quantum-encoding-atlas)
[![Documentation](https://img.shields.io/badge/docs-online-blue.svg)](https://encoding-atlas.github.io/quantum-encoding-atlas/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18780936.svg)](https://doi.org/10.5281/zenodo.18780936)
[![Website](https://img.shields.io/badge/Website-live-brightgreen?logo=data:image/png;base64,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)](https://q-encoding-atlas.web.app)

[Documentation](https://encoding-atlas.github.io/quantum-encoding-atlas/) |
[Website](https://q-encoding-atlas.web.app) |
[Tutorials](https://encoding-atlas.github.io/quantum-encoding-atlas/tutorials/) |
[API Reference](https://encoding-atlas.github.io/quantum-encoding-atlas/api/) |
[PyPI](https://pypi.org/project/encoding-atlas/)

</div>

---

## Overview

The **Quantum Encoding Atlas** is the definitive open-source resource for understanding, comparing, and selecting quantum data encodings for machine learning applications.

## Features

- 📊 **16 Encoding Methods** — Comprehensive implementations of all major quantum data encodings
- 🔀 **Multi-Framework Support** — Works seamlessly with PennyLane, Qiskit, and Cirq
- 📈 **Analysis Tools** — Compute expressibility, entanglement capability, and trainability
- 🧪 **Benchmarking Framework** — Systematic comparison infrastructure, with scikit-learn-compatible estimators
- 🧭 **Decision Guide** — Evidence-based encoding recommendations, plus training-free screening on your own data
- 🗺️ **Empirical Atlas** — Query the measured benchmark results (rank, accuracy, expressibility, trainability, …) bundled with the package
- 📉 **Concentration Diagnostics** — Measure whether an encoding's kernel survives to wider circuits, and what it costs in shots
- 📐 **Scaling Sensitivity** — Measure what the feature range costs; for entangling maps it moves accuracy more than the encoding does
- 📚 **Extensive Documentation** — Tutorials, API docs, and theoretical background

## Installation

```bash
pip install encoding-atlas
```

With optional backends:

```bash
# With Qiskit support
pip install encoding-atlas[qiskit]

# With Cirq support
pip install encoding-atlas[cirq]

# With all backends
pip install encoding-atlas[all]

# Development installation
pip install encoding-atlas[dev]
```

## Quick Start

```python
from encoding_atlas import IQPEncoding, AngleEncoding
from encoding_atlas.analysis import compute_expressibility
import numpy as np

# Create encodings
iqp = IQPEncoding(n_features=4, reps=2)
angle = AngleEncoding(n_features=4, rotation='Y')

# Generate circuits (PennyLane by default)
X = np.random.randn(10, 4)
circuit = iqp.get_circuit(X[0])

# Analyze properties
print(f"IQP qubits: {iqp.n_qubits}")
print(f"IQP depth: {iqp.depth}")
print(f"IQP expressibility: {compute_expressibility(iqp, n_samples=500):.4f}")

# Get encoding recommendation
from encoding_atlas.guide import recommend_encoding

rec = recommend_encoding(
    n_features=4,
    n_samples=500,
    task='classification',
    hardware='simulator'
)
print(f"Recommended: {rec.encoding_name}")
print(f"Reason: {rec.explanation}")
```

### Screen encodings on your own data

`recommend_encoding` answers from metadata. Once you have data, screen the
encodings against it — no training, about a second for all 16:

```python
from encoding_atlas.benchmark import get_dataset, evaluate_encoding
from encoding_atlas.guide import screen_encodings

X, y = get_dataset("moons", n_samples=200, seed=0)
result = screen_encodings(X, y, seed=0)

for c in result.top(3):
    print(f"{c.rank}. {c.name:22s} alignment={c.alignment:+.3f}")

# Candidates come back built and ready to train
for c in result.top(3):
    print(c.name, evaluate_encoding(c.encoding, X, y, method="kernel")["mean"])
```

The ranking key is the centered kernel-target alignment, which the benchmark
found tracks kernel accuracy closely at a fixed feature range (Spearman ρ = 0.91
across encodings and datasets at `[0, 2π]`). **Treat the result as a shortlist,
not an oracle**: on the benchmark's eight datasets the top-3 shortlist lands
within 0.001 of the best achievable accuracy, while the single top pick (0.959)
is no better than simply always choosing `angle` (0.956). Screening buys you a
3-encoding shortlist instead of 16, and adapts when your data doesn't resemble
the benchmark's.

Encodings that can't be built at your feature count are reported, not raised:

```python
result.skipped     # {'so2_equivariant': 'ValueError: ... requires n_features=2 ...'}
```

### Choose how to scale your features

Encodings turn numbers into rotation angles, so the range you scale into
changes the kernel's geometry. It is not a minor knob — IQP swings **34
accuracy points** across four ranges, and `[0, 2π]` (a full rotation period)
is the worst of them for every entangling map. The benchmark therefore selects
each encoding's range by nested cross-validation, and the atlas records it:

```python
from encoding_atlas.analysis import recommend_feature_range, scale_to_range

low, high = recommend_feature_range(IQPEncoding(n_features=2, reps=2), X, y, seed=0)
X_scaled = scale_to_range(X, low, high)
```

Search encodings and ranges together by passing `feature_ranges=` to the screener:

```python
from encoding_atlas.analysis import DEFAULT_FEATURE_RANGES

result = screen_encodings(X, y, seed=0, feature_ranges=DEFAULT_FEATURE_RANGES)
print(result.best().name, result.best().feature_range)
```

The measured sensitivity for all 16 encodings ships with the package, including
how far the expressibility-versus-accuracy correlation moves with the range —
it reverses sign between `[0, π/2]` (ρ = +0.78) and `[0, 2π]` (ρ = −0.54), both
significant. See
[Feature Scaling](https://encoding-atlas.github.io/quantum-encoding-atlas/concepts/feature-scaling/).

```python
from encoding_atlas.atlas import scaling_sensitive_encodings

print([(p.name, round(p.accuracy_spread, 2)) for p in scaling_sensitive_encodings()][:3])
# [('iqp', 0.34), ('hamiltonian', 0.27), ('pauli_feature_map', 0.21)]
```

### Query the empirical atlas

The measured benchmark results for every encoding ship with the package as a
queryable, read-only API:

```python
from encoding_atlas.atlas import get_encoding_profile, rank_encodings, pareto_front

# Measured profile of a single encoding
angle = get_encoding_profile("angle")
print(angle.rank, round(angle.metric("kernel_accuracy"), 3))   # 1 0.963
print(angle.feature_range)   # (0.0, 3.14159...): the range it was benchmarked at

# Rank encodings by any measured metric
print([p.name for p in rank_encodings(by="kernel_accuracy", limit=3)])
# ['cyclic_equivariant', 'qaoa', 'hamiltonian']

# The same metric with every encoding at [0, 2π] instead of its selected range
print([p.name for p in rank_encodings(by="kernel_accuracy_reference", limit=3)])
# ['angle', 'cyclic_equivariant', 'qaoa']

# The Pareto-optimal set across accuracy, depth, trainability, and noise
print(sorted(p.name for p in pareto_front()))
# ['amplitude', 'angle', 'basis', 'data_reuploading', 'hardware_efficient',
#  'higher_order_angle', 'iqp']
```

Accuracies come from nested cross-validation in which each encoding's feature
range is selected on inner folds, and the input-dependent properties are
measured at the range selected. Selecting the range reorders the kernels almost
completely: the entangling feature maps the full period ranked last (IQP, ZZ,
Pauli, Hamiltonian) reach 0.964–0.972 kernel accuracy once their features are
scaled into `[0, π/4]` or `[0, π/2]`. `angle` tops the composite ranking, and
`iqp` has the highest mean VQC accuracy (0.940). The Pareto front compares point
estimates, so small leads count: `basis` is on it because its sampled
trainability is 0.0007 above `angle`'s, although the exact values are equal.
The cross-validation is repeated ten times with independent splits, and
the 95% intervals in `profile.metrics["vqc_ci"]` and `["kernel_ci"]` are
[corrected for the overlap between folds](https://encoding-atlas.github.io/quantum-encoding-atlas/concepts/statistical-comparison/#within-one-dataset-cross-validation-scores-are-not-independent). See
[Feature Scaling](https://encoding-atlas.github.io/quantum-encoding-atlas/concepts/feature-scaling/#how-the-benchmark-selects-the-range).

### Benchmark encodings on your own data

Run variational-quantum-classifier and quantum-kernel comparisons with paired
cross-validation, classical baselines, and statistical testing:

```python
from encoding_atlas import AngleEncoding, IQPEncoding
from encoding_atlas.benchmark import EncodingBenchmark, evaluate_encoding

# Compare encodings across datasets and methods
bench = EncodingBenchmark(
    encodings=[AngleEncoding(n_features=2), IQPEncoding(n_features=2)],
    datasets=["moons", "circles"],
    methods=("vqc", "kernel"),
    n_runs=3,
    n_folds=5,
    baselines=("svm_rbf",),
    seed=0,
)
results = bench.run()
stats = bench.statistical_tests()   # corrected resampled t + Holm–Bonferroni + Cliff's delta

# ...or evaluate a single encoding on your own (X, y)
report = evaluate_encoding(AngleEncoding(n_features=2), X, y, method="kernel")
print(report["mean"], report["ci_low"], report["ci_high"])
```

Both **binary and multi-class** classification are supported — pass multi-class
labels or a built-in multi-class dataset (`list_multiclass_datasets()`, e.g.
`"iris3"`, `"blobs3"`); the VQC uses a one-vs-rest ensemble and metrics switch to
macro averaging automatically. By default the VQC has one variational layer per
qubit, the fewest with which its prediction can depend on every feature; setting
`vqc_layers` (or `n_var_layers`) below the number of qubits raises a warning.

**Regression** is supported via `task="regression"`, which reports R² and uses
K-fold splits (stratification is undefined for continuous targets):

```python
from encoding_atlas.benchmark import get_regression_dataset

X, y = get_regression_dataset("sine_reg", n_samples=120, seed=0)
report = evaluate_encoding(
    AngleEncoding(n_features=2), X, y, task="regression", method="kernel"
)
print(report["score_metric"], report["mean"])   # r2 0.97
```

### Use the estimators with scikit-learn

`VQCClassifier`, `VQCRegressor`, `QuantumKernelClassifier` and
`QuantumKernelRegressor` follow scikit-learn's estimator contract, so they drop
straight into the tooling you already use:

```python
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from encoding_atlas import AngleEncoding, IQPEncoding
from encoding_atlas.benchmark import QuantumKernelClassifier, get_dataset

X, y = get_dataset("moons", n_samples=120, seed=0)
clf = QuantumKernelClassifier(AngleEncoding(n_features=2))

cross_val_score(clf, X, y, cv=5)

# Scaling matters (see below), so tune it in a pipeline
pipe = make_pipeline(MinMaxScaler((0, 3.14 / 2)), clf).fit(X, y)

# The encoding itself is a tunable hyper-parameter
search = GridSearchCV(
    clf,
    {"encoding": [AngleEncoding(n_features=2), IQPEncoding(n_features=2, reps=2)],
     "C": [0.5, 1.0, 2.0]},
    cv=5,
).fit(X, y)
print(search.best_params_)
```

`Pipeline`, `cross_validate`, `learning_curve`, `VotingClassifier`,
`CalibratedClassifierCV` and anything else that clones an estimator all work.
`QuantumKernelClassifier` also exposes `decision_function`, so ROC-AUC and
probability calibration are available.

As in scikit-learn, hyper-parameters are validated at `fit` time rather than in
the constructor — `QuantumKernelClassifier(enc, C=-1)` constructs and then
raises when fitted, exactly like `SVC(C=-1)`.

### Diagnose *why* an encoding generalizes

Cheap, training-free kernel-geometry metrics that predict downstream
performance — kernel-target alignment, geometric difference, and effective
dimension:

```python
from encoding_atlas.analysis import (
    compute_kernel_target_alignment,
    compute_geometric_difference,
    compute_effective_dimension,
)

# How well the encoding's kernel matches the task (predicts accuracy)
kta = compute_kernel_target_alignment(AngleEncoding(n_features=2), X, y)

# How distinct the quantum kernel is from a classical one (advantage diagnostic)
gd = compute_geometric_difference(AngleEncoding(n_features=2), X)

# Effective feature-space dimension the encoding uses (capacity)
d_eff = compute_effective_dimension(AngleEncoding(n_features=2), X)
```

### Check whether an encoding survives to wider circuits

Every other axis describes an encoding at a *fixed* width. Kernel concentration
describes what happens as the width grows — whether the fidelity kernel keeps
enough structure to learn from, and what it costs in shots:

```python
from encoding_atlas.analysis import compute_kernel_concentration

angle = compute_kernel_concentration(AngleEncoding(n_features=6), seed=0)
iqp = compute_kernel_concentration(IQPEncoding(n_features=6, reps=2), seed=0)

print(angle.concentration_ratio, angle.is_concentrated)   # 9.0  False
print(iqp.concentration_ratio, iqp.is_concentrated)       # 1.0  True
print(iqp.shots_per_entry)                                # 259 shots per kernel entry
```

`concentration_ratio` is the kernel's off-diagonal variance divided by the
Haar-random variance at the same width. A value near **1** means the kernel has
collapsed to the identity up to sampling noise — a kernel method cannot
generalize from it at *any* shot budget. Sweep it across widths to get a decay
rate and an extrapolated horizon:

```python
from encoding_atlas.analysis import estimate_concentration_scaling

scaling = estimate_concentration_scaling(
    lambda d: IQPEncoding(n_features=d, reps=2), feature_counts=(2, 4, 6, 8), seed=0
)
print(scaling.decay_rate)               # 3.9 — near the maximal (Haar) rate of 4.0
print(scaling.concentration_horizon())  # 2  — already at the floor
print(scaling.shots_per_entry_at(20))   # extrapolated hardware cost at 20 qubits
```

The scan for all 16 encodings ships with the package. The four encodings whose
kernels reach the Haar floor are exactly the four with expressibility ≈ 0.999,
and four of the five worst-ranked in the benchmark — which is *why*
expressibility fails to predict accuracy:

```python
from encoding_atlas.atlas import concentrated_encodings

print(sorted(p.name for p in concentrated_encodings()))
# ['hamiltonian', 'iqp', 'pauli_feature_map', 'zz_feature_map']
```

### Run diagnostics under a realistic shot budget

Pass `shots=` to get the kernel a real device would return. The
compute-uncompute estimator's all-zeros count is exactly `Binomial(shots, K)`,
so this is statistically identical to running the circuits:

```python
from encoding_atlas.analysis import compute_fidelity_kernel

K = compute_fidelity_kernel(AngleEncoding(n_features=2), X, shots=1000, seed=0)
kta = compute_kernel_target_alignment(
    AngleEncoding(n_features=2), X, y, shots=1000, seed=0
)
```

Sampled kernels stay symmetric with a unit diagonal but are no longer PSD —
project with `encoding_atlas.benchmark.kernel.ensure_psd` before fitting.

### Measure noise resilience

Simulate an encoding under a depolarizing noise model and measure the retained
state fidelity — entangling encodings degrade far more than non-entangling ones:

```python
from encoding_atlas.analysis import compute_noise_resilience

result = compute_noise_resilience(AngleEncoding(n_features=4), noise_level="medium")
print(result.retained_fidelity, result.fidelity_decay)   # e.g. 0.987 0.013
```

### Profile any encoding in one call

Characterize an encoding — including your own custom one — across every axis,
and rank it against the 16 built-in encodings:

```python
from encoding_atlas.analysis import profile_encoding, compare_to_atlas

profile = profile_encoding(AngleEncoding(n_features=2), X=X, y=y)
print(profile.metrics)            # depth, expressibility, entanglement, trainability,
                                  # noise, kernel-target alignment, effective dimension, ...

cmp = compare_to_atlas(profile, "expressibility")
print(cmp["rank"], cmp["percentile"])   # where it ranks among the atlas encodings
```

## Supported Encodings

| Category | Encodings |
|----------|-----------|
| **Amplitude-based** | AmplitudeEncoding |
| **Angle-based** | AngleEncoding (RX/RY/RZ), HigherOrderAngleEncoding |
| **Basis** | BasisEncoding |
| **Entangling** | IQPEncoding, ZZFeatureMap, PauliFeatureMap |
| **Advanced** | DataReuploading, HardwareEfficientEncoding, QAOAEncoding, HamiltonianEncoding |
| **Symmetry & Equivariant** | SymmetryInspiredFeatureMap, SO2EquivariantFeatureMap, CyclicEquivariantFeatureMap, SwapEquivariantFeatureMap |
| **Trainable** | TrainableEncoding |

See the [full encoding list](https://encoding-atlas.github.io/quantum-encoding-atlas/encodings/) for details.

## Documentation

- [Installation Guide](https://encoding-atlas.github.io/quantum-encoding-atlas/installation/)
- [Quick Start Tutorial](https://encoding-atlas.github.io/quantum-encoding-atlas/quickstart/)
- [Encoding Selection Guide](https://encoding-atlas.github.io/quantum-encoding-atlas/guide/which-encoding/)
- [API Reference](https://encoding-atlas.github.io/quantum-encoding-atlas/api/)

## Citation

If you use this library in your research, please cite:

```bibtex
@software{QuantumEncodingAtlas2026,
  title={Quantum Encoding Atlas: A Comprehensive Library for Quantum Data Encodings},
  author={{Quantum Encoding Atlas Authors}},
  year={2026},
  doi={10.5281/zenodo.18780936},
  url={https://doi.org/10.5281/zenodo.18780936},
  version={1.0.0}
}
```

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
