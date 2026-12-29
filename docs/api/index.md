# API Reference

Complete programmatic interface for the Quantum Encoding Atlas. All public classes and functions are documented below with their signatures, parameters, and return types.

---

## Encodings

All encodings inherit from `BaseEncoding` and share a unified interface.

### Base Class

::: encoding_atlas.core.base.BaseEncoding
    options:
      show_root_heading: true
      members:
        - n_qubits
        - depth
        - properties
        - config
        - get_circuit

### Properties

::: encoding_atlas.core.properties.EncodingProperties
    options:
      show_root_heading: true

---

## Encoding Classes

### Angle Encoding

::: encoding_atlas.AngleEncoding
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

### Amplitude Encoding

::: encoding_atlas.AmplitudeEncoding
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

### Basis Encoding

::: encoding_atlas.BasisEncoding
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

### IQP Encoding

::: encoding_atlas.IQPEncoding
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

### ZZ Feature Map

::: encoding_atlas.ZZFeatureMap
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

### Pauli Feature Map

::: encoding_atlas.PauliFeatureMap
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

### Data Re-uploading

::: encoding_atlas.DataReuploading
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

### Hardware Efficient Encoding

::: encoding_atlas.HardwareEfficientEncoding
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__

---

## Analysis Module

::: encoding_atlas.analysis
    options:
      show_root_heading: true
      show_source: false

### Kernel-Concentration Diagnostics

How an encoding's fidelity kernel approaches the Haar floor as the circuit
widens — the axis that says whether a fixed-width result transfers. See
[Kernel Concentration](../concepts/kernel-concentration.md) for the theory.

::: encoding_atlas.analysis.compute_kernel_concentration
    options:
      show_root_heading: true

::: encoding_atlas.analysis.estimate_concentration_scaling
    options:
      show_root_heading: true

::: encoding_atlas.analysis.haar_kernel_moments
    options:
      show_root_heading: true

::: encoding_atlas.analysis.ConcentrationResult
    options:
      show_root_heading: true
      members:
        - shots_for_dataset

::: encoding_atlas.analysis.ScalingResult
    options:
      show_root_heading: true
      members:
        - concentration_horizon
        - shots_per_entry_at
        - concentration_ratios
        - offdiagonal_variances
        - offdiagonal_means

### Feature-Scaling Sensitivity

How much the range features are scaled into changes an encoding's kernel
geometry — for several encodings, more than the choice of encoding does. See
[Feature Scaling](../concepts/feature-scaling.md).

::: encoding_atlas.analysis.scan_feature_ranges
    options:
      show_root_heading: true

::: encoding_atlas.analysis.recommend_feature_range
    options:
      show_root_heading: true

::: encoding_atlas.analysis.scale_to_range
    options:
      show_root_heading: true

::: encoding_atlas.analysis.format_feature_range
    options:
      show_root_heading: true

::: encoding_atlas.analysis.FeatureRangeScan
    options:
      show_root_heading: true
      members:
        - best
        - best_range
        - alignment_spread
        - at

::: encoding_atlas.analysis.FeatureRangeResult
    options:
      show_root_heading: true

### Finite-Shot Kernel Estimation

::: encoding_atlas.analysis.sample_shot_kernel
    options:
      show_root_heading: true

::: encoding_atlas.analysis.summarize_kernel_concentration
    options:
      show_root_heading: true

---

## Guide Module

::: encoding_atlas.guide.recommender.recommend_encoding
    options:
      show_root_heading: true

::: encoding_atlas.guide.recommender.Recommendation
    options:
      show_root_heading: true

::: encoding_atlas.guide.rules.get_matching_encodings
    options:
      show_root_heading: true

### Data-Driven Screening

Rank candidate encodings by kernel-target alignment measured on your own
dataset — the training-free predictor of kernel accuracy. See
[Screening on Your Data](../guide/screening.md).

::: encoding_atlas.guide.screen_encodings
    options:
      show_root_heading: true

::: encoding_atlas.guide.ScreeningResult
    options:
      show_root_heading: true
      members:
        - top
        - names
        - best
        - get

::: encoding_atlas.guide.ScreenedEncoding
    options:
      show_root_heading: true

---

## Benchmark Module

Evaluate encodings on classification tasks with variational quantum classifiers
and quantum-kernel SVMs, paired stratified cross-validation, classical
baselines, and statistical comparison (corrected resampled *t*-test +
Holm–Bonferroni + Cliff's delta for a single dataset; Friedman + Nemenyi across
a suite of them).

For comparing many encodings over many datasets, see
[Statistical Comparison](../concepts/statistical-comparison.md): all-pairs
Wilcoxon has *zero* power at that scale, and `compare_over_datasets` implements
the Demšar (2006) procedure that replaces it. Within one dataset, the scores of
repeated cross-validation overlap, and
[treating them as independent](../concepts/statistical-comparison.md#within-one-dataset-cross-validation-scores-are-not-independent)
reports differences that are not there.

All four estimators follow scikit-learn's estimator contract, so they compose
with `cross_val_score`, `GridSearchCV`, `Pipeline`, `VotingClassifier` and
other meta-estimators. Hyper-parameters are validated at `fit` time rather than
in the constructor, as scikit-learn requires so that `clone` and `set_params`
can rebuild an estimator from `get_params()`.

::: encoding_atlas.benchmark.EncodingBenchmark
    options:
      show_root_heading: true
      members:
        - run
        - statistical_tests
        - plot_comparison
        - save_results

::: encoding_atlas.benchmark.evaluate_encoding
    options:
      show_root_heading: true

### Weighted scoring and missing metrics

See [Missing Metrics](../concepts/missing-metrics.md) for why a structural zero
and an unmeasured value must not share a substitute.

::: encoding_atlas.benchmark.score_encodings
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.weight_sensitivity
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.readings_from_values
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.MetricReading
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.MetricSpec
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.ScoringResult
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.SensitivityResult
    options:
      show_root_heading: true

### Multi-dataset comparison

::: encoding_atlas.benchmark.compare_over_datasets
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.friedman_test
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.iman_davenport
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.average_ranks
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.critical_difference
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.complete_cases
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.ComparisonResult
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.FriedmanResult
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.PostHocResult
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.VQCClassifier
    options:
      show_root_heading: true
      members:
        - fit
        - predict
        - score

::: encoding_atlas.benchmark.QuantumKernelClassifier
    options:
      show_root_heading: true
      members:
        - fit
        - predict
        - decision_function
        - score

::: encoding_atlas.benchmark.VQCRegressor
    options:
      show_root_heading: true
      members:
        - fit
        - predict
        - score

::: encoding_atlas.benchmark.QuantumKernelRegressor
    options:
      show_root_heading: true
      members:
        - fit
        - predict
        - score

::: encoding_atlas.benchmark.compute_kernel_matrix
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.kernel_target_alignment
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.compare_encodings_corrected
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.corrected_resampled_ttest
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.corrected_resampled_ci
    options:
      show_root_heading: true

::: encoding_atlas.benchmark.corrected_standard_error
    options:
      show_root_heading: true

---

## Atlas Module

The empirical benchmark results — measured circuit resources, simulability,
expressibility, entanglement, trainability, noise resilience, and downstream
VQC / quantum-kernel accuracy for all 16 encodings — bundled with the package
as a queryable, read-only API.

::: encoding_atlas.atlas.get_encoding_profile
    options:
      show_root_heading: true

::: encoding_atlas.atlas.rank_encodings
    options:
      show_root_heading: true

::: encoding_atlas.atlas.pareto_front
    options:
      show_root_heading: true

::: encoding_atlas.atlas.hypothesis_verdicts
    options:
      show_root_heading: true

::: encoding_atlas.atlas.atlas_metadata
    options:
      show_root_heading: true

::: encoding_atlas.atlas.EncodingProfile
    options:
      show_root_heading: true

### Kernel-Concentration Scan

The companion dataset recording how each encoding's fidelity kernel approaches
the Haar floor across 2–8 qubits. The accuracy numbers above were measured at
2–4 qubits, so this is the axis that says whether they transfer.

::: encoding_atlas.atlas.get_concentration_profile
    options:
      show_root_heading: true

::: encoding_atlas.atlas.list_concentration_profiles
    options:
      show_root_heading: true

::: encoding_atlas.atlas.concentrated_encodings
    options:
      show_root_heading: true

::: encoding_atlas.atlas.concentration_metadata
    options:
      show_root_heading: true

::: encoding_atlas.atlas.ConcentrationProfile
    options:
      show_root_heading: true
      members:
        - at_features
        - is_concentrated_at

::: encoding_atlas.atlas.ConcentrationPoint
    options:
      show_root_heading: true

### Feature-Scaling Sensitivity Scan

What the feature range costs each encoding, and how far the study's own
expressibility-accuracy correlation moves with that choice.

::: encoding_atlas.atlas.get_scaling_profile
    options:
      show_root_heading: true

::: encoding_atlas.atlas.list_scaling_profiles
    options:
      show_root_heading: true

::: encoding_atlas.atlas.scaling_sensitive_encodings
    options:
      show_root_heading: true

::: encoding_atlas.atlas.expressibility_accuracy_correlation
    options:
      show_root_heading: true

::: encoding_atlas.atlas.scaling_metadata
    options:
      show_root_heading: true

::: encoding_atlas.atlas.ScalingProfile
    options:
      show_root_heading: true
      members:
        - at_range
        - published

::: encoding_atlas.atlas.ScalingPoint
    options:
      show_root_heading: true

---

## Exceptions

::: encoding_atlas.core.exceptions
    options:
      show_root_heading: true
      show_source: false
