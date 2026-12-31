# Comparing Encodings Statistically

Once you have accuracies for sixteen encodings across eight datasets, the question is no longer "which number is biggest" but "which of these differences would survive being asked again". That is a multiple-comparison problem, and the wrong procedure does not merely lose power — it can be arithmetically incapable of returning any answer at all.

---

## Why the obvious approach cannot work

The natural move is a paired test on every pair, corrected for multiplicity: `wilcoxon_test` plus [`holm_bonferroni`][holm]. At atlas scale this is guaranteed to find nothing.

A paired Wilcoxon signed-rank test over $N$ datasets is a test on $N$ signs. Its smallest attainable two-sided $p$-value is

$$
p_{\min} = \frac{2}{2^{N}},
$$

reached only when one method wins on *every* dataset. Comparing $k$ methods generates $m = k(k-1)/2$ comparisons, and Holm's strictest threshold is $\alpha/m$. For the atlas's $k = 15$, $N = 8$:

$$
p_{\min} = \frac{2}{2^{8}} = 0.0078
\qquad\text{vs}\qquad
\frac{\alpha}{m} = \frac{0.05}{105} = 0.00048 .
$$

Since $0.0078 > 0.00048$, **no pair can reach significance regardless of the data**. Run on the atlas's kernel results, it returns 0 significant pairs out of 105, with the smallest raw $p$ sitting exactly on the $0.0078$ floor. The test is not being conservative; it has no power at all.

---

## The procedure that does work

Demšar (2006) replaces per-pair testing with rank-based testing across datasets.

**1. Rank within each dataset.** Rank 1 goes to the best method on that dataset. Ranking is what makes an easy dataset and a hard one commensurable — a 3-point accuracy gap means something different on `iris` than on `digits_01`, but "came second" means the same thing on both.

**2. Omnibus.** The Friedman test asks whether the average ranks differ more than chance allows. Its $\chi^2$ form is conservative, so the Iman–Davenport $F$ is reported alongside and is what `rejected` uses.

**3. Post hoc — only if the omnibus rejects.** Two methods differ when their average ranks differ by at least the critical difference

$$
\mathrm{CD} = q_\alpha \sqrt{\frac{k(k+1)}{6N}} .
$$

```python
from encoding_atlas.benchmark import compare_over_datasets

# {encoding: {dataset: accuracy}}
result = compare_over_datasets(scores)
print(result.summary())
```

On the atlas's quantum-kernel accuracies, each encoding at the feature range the benchmark [selected for it](feature-scaling.md#how-the-benchmark-selects-the-range):

```
15 methods over 8 datasets
  Friedman chi2(14) = 41.058, p = 0.000174
  Iman-Davenport F(14, 98) = 4.051, p = 1.68e-05
  omnibus rejects at alpha = 0.05; nemenyi CD = 7.583 over a rank range of 10.69
  best: cyclic_equivariant (rank 3.75)
  separated from best: 1/14 -> ['basis']
  excluded (incomplete): so2_equivariant lacks ['breast_cancer', 'digits_01', 'iris', 'wine']
```

!!! warning "A post-hoc test without a rejecting omnibus is invalid"
    Nemenyi is a *post-hoc* test. Applying it when Friedman has not rejected inflates the family-wise error rate, and it is the most common misuse of this procedure. `compare_over_datasets` therefore returns `posthoc=None` rather than a table you might quote:

    ```python
    if result.posthoc is None:
        print("no difference may be claimed")
    ```

---

## Missing cells are not zeros

Friedman needs a **complete block design**: every method scored on every dataset. Real suites violate this. `SO2EquivariantFeatureMap` accepts only two features, so it has no result on the atlas's four 4-feature datasets.

Imputing the gap — with zero, or with the column mean — is not a neutral default. It assigns worst rank for being *inapplicable* rather than for performing badly:

| | rank if missing → 0.0 | rank over datasets it ran on |
|:---|---:|---:|
| SO(2), VQC | 12.50 | **9.00** |
| SO(2), kernel-SVM | 13.62 | **11.25** |

Imputing zeros costs the encoding between two and four ranks for being *inapplicable* rather than for performing badly, and the distortion falls entirely on the method with the missing cells.

So nothing is imputed. Incomplete methods are excluded and **named**, so the exclusion is reported rather than silent:

```python
result.excluded
# {'so2_equivariant': ('breast_cancer', 'digits_01', 'iris', 'wine')}
```

Their descriptive ranks are still available, with a caveat that matters:

```python
from encoding_atlas.benchmark import average_ranks

average_ranks(scores, missing="available")["so2_equivariant"]  # 11.25
```

!!! danger "Descriptive ranks are not on a common scale"
    A rank earned against 15 competitors is not comparable to one earned against 11. Use `missing="available"` for reporting where an encoding stood on the problems it can actually address — never as input to a critical difference computed for the full $k$.

---

## Read the critical difference before the diagram

`CD` scales as $\sqrt{k(k+1)/6N}$: it grows with the number of methods and shrinks only with the square root of the number of *datasets*. Adding encodings costs resolution; the only way to buy it back is more datasets.

At the atlas's $k = 15$, $N = 8$, `CD = 7.58` against a total rank range of `10.69`. Most of the scale is consumed by the critical difference, and only 1 of 14 encodings separates from the best. That is the honest headline, and it is a statement about the size of the suite as much as about the encodings — with every encoding's feature range selected, the kernels lie close together.

```python
from encoding_atlas.benchmark import critical_difference

critical_difference(15, 8)    # 7.583
critical_difference(15, 32)   # 3.792  — four times the datasets, half the CD
```

---

## Comparing everything against one control

If the question is "does anything beat angle encoding?" rather than "which pairs differ?", Bonferroni–Dunn makes $k-1$ comparisons instead of $k(k-1)/2$, and is correspondingly more powerful:

```python
result = compare_over_datasets(scores, test="bonferroni-dunn", control="angle")
```

The control must be chosen **before** looking at the ranks. Picking the winner and then testing everything against it is a different, uncorrected procedure.

---

## Within one dataset: cross-validation scores are not independent

Everything above compares methods *across* datasets, one accuracy per dataset. On a single dataset the evidence is a set of cross-validation scores, and the trap is a different one. In $k$-fold cross-validation any two training sets share most of their rows, and repeating the procedure with new splits reuses the same rows again. The scores are therefore correlated, and a test or interval that treats them as independent counts the same evidence many times.

[`corrected_resampled_ttest`][cmp] and `corrected_resampled_ci` use the correction of Nadeau and Bengio (2003), in the form Bouckaert and Frank (2004) give for repeated cross-validation. With $J = rk$ scores from $r$ repetitions of $k$ folds, the variance of the mean is estimated as

$$
\left(\frac{1}{J} + \frac{1}{k-1}\right) s^2
\qquad\text{instead of}\qquad
\frac{s^2}{J},
$$

with $J - 1$ degrees of freedom. The extra term does not shrink with $r$: repeating the cross-validation averages out the luck of the split, but adds no data.

How much this matters can be measured on two models that are equally accurate by construction, so that every rejection is a false positive. Over 2000 such trials at a nominal 5% (160 samples, 5 folds, Monte Carlo error 0.5 points):

| Scores | Wilcoxon, as if independent | Corrected $t$-test | 95% interval, as if independent, covers | Corrected interval covers |
|:---|---:|---:|---:|---:|
| 1 × 5-fold | 0.0% | 2.2% | 79.1% | 96.5% |
| 10 × 5-fold | **49.2%** | 1.9% | **38.2%** | 93.3% |
| 20 × 5-fold | **62.3%** | 1.7% | **26.8%** | 92.8% |

Treating the scores as independent gets *worse* the more often the cross-validation is repeated. Copying one split ten times, which is what "ten runs" of a deterministic model on fixed folds amounts to, gives 62.9% false positives. The single 5-fold Wilcoxon test errs the other way: its smallest attainable two-sided $p$ is $2/2^5 = 0.0625$, so it can never reject at 5%.

The correction is an approximation, not an exact test. Here it is conservative as a test, and with many repetitions its intervals cover slightly less than their nominal 95%. To reproduce the table, run `python -m experiments.cv_calibration` in the repository.

```python
from encoding_atlas.benchmark import (
    compare_encodings_corrected,
    corrected_resampled_ci,
    corrected_resampled_ttest,
)

# a, b: scores of two encodings on the same folds, 10 x 5-fold
statistic, p_value = corrected_resampled_ttest(a, b, n_folds=5)
low, high = corrected_resampled_ci(a, n_folds=5)

# every pair, with Holm's correction for multiplicity
compare_encodings_corrected({"angle": a, "iqp": b}, n_folds=5)
```

Three conditions come with it:

- **Pass `n_folds`.** `compare_encodings_corrected` without it assumes independent scores (one per dataset, or fresh samples) and uses the Wilcoxon test. [`EncodingBenchmark`][cmp] always passes it.
- **Pair the scores.** Position $i$ must be the same repetition and fold for both encodings. A failed fold is `NaN`, and the pair is dropped; deleting it from one list would shift every later score against the wrong partner.
- **Repeat with new splits.** The benchmark behind the atlas repeats its 5-fold cross-validation ten times, each with its own split, shared by all encodings and baselines. Its ten runs used to share one split and were tested as independent, which flagged 684 of the 900 encoding pairs compared on VQC accuracy, and 378 of 900 on kernel accuracy, as significantly different. With independent splits and the corrected test, 221 and 112 remained. In the current atlas, whose VQC reads out every qubit, the counts are 159 and 112.

---

## Critical values

`q_alpha` is computed from the studentised range distribution rather than read from a lookup table, so any $k$ and any $\alpha$ work. It reproduces Demšar's Table 5 to within that table's own rounding — a maximum deviation of 0.0007 across $k = 2 \ldots 20$ — and the published table is used as a test oracle rather than as the implementation.

---

## API

| Function | Purpose |
|:---|:---|
| [`compare_over_datasets`][cmp] | The full procedure: rank, omnibus, post-hoc if licensed |
| `friedman_test` | Omnibus only, with both $\chi^2$ and Iman–Davenport forms |
| `iman_davenport` | The $\chi^2 \to F$ correction, on its own |
| `average_ranks` | Average ranks under a stated missing-data policy |
| `critical_difference` | `CD` for Nemenyi or Bonferroni–Dunn |
| `complete_cases` | Split a score table into its complete design and the leftovers |
| `corrected_resampled_ttest` | Paired test on the cross-validation scores of one dataset |
| `corrected_resampled_ci` | Confidence interval of a cross-validated mean score |
| `compare_encodings_corrected` | All pairs on one dataset, with Holm's correction and Cliff's delta |

---

## References

Bouckaert, R. R., & Frank, E. (2004). Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms. *PAKDD 2004*, LNCS 3056, 3–12.

Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research*, 7, 1–30.

Iman, R. L., & Davenport, J. M. (1980). Approximations of the critical region of the Friedman statistic. *Communications in Statistics*, 9(6), 571–595.

Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, 52(3), 239–281.

[holm]: ../api/index.md
[cmp]: ../api/index.md
