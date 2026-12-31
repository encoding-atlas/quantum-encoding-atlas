# Screening Encodings on Your Data

[`recommend_encoding`](which-encoding.md) answers from *metadata* — how many features you have, which task, which hardware. It never looks at your data.

But the benchmark's central positive result is about a quantity computed **on your data**: at a fixed feature range, the centered kernel-target alignment tracks downstream kernel accuracy closely (Spearman ρ = 0.91, p ≈ 3×10⁻⁴⁹ at $[0, 2\pi]$, positive and significant on all eight datasets). `screen_encodings` turns that result into the workflow it implies — score every candidate on your own `(X, y)`, train only the ones that score well.

!!! note "Alignment ranks encodings at one range; it says less once ranges are tuned"
    When each encoding is scaled into the range the benchmark [selected for it](../concepts/feature-scaling.md#how-the-benchmark-selects-the-range), accuracies bunch together and alignment's correlation with accuracy falls to ρ = 0.53 over (encoding, dataset) pairs — and to none at all across the encodings' averages. Much of alignment's predictive power at a fixed range lies in recognising encoding–range pairs that fail. Screen the range too (`feature_ranges=`), and treat the result as a shortlist.

---

## The 30-second version

```python
from encoding_atlas.benchmark import get_dataset
from encoding_atlas.guide import screen_encodings

X, y = get_dataset("moons", n_samples=200, seed=0)

result = screen_encodings(X, y, seed=0)

for candidate in result.top(3):
    print(f"{candidate.rank}. {candidate.name:22s} alignment={candidate.alignment:+.3f}")
```

```
1. trainable_encoding     alignment=+0.524
2. angle                  alignment=+0.442
3. data_reuploading       alignment=+0.430
```

No training happens. Each candidate needs one statevector per sample, so a full 16-encoding screen on 100 samples runs in about a second.

The built encodings come back ready to use — no need to rebuild them:

```python
from encoding_atlas.benchmark import evaluate_encoding

for candidate in result.top(3):
    report = evaluate_encoding(candidate.encoding, X, y, method="kernel")
    print(candidate.name, report["mean"])
```

---

## Read it as a shortlist, not an oracle

This is the most important thing to know about screening, and it is worth being blunt about.

On the benchmark's eight datasets, with every encoding's features scaled into $[0, 2\pi]$ — screening data as supplied, at one range:

| Strategy | Mean kernel accuracy | Regret vs. oracle |
|:---|---:|---:|
| Oracle (best encoding per dataset) | 0.971 | — |
| **Alignment top-3 shortlist** | **0.971** | **0.0002** |
| Alignment top-1 | 0.959 | 0.012 |
| Always use `angle` | 0.956 | 0.015 |
| Random pick | 0.813 | 0.158 |

**The single highest-aligned encoding is not meaningfully better than just defaulting to `angle`** (0.959 vs. 0.956). What screening buys you is the *shortlist*: taking the top three lands within 0.1 percentage points of the best achievable, while training three encodings instead of sixteen.

With each encoding scaled into the range the benchmark [selected for it](../concepts/feature-scaling.md#how-the-benchmark-selects-the-range), the picture compresses: a random pick already scores 0.954, the top-1 alignment pick 0.956 falls below always-`angle` at 0.963, and the top-3 shortlist reaches 0.972 against an oracle's 0.980. Once ranges are right, the shortlist — not the single top pick — is still what alignment is good for.

That is also exactly what the study prescribes — score, keep the ones that do well, train only those. `result.top()` defaults to 3 for this reason.

!!! warning "Where it can miss"
    With ranges selected, on `circles` the alignment shortlist tops out at 0.944 against an oracle of 0.985. Alignment is a strong predictor, not a proof. Screening narrows the search; it does not replace measuring.

The other reason to screen is **adaptivity**. The always-`angle` baseline looks strong partly because the benchmark's eight datasets are low-dimensional and mostly easy. When your data does not resemble them, the ranking moves — and that is precisely when a metadata-only recommendation is least reliable.

---

## What comes back

```python
result = screen_encodings(X, y, seed=0)

result.candidates      # every scored encoding, best alignment first
result.top(3)          # the shortlist
result.names(3)        # just the names
result.best()          # highest-aligned candidate
result.get("iqp")      # look one up by name
result.skipped         # what could not be built here, and why
```

Each `ScreenedEncoding` carries:

| Field | Meaning |
|:---|:---|
| `alignment` | Kernel-target alignment on **your** data, in [-1, 1]. The ranking key. |
| `encoding` | The built instance, ready to train with. |
| `rank`, `n_qubits`, `params` | Position, circuit width, and the benchmark-matched parameters used. |
| `atlas_rank`, `atlas_alignment` | What the benchmark measured, for reference. |
| `concentration_ratio`, `is_concentrated` | Kernel concentration on your data (opt-in, see below). |

A large gap between `alignment` and `atlas_alignment` is informative: it means your data behaves differently from the benchmark's, which is the situation screening exists for.

---

## Encodings that don't fit your data

Not every encoding builds at every width. SO(2) equivariance needs exactly two features; the swap-equivariant map needs an even count. Screening reports these rather than crashing:

```python
X_odd = np.random.default_rng(0).uniform(0, np.pi, (50, 3))
result = screen_encodings(X_odd, y, seed=0)

len(result.candidates)   # 13
list(result.skipped)     # ['symmetry_inspired', 'so2_equivariant', 'swap_equivariant']
result.skipped["so2_equivariant"]
# 'ValueError: SO2EquivariantFeatureMap requires n_features=2 ...'
```

---

## Options worth knowing

**Labels.** Alignment is a two-class quantity. Any two distinct values work — `{0, 1}`, `{1, 2}` and `{-1, +1}` all describe the same split and score identically. Multi-class and continuous targets are rejected with a clear error rather than silently scored; benchmark those directly with `evaluate_encoding`.

**Sub-sampling.** Alignment is O(n²) in kernel entries, so inputs above `max_samples` (default 200) are sub-sampled — stratified, so class balance is preserved, and seeded, so the screen is reproducible.

```python
result = screen_encodings(X, y, max_samples=100, seed=0)
result.n_samples_supplied, result.n_samples_used   # (5000, 100)
```

**Finite shots.** Screen on the kernel a real device would return:

```python
result = screen_encodings(X, y, shots=1000, seed=0)
```

Alignment aggregates over all n(n−1)/2 kernel entries, so independent shot noise largely averages out — which is why this screening rule stays usable under a realistic shot budget even though the kernel matrix itself does not. See [Kernel Concentration](../concepts/kernel-concentration.md#finite-shots).

**Restricting candidates.** Screen a subset, for instance after narrowing by hardware constraints:

```python
result = screen_encodings(X, y, candidates=["angle", "cyclic_equivariant", "qaoa"])
```

**Concentration annotation.** Opt in to see whether each kernel still carries usable geometry at this width:

```python
result = screen_encodings(X, y, include_concentration=True, seed=0)
```

It is computed from the same kernel, so it costs no extra simulation — and it deliberately **does not affect the ranking**. At a fixed circuit width, alignment already ranks the Haar-floor encodings last on its own, so a concentration veto would be redundant. Its value is telling you whether the ranking will survive at *wider* circuits.

---

## Screening vs. the atlas

The benchmark's own measured alignment ships as a queryable column, so you can compare your data against it. `kernel_target_alignment` is measured at each encoding's selected kernel range; `kernel_target_alignment_reference` at $[0, 2\pi]$, where every encoding shares one range:

```python
from encoding_atlas.atlas import rank_encodings

for p in rank_encodings(by="kernel_target_alignment_reference", limit=5):
    print(p.name, round(p.metric("kernel_target_alignment_reference"), 3))
```

At $[0, 2\pi]$:

| Encoding | Alignment | Kernel acc. | Expressibility | Benchmark rank |
|:---|---:|---:|---:|---:|
| `amplitude` | 0.520 | 0.912 | — | 12 |
| `angle` | 0.476 | 0.956 | 0.933 | 1 |
| `so2_equivariant` | 0.448 | 0.900 | 0.570 | 7 |
| `cyclic_equivariant` | 0.372 | 0.950 | 0.989 | 8 |
| `qaoa` | 0.339 | 0.916 | 0.984 | 6 |
| `swap_equivariant` | 0.310 | 0.836 | 0.858 | 11 |
| `hardware_efficient` | 0.280 | 0.861 | 0.947 | 4 |
| `data_reuploading` | 0.280 | 0.861 | 0.948 | 5 |
| `trainable` | 0.274 | 0.876 | 0.946 | 9 |
| `symmetry_inspired` | 0.266 | 0.849 | 0.919 | 13 |
| `higher_order_angle` | 0.187 | 0.765 | 0.934 | 2 |
| `basis` | 0.134 | 0.633 | — | 3 |
| `hamiltonian` | 0.096 | 0.725 | **0.999** | 16 |
| `zz_feature_map` | 0.077 | 0.679 | **0.999** | 15 |
| `pauli_feature_map` | 0.077 | 0.679 | **0.999** | 14 |
| `iqp` | 0.059 | 0.637 | **0.999** | 10 |

Read the alignment and expressibility columns side by side. At this range alignment tracks kernel accuracy at ρ = +0.90 across the encodings, while expressibility runs the *other* way (ρ = −0.49). The four circuits scoring ≈ 0.999 on expressibility sit at the bottom on both alignment and accuracy — the mechanism is [kernel concentration](../concepts/kernel-concentration.md). Scaled into their selected ranges, the same four reach 0.964–0.972 kernel accuracy.

**Do not select an encoding by expressibility.** Screen by alignment instead.

---

## Which one should I use?

| Situation | Use |
|:---|:---|
| No data yet; picking a starting point | [`recommend_encoding`](which-encoding.md) |
| Data in hand, binary classification, kernel method | `screen_encodings`, then train the top 3 |
| Multi-class or regression | `evaluate_encoding` directly — alignment is undefined |
| Deciding whether results transfer to wider circuits | [Kernel concentration](../concepts/kernel-concentration.md) |

The two are complementary: recommend to start, screen once you have data.

---

## See Also

- [Which Encoding?](which-encoding.md) — the metadata-based recommendation
- [Kernel Concentration](../concepts/kernel-concentration.md) — why high expressibility hurts
- [API Reference](../api/index.md) — full signatures
