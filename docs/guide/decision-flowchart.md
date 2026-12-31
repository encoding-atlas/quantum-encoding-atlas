# Decision Flowchart

A visual guide to selecting a quantum encoding. Start at the top and follow the arrows. Thirteen of the 16 encodings are leaves; `iqp`, `zz_feature_map` and `hardware_efficient` are not, because with its default settings (a simulator) the evidence-based recommender ranks none of them first for a general-purpose query. They remain available through `get_matching_encodings` and as alternatives. The tree does not ask about hardware: on a real device, tell the recommender (`hardware="ibm"`), which then picks `hardware_efficient` for accuracy up to 8 features, level with `angle` to within the benchmark's uncertainty.

!!! info "This flowchart mirrors `EncodingDecisionTree.decide()`"
    The flowchart below is a 1:1 representation of the deterministic decision tree implemented in `encoding_atlas.guide.decision_tree`. For the scored recommendation engine (which returns alternatives and confidence), see [Recommendation Architecture](recommendation-architecture.md).

---

## The Flowchart

```mermaid
flowchart TD
    START([Start]) --> L1{"<b>Level 1</b><br/>What is your data type?"}

    L1 -- "binary / discrete" --> BASIS([Basis Encoding])
    L1 -- "continuous" --> L2{"<b>Level 2</b><br/>Does your data have<br/>a known symmetry?"}

    L2 -- "rotation<br/>(exactly 2 features)" --> SO2([SO2 Equivariant])
    L2 -- "cyclic" --> CYCLIC([Cyclic Equivariant])
    L2 -- "permutation_pairs<br/>(even features)" --> SWAP([Swap Equivariant])
    L2 -- "general<br/>(heuristic)" --> SYMI([Symmetry-Inspired])
    L2 -- "none" --> L3{"<b>Level 3</b><br/>Do you want trainable<br/>encoding parameters?"}

    L3 -- "yes" --> TRAIN([Trainable Encoding])
    L3 -- "no" --> L4{"<b>Level 4</b><br/>What is the<br/>problem structure?"}

    L4 -- "combinatorial / graph" --> QAOA([QAOA-Inspired])
    L4 -- "physics simulation" --> HAM([Hamiltonian Encoding])
    L4 -- "time series / periodic" --> DRU_TS([Data Re-uploading])
    L4 -- "none / general" --> L5{"<b>Level 5</b><br/>Do you need specific<br/>feature interactions?"}

    L5 -- "polynomial<br/>(no entanglement)" --> HOA([Higher-Order Angle])
    L5 -- "custom Pauli strings" --> PFM([Pauli Feature Map])
    L5 -- "none" --> L6{"<b>Level 6</b><br/>What is your<br/>optimisation priority?"}

    L6 -- "speed" --> L6A{"How many features?"}
    L6 -- "trainability" --> L6C{"How many features?"}
    L6 -- "noise_resilience" --> L6B{"How many features?"}
    L6 -- "accuracy" --> L7{"<b>Level 7</b><br/>How many features?"}

    L6A -- "1 or 5 – 8" --> ANGLE([Angle Encoding])
    L6A -- "2 – 4" --> HOA_PR([Higher-Order Angle])
    L6A -- "> 8" --> AMP_PR([Amplitude Encoding])
    L6C -- "1" --> ANGLE_T([Angle Encoding])
    L6C -- "2" --> HOA_T([Higher-Order Angle])
    L6C -- "> 2" --> AMP_T([Amplitude Encoding])
    L6B -- "1" --> ANGLE_N([Angle Encoding])
    L6B -- "2 – 8" --> HOA_N([Higher-Order Angle])
    L6B -- "> 8" --> AMP_N([Amplitude Encoding])

    L7 -- "≤ 8" --> PFM_ACC([Pauli Feature Map])
    L7 -- "> 8" --> AMP([Amplitude Encoding])

    classDef green  fill:#388e3c,stroke:#1b5e20,color:#fff
    classDef blue   fill:#1976d2,stroke:#0d47a1,color:#fff
    classDef purple fill:#7b1fa2,stroke:#4a148c,color:#fff
    classDef yellow fill:#f9a825,stroke:#f57f17,color:#fff
    classDef orange fill:#f57c00,stroke:#e65100,color:#fff
    classDef brown  fill:#5d4037,stroke:#3e2723,color:#fff
    classDef pink   fill:#c2185b,stroke:#880e4f,color:#fff

    class BASIS,ANGLE,ANGLE_N,ANGLE_T green
    class SO2,CYCLIC,SWAP,SYMI blue
    class TRAIN purple
    class QAOA,HAM yellow
    class DRU_TS orange
    class HOA,PFM,HOA_PR,HOA_N,HOA_T,PFM_ACC brown
    class AMP,AMP_PR,AMP_N,AMP_T pink
```

!!! note "Several encodings have more than one path"
    Levels 6 and 7 follow the recommender's evidence-based choice for a classification task on a simulator at every feature count. `angle`, `higher_order_angle`, `amplitude` and `pauli_feature_map` are therefore reachable from more than one level. In that default context the tree and `recommend_encoding` agree everywhere except trainability with a *single* feature, where the recommender's rule-base bonus for encodings that declare a feature limit lifts `iqp` just past `angle`.

!!! tip "Every leaf comes with a feature range"
    The evidence behind Levels 6–7 was measured with each encoding's features scaled into the range the benchmark [selected for it](../concepts/feature-scaling.md#how-the-benchmark-selects-the-range) — `pauli_feature_map`'s accuracy, for instance, at $[0, \pi/4]$. `recommend_encoding` returns that range as `Recommendation.feature_range`.

---

## Colour Legend

| Colour | Category | Encodings |
|:-------|:---------|:----------|
| :green_square:{ .md-color } Green | Simple / shallow | Basis, Angle |
| :blue_square:{ .md-color } Blue | Symmetry-aware | SO2, Cyclic, Swap Equivariant, Symmetry-Inspired |
| :purple_square:{ .md-color } Purple | Learnable | Trainable |
| :yellow_square:{ .md-color } Yellow | Domain-specific | QAOA-Inspired, Hamiltonian |
| :orange_square:{ .md-color } Orange | Deep / expressive | Data Re-uploading |
| :brown_square:{ .md-color } Brown | Feature interaction | Higher-Order Angle, Pauli Feature Map |
| :red_square:{ .md-color } Pink | Logarithmic qubits | Amplitude |

---

## Quick Reference Table

| Level | Condition | Encoding | Key Tradeoff |
|:------|:----------|:---------|:-------------|
| 1 | Binary / discrete data | Basis | Simple but limited to discrete inputs |
| 2 | Rotational symmetry (2 features) | SO2 Equivariant | Rigorous 2D rotation equivariance |
| 2 | Cyclic symmetry | Cyclic Equivariant | Ring-topology Z_n shift symmetry |
| 2 | Permutation pairs (even features) | Swap Equivariant | Rigorous S_2 pair-swap symmetry |
| 2 | General symmetry | Symmetry-Inspired | Heuristic symmetry inductive bias |
| 3 | Trainable parameters desired | Trainable | Learnable but needs optimisation budget |
| 4 | Combinatorial / graph problem | QAOA-Inspired | Cost-mixer structure for optimisation |
| 4 | Physics simulation | Hamiltonian | Trotterised time evolution, deep circuits |
| 4 | Time series / periodic data | Data Re-uploading | Universal approximation, deep circuits |
| 5 | Polynomial interactions (no entanglement) | Higher-Order Angle | Order-k products, classically simulable |
| 5 | Custom Pauli string rotations | Pauli Feature Map | Flexible but complex to configure |
| 6 | Priority = speed, 2–4 features | Higher-Order Angle | Depth 1 with feature products |
| 6 | Priority = speed, 1 or 5–8 features | Angle | Depth 1, no entanglement; benchmark rank 1 |
| 6 | Priority = trainability, more than 2 features | Amplitude | Fewest qubits, so the largest gradients; normalisation discards the overall scale |
| 6 | Priority = trainability, 2 features | Higher-Order Angle | Depth 1 with feature products |
| 6 | Priority = trainability, 1 feature | Angle | Single qubit |
| 6 | Priority = noise resilience, 2–8 features | Higher-Order Angle | Highest measured retention under noise |
| 6 | Priority = noise resilience, 1 feature | Angle | Single qubit |
| 6 | Priority = speed or noise resilience, > 8 features | Amplitude | Exponential compression, logarithmic qubits |
| 7 | Priority = accuracy, ≤ 8 features | Pauli Feature Map | Best measured kernel accuracy among general-purpose encodings, features in $[0, \pi/4]$ |
| 7 | Priority = accuracy, > 8 features | Amplitude | Beyond the widths the evidence describes, qubit count decides |

---

## Programmatic Usage

The flowchart above corresponds exactly to `EncodingDecisionTree.decide()`:

```python
from encoding_atlas.guide import EncodingDecisionTree

tree = EncodingDecisionTree()

# Example: continuous data, no symmetry, accuracy priority, 6 features
result = tree.decide(
    data_type="continuous",
    n_features=6,
    priority="accuracy",
)
print(result)  # "pauli_feature_map"
```

For ranked recommendations with confidence scores and alternatives, use the scored recommender instead:

```python
from encoding_atlas.guide import recommend_encoding

rec = recommend_encoding(
    n_features=6,
    priority="accuracy",
    hardware="simulator",
)
print(rec.encoding_name)   # Top pick
print(rec.alternatives)    # Up to 3 runners-up
print(rec.confidence)      # 0.50 – 0.95
print(rec.feature_range)   # Range to scale features into, e.g. (0.0, 0.785...)
```

!!! tip "Want the full details?"
    See [Recommendation Architecture](recommendation-architecture.md) for the complete scoring breakdown, weight hierarchy, confidence mapping, and worked examples.
