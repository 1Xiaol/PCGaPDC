# Evaluation Protocol

## Overview

Both datasets use the same normalized embedding geometry, chordal Gaussian-RBF kernel, per-user metric definitions, and user-level aggregation rules.

## Shared Preprocessing

History captions, held-out targets, and generated captions must be encoded with the same frozen text encoder and L2-normalized. The number of generated samples `K` is declared by the input and must be identical across compared methods for every user.

## Embedding Metrics

Let `G={g_i}_{i=1}^K` be generated samples, `T={t_m}_{m=1}^M` held-out targets, `H={h_j}` observed history, and `sim(x,y)=x^T y`.

**History-nearest** is `mean_i max_j sim(g_i,h_j)`. It is diagnostic and has no preferred direction.

**Target-best** is `mean_m max_i sim(g_i,t_m)`. Higher is better.

**Coverage** is `mean_m min_i arccos(sim(g_i,t_m))`, measured in radians. Lower is better.

**Future-mode coverage** clusters targets only, using average linkage over cosine distance with cut distance `1-tau_clust`. Each generated sample is assigned only to its globally nearest target:

```text
m*(i) = argmax_m sim(g_i, t_m)
```

The assigned mode is supported only when `max_m sim(g_i,t_m) >= tau_hit`. Future-mode coverage is the fraction of target modes supported by at least one generated sample. `tau_clust` and `tau_hit` are recorded separately even when configured to the same value.

**Energy** uses chordal distance:

```text
mean_{i,m} ||g_i-t_m||_2
- [1 / (2K(K-1))] sum_{i != j} ||g_i-g_j||_2
```

Lower is better.

**Unbiased MMD** uses:

```text
k(x,y) = exp(-||x-y||_2^2 / (2 sigma^2))
MMD2-U = offdiag_mean(k(G,G)) + offdiag_mean(k(T,T)) - 2 mean(k(G,T))
```

For each dataset, `sigma` is the median nonzero chord distance from uniformly sampled distinct Train item pairs. Negative unbiased estimates are retained. Users with fewer than two held-out targets are excluded from MMD aggregation only.

## Statistical Aggregation

Metrics are computed per user and macro-averaged. Method comparisons use paired user-level bootstrap resampling. Each reported metric records its effective user count.

## Table 2 Judge Aggregation

For each dataset and method pair, score every judge independently from the [saved annotations](DATA.md#table-2). Within a judge, give each eligible user equal weight for each metric.

**Win rate (Q1).** Read only P4 `overall`. The first method appears as A in order `0` and B in order `1`. A win earns $1$, a tie $0.5$, and a loss $0$. Average the two scores per user, average over users, then multiply by $100$ for WR in percent. Exclude users missing a scorable decision in either order, including `insufficient`, from WR only.

**Best-match and valid coverage (Q2).** Use the held-out targets with a scored P5 row for both methods and both orders. For each method, target and order, let $s(x,t)$ be the P5 semantic score and $q(x)$ the P3 quality of caption $x$.

- BM takes $\max_x s(x,t)$ over all candidates, independent of quality.
- VC gives a target one hit if at least one caption satisfies both $s(x,t)\geq 2$ and $q(x)=2$. Match quality by generation ID after each shuffle. An uncertain P3 quality cannot establish a hit.

Average each metric over the comparable targets and both orders within each user. Exclude users without comparable targets from these metrics. A missing or uncertain P5 row removes the target from both sides of the comparison.

**Incremental valid coverage (Q3).** Apply the same VC rule to the incremental subset defined below. Users without a comparable incremental target can still contribute to Q1 and Q2.

**Panel mean.** Report the first method's WR and subtract the baseline from the first method for the other three metrics. Keep $\Delta\mathrm{BM}$ on the original score scale and multiply the VC and IVC differences by $100$ for percentage points. Average each column across the supplied judges with equal weights and full precision. Round only for display. If any supplied judge has no eligible users for a metric, that judge's score and the panel mean for that column are `null`.

### Incremental Valid Coverage

P1 builds target aspects. P2 aggregates direct, related, and uncertain evidence over the complete observed history. Aspect states are assigned in this order:

1. `observed`: at least two direct observations.
2. `uncertain`: not observed and at least one uncertain observation.
3. `weak_observed`: exactly one direct observation.
4. `weak_partial`: no direct observation and at least one related observation.
5. `not_observed`: none of the above.

Incremental targets belong to `weak_observed`, `weak_partial`, or `not_observed` aspects. The [IVC-only input](DATA.md#ivc-only) supplies these target IDs and precomputed validity values. It uses the same target intersection and user weighting as Q3.

