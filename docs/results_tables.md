# ssdiff — Results Tables

Reference list of every view that ships with `ssdiff`: columns, defaults, and how to change what's printed or exported.

For usage patterns (`to_df`, `save`, `cols=…`, callable resizing) see [`results.md`](results.md).

---

## How defaults work

Every tabular and scalar view declares two things:

- `_columns` — the **full** ordered tuple of every available column.
- A default subset, registered by class name in `ssdiff.results.display.DEFAULT_COLS`.

The default applies uniformly to `__repr__`, `to_text`, `to_html`, `to_dict`, `to_records`, `to_df`, and `save()` — "what you see is what you save". Iteration (`for row in view: …`) is unaffected: rows are always the full domain dataclass.

### Changing the column subset

Three layers, from most local to most global:

```python
# 1. One call only (never mutates defaults)
result.words.save("w.csv", cols=["word", "cos_beta"])   # explicit subset
result.words.save("w.csv", cols="all")                  # escape — every column
result.words.to_df(cols=["word", "cos_beta"])

# 2. Override the registry for a single view class (process-wide)
from ssdiff.results import display
display.DEFAULT_COLS["WordsView"] = ("side", "rank", "word", "cos_beta", "contrast")

# 3. Silence the save-hint footer on all reprs
from ssdiff import set_repr_hints
set_repr_hints(False)
```

`cols=` resolution rules:

| Value | Resolves to |
|---|---|
| `None` (omitted) | registry default for that class; falls through to full `_columns` if no entry |
| `"all"` | every column in `_columns` |
| explicit sequence | validated against `_columns` — unknown names warn and drop |

### Changing row caps

Row-cap knobs are **per view**, not global. Each size-bearing view is callable:

| View | Default cap | How to change |
|---|---|---|
| `result.words.pos` / `.neg` | 20 (one-side) | `words.pos(50)`, `words.pos(None)` for all |
| `result.docs.pos() / .neg()` | 20 | `docs.pos(50)`, `docs.neg(50)` |
| `result.docs.misdiagnosed()` | 20, `direction="both"` | `docs.misdiagnosed(10, direction="over"\|"under")` |
| `result.clusters.pos` / `.neg` | `topn=100` neighbors → auto-K clusters | `clusters.pos(topn=50, k=5, k_min=2, k_max=10, min_cluster_size=2, random_state=2137)` |
| `result.snippets` | `top_per_side=30` | `snippets(top_per_side=200, min_cosine=0.4, n_jobs=-1)` |
| Everything else (slicing) | `view[:k]` | returns a `_no_trunc=True` sub-view |
| Terminal display only | `DEFAULT_MAX_ROWS = 20` (10 for snippet views, 50 for `DocsView`) | `view.to_text(max_rows=50)` |
| On save only | — | `view.save("x.csv", k=50)` caps without recomputing |

Cluster and snippet reruns with different parameters are cached separately — the original call's view remains available until you call `result.clear_cache("clusters")` / `.clear_cache("snippets")`.

---

## Continuous results — `PLSResult` / `PCAOLSResult` / `RegressionResult`

### `stats` — `StatsView` (ScalarView, PLS) / `OLSStatsView` (PCA+OLS)

| column | default | note |
|---|:---:|---|
| `backend` | ✓ | identifies which fit produced this |
| `r2` | ✓ | headline fit quality |
| `r2_adj` | ✓ (OLS) | **OLS only** — PLS omits this column |
| `pvalue` | ✓ | headline significance |
| `n_raw` |  | derivable from `n_kept + n_dropped` |
| `n_kept` | ✓ | sample actually modelled |
| `n_dropped` |  | diagnostic — surface via `cols="all"` |
| `y_mean` |  | describes input `y`, not the fit |
| `y_std` |  | same |
| `beta_norm` |  | internal scale; `iqr_effect` is the interpretable version |
| `delta` |  | `0.1 · beta_norm · y_std` — engineering quantity |
| `iqr_effect` | ✓ | interpretable effect size: Q4−Q1 change in `y` |
| `y_corr_pred` |  | ≈ `√r²` for a linear fit without a formula — duplicate signal |

### `fit_info` — `FitInfoView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `n_components` | ✓ | PLS k; PCA regression K |
| `p_at_k` | ✓ | `fit_pls`: the k the test runs at (1 for `k="auto"`) |
| `n_splits` |  | `fit_pls` test config — on `.test` |
| `random_state` | ✓ | `fit_pls` seed |
| `k_min` / `k_max` / `k_step` |  | PCA-sweep config — on `.sweep` |
| `best_k` |  | PCA-sweep output — on `.sweep` |
| `pca_k_source` |  | `fit_regression`: `"sweep"` or `"fixed"` |
| `formula` |  | formula given to `fit_pls` / `fit_regression` |
| `family` |  | `fit_regression`: glmm family |
| `ssd_gradients` |  | `fit_pls`, `fit_regression`: number of gradients returned |
| `rotate` |  | `fit_pls`, `fit_regression`: `"docs"` for N > 1, the rotation on document scores; `None` for one gradient |

### `words` — `WordsView` (tabular)

| column | default | note |
|---|:---:|---|
| `side` | ✓ | `"pos"` / `"neg"` |
| `rank` | ✓ | 1-based, per side |
| `word` | ✓ | vocabulary token |
| `cos_beta` | ✓ | cosine similarity to the semantic gradient |
| `contrast` |  | group-only; `None` for continuous |

### `words.pos` / `.neg` — `WordsViewSided`

Same columns + same defaults as `WordsView`. Row cap default = 20 (per side). Use `words.pos(50)` or `words.pos(None)` to resize.

### `clusters.pos` / `.neg` — `ClustersViewSided`

| column | default | note |
|---|:---:|---|
| `cluster_id` | ✓ | |
| `side` |  | implied by the `.pos` / `.neg` accessor |
| `size` | ✓ | |
| `coherence` | ✓ | mean pairwise cosine among members |
| `centroid_cos_beta` | ✓ | |
| `contrast` |  | group-only |
| `top_words` | ✓ | comma-joined top-5 cluster words by `cos_centroid` desc (eager, cheap) |
| `top_snippet` |  | text of the highest-cosine snippet in this cluster; **opt-in** via `cols="all"` or explicit cols list (filling triggers full snippet extraction on first request); clipped to 40 chars in repr, full text in exports |

**Zoom:** `clusters.pos(cluster_id)` filters to one cluster. The repr appends a "Top 5 cluster snippets" sub-table (columns `seed`, `cosine`, `doc_id`, `text_window`) — independent of the `top_snippet` column on the main row. Pass `clusters.pos(cluster_id, top_snippets=N)` to resize the sub-table. Without an attached text, the sub-table is replaced by `(attach texts to populate)`. `save()` on a zoomed view writes only the 1-row summary (`cols="all"` to include `top_snippet`); the snippet table is reached via `clusters.pos(cluster_id).snippets.save(...)`.

### `clusters.pos(cid).words` — `ClusterWordsView`

| column | default | note |
|---|:---:|---|
| `cluster_id` | ✓ | kept so rows stand alone when saved |
| `side` |  | implied by parent `ClustersViewSided` |
| `word` | ✓ | |
| `cos_centroid` | ✓ | |
| `cos_beta` | ✓ | |
| `contrast` |  | group-only |

### `snippets` — `SnippetsView` (+ `SnippetsViewSided`)

| column | default | note |
|---|:---:|---|
| `snippet_id` |  | internal numbering |
| `side` | ✓ | |
| `doc_id` | ✓ | jump point — `result.docs.id(doc_id)` |
| `cosine` | ✓ | alignment along β |
| `seed` | ✓ | which lexicon term anchored this snippet |
| `start_token_idx` / `end_token_idx` |  | reconstruction detail |
| `start_sent_idx` / `end_sent_idx` |  | reconstruction detail |
| `text_window` | ✓ | "what does this mean" column; truncated to 40 chars in terminal |
| `text_surface` |  | full enclosing sentence(s) |
| `text_lemmas` |  | the enclosing sentence(s) as the tokens used in the fit |
| `cluster_id` |  | set when clusters were computed |
| `contrast` |  | group-only |

### `docs` — `DocsView`

| column | default | note |
|---|:---:|---|
| `doc_id` | ✓ | position of the document in the text given to `SSD` |
| `y_true` | ✓ | |
| `y_hat` | ✓ | the text's score on the y scale; for a non-Gaussian `fit_regression`, the model's fitted mean on the response scale |
| `residual` | ✓ | `y_true` minus `model`'s fitted value (`fit_regression`), or the PLS fit's residual on y with the covariates taken out (`fit_pls` with a formula), so the covariates are taken out of it while `y_hat` is the text's part only; otherwise `y_true − y_hat` |
| `alignment_score` | ✓ | cosine along β — complementary to `y_hat` |

Default = full. Nothing to prune.

### `test` — `PLSTestView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `name` | ✓ | `"split_exact"` or `"split_nb"`, whichever plskit ran |
| `pvalue` | ✓ | |
| `split_r2` | ✓ | held-out split statistic |
| `n_splits` |  | config — reachable via `.params` |
| `random_state` |  | config |

### `test` — `PCAOLSTestView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `name` | ✓ | `"f_test"` or `"lrt"` |
| `pvalue` | ✓ | |
| `statistic` | ✓ | F for `"f_test"`, χ² for `"lrt"` |
| `df` | ✓ | the number of components K |
| `df_resid` | ✓ | the F-test's residual df; `None` for `"lrt"` |
| `r2_delta` | ✓ | R² the components add; NaN unless the model is OLS |

Rerun is a no-op; the test is analytic.

### `test` — `RegressionTestView` (RegressionResult)

One row per test. No registered default subset, so the default is every column.

| column | default | note |
|---|:---:|---|
| `label` | ✓ | empty for the all-text test; a text's name for a per-text test (several texts); a term such as `sex:ssd(essay)` for a per-term test |
| `name` | ✓ | `"f_test"` or `"lrt"` for the tests that compare two fits; `"wald_f"` or `"wald_chisq"` for a term |
| `pvalue` | ✓ | |
| `statistic` | ✓ | F or χ² |
| `df` | ✓ | tested coefficients |
| `df_resid` | ✓ | residual df of an F test; `None` for χ² tests |
| `r2_delta` | ✓ | R² the tested terms add; NaN unless the model is OLS; `None` on Wald rows |

Rows iterate as `TermTest` dataclasses.

### `covariates` — `CovariatesView` (PCAOLSResult, RegressionResult)

| column | default | note |
|---|:---:|---|
| `term` | ✓ | coefficient name in `model`; a factor gives one row per level after the first |
| `estimate` | ✓ | on y's scale; link scale for a non-Gaussian `fit_regression` model |
| `se` | ✓ | |
| `statistic` | ✓ | t or z, as in `model.summary()` |
| `p_value` | ✓ | |
| `ci_low`, `ci_high` | ✓ | 95% bounds from `model.confint()` |

One row per coefficient of the formula, with the text held fixed (the K components, also inside an interaction; their own rows are left out). Empty without a formula.

### `sweep` — `SweepView` (PCAOLSResult only)

One row per K tested.

| column | default | note |
|---|:---:|---|
| `k` | ✓ | |
| `var_explained` | ✓ | |
| `mean_coherence` |   | |
| `mean_abs_cosb` |   | |
| `aggregate` |   | |
| `n_clusters` |   | |
| `total_size` |   | |
| `beta_delta_1_minus_cos` |   | |
| `interp_hat` |   | |
| `interp_resid` |   | |
| `interp_resid_z` |   | |
| `interp_auck` | ✓ | |
| `stab_good_raw` |   | |
| `stab_z_raw` |   | |
| `stab_auck_raw` | ✓ | |
| `joint_score` | ✓ | |

### Term leaves — `res['sexM:ssd(essay)']` (RegressionResult)

A leaf is a `PCAOLSResult`. Its `words`, `clusters`, `snippets` and `docs` have the columns above. Its `pvalue` and `test` are the fit's all-text test. On the container, `res.stats` leaves `beta_norm`, `delta` and `iqr_effect` empty, because each leaf has its own. `res.fit_info` and `res.sweep` are those of the first leaf; with several texts they are dicts keyed by text name.

### Gradient leaves — `res['dim-1']` (`fit_pls` and `fit_regression`, `ssd_gradients > 1`)

`res.pls_info` and the per-leaf `res['dim-1'].stats` have the same columns as on `MultiPLSResult`: see [`pls_info`](#pls_info--plsinfoview-scalarview) and [per-leaf `stats`](#per-leaf-stats--resdim-1stats--plscomponentstatsview-scalarview). Such a leaf has no `outcomes`; its `words`, `clusters` and `snippets` have the columns above.

---

## `GroupResult`

### `stats` — `GroupStatsView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `G` | ✓ | number of groups |
| `n_kept` | ✓ | |
| `n_perm` |  | config — on `.test.params` |
| `correction` |  | same |
| `random_state` |  | same |
| `pvalue` | ✓ | omnibus p |

### `test` — `GroupTestView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `name` | ✓ | |
| `pvalue` | ✓ | canonical p — same value as `omnibus_p` |
| `omnibus_T` | ✓ | omnibus test statistic |
| `omnibus_p` |  | redundant with `pvalue` |
| `G` |  | on `.stats` |
| `n_kept` |  | on `.stats` |
| `n_perm` |  | config |
| `correction` |  | config |
| `random_state` |  | config |

### `pairs` — `PairsListView`

| column | default | note |
|---|:---:|---|
| `contrast` | ✓ | `"g1_g2"` |
| `g1` |  | encoded in `contrast` |
| `g2` |  | encoded in `contrast` |
| `T` | ✓ | observed cosine distance |
| `p_raw` |  | users should read corrected value |
| `p_corrected` | ✓ | headline p after correction |
| `cohens_d` | ✓ | standardized effect size |
| `n_g1` |  | stable within a GroupResult; on `.stats` |
| `n_g2` |  | same |
| `contrast_norm` |  | internal diagnostic |

Tuple-key lookup `gr.pairs[('g1', 'g2')]` returns the raw `Pair` dataclass directly. Canonical order only — reverse order raises `KeyError`, no sign-flip.

### Per-pair views — `gr[('g1', 'g2')].words` / `.clusters` / `.snippets`

`gr[('g1', 'g2')]` returns a `PairResult` for that pair. Its `.words`, `.clusters`, and `.snippets` attributes dispatch to the same view classes as continuous results, with the `contrast` column populated (`"g1_g2"`) rather than `None`. Canonical order only — reverse-order access `gr[('g2', 'g1')]` raises `KeyError` naming the canonical order.

**`gr[('g1', 'g2')].words` — `WordsView`**

Same columns and defaults as the continuous `WordsView` (see above). `contrast` is `"g1_g2"`.

**`gr[('g1', 'g2')].clusters.pos` / `.neg` — `ClustersViewSided`**

Same columns and defaults as the continuous `ClustersViewSided`. `contrast` is populated on every row.

**`gr[('g1', 'g2')].clusters.pos.words` — `ClusterWordsViewSided`**

Same columns and defaults as the continuous `ClusterWordsViewSided`. `contrast` is populated.

**`gr[('g1', 'g2')].snippets` — `SnippetsView`**

**`gr[('g1', 'g2')].snippets.pos` / `.neg` — `SnippetsViewSided`**

Same columns and defaults as the continuous `SnippetsView` / `SnippetsViewSided`. `contrast` is populated.

*Power-user shortcut:* top-level paired containers also accept tuple indexing directly — `gr.words[('g1', 'g2')]`, `gr.clusters[('g1', 'g2')]`, `gr.snippets[('g1', 'g2')]` — skipping the `PairResult` construction when you only need one view (canonical order only).

---

## `MultiPLSResult`

Every view below has no registered default subset, so the default is the full column list. Per-leaf `.words` / `.clusters` / `.snippets` (`res['dim-1'].words` etc.) reuse the continuous views and defaults documented above.

### `stats` — `MultiPLSStatsView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `n` | ✓ | documents in fit |
| `q` | ✓ | number of outcomes |
| `ssd_gradients` | ✓ | number of dimensions |
| `rotate` | ✓ | `None`, `"words"` or `"outcomes"` |
| `cov_explained` | ✓ | share of squared cross-covariance captured by the dimensions; the same for every `rotate` |
| `pvalue` | ✓ | LV1 test p-value; `NaN` if no test info |

### `pls_info` — `PLSInfoView` (ScalarView)

On `MultiPLSResult`, and on a result from `fit_pls` or `fit_regression` with `ssd_gradients=N`, N > 1.

| column | default | note |
|---|:---:|---|
| `ssd_gradients` | ✓ | number of dimensions |
| `rotate` | ✓ | `None`, `"words"` or `"outcomes"` for `fit_multipls`; `"docs"` for `fit_pls` and `fit_regression` |
| `order` | ✓ | `fit_multipls`: dimension permutation from the reordering after rotation (identity when `rotate=None`); `None` for `fit_pls` and `fit_regression` |
| `signs` | ✓ | `fit_multipls`: per-dimension sign flip, largest outcome loading made positive; `None` for `fit_pls` and `fit_regression` |
| `kaiser_normalized` | ✓ | varimax Kaiser row-normalisation flag |
| `sweeps` | ✓ | varimax pairwise-sweep count; 0 without varimax |
| `V_converged` | ✓ | final varimax criterion value |
| `random_state` | ✓ | the fit's seed |

### `test` — `MultiPLSTestView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `name` | ✓ | `"split_exact"` |
| `pvalue` | ✓ | LV1 test; does not depend on `rotate` |
| `statistic` | ✓ | held-out LV1 correlation |
| `n_splits` | ✓ | |
| `n_perm` | ✓ | |
| `random_state` | ✓ | |

Rerun with `res.test(n_splits=..., n_perm=..., seed=...)`.

### `outcomes` — `res['dim-1'].outcomes` — `OutcomesView` (tabular)

| column | default | note |
|---|:---:|---|
| `outcome` | ✓ | outcome name, or the group name on a group row |
| `group` | ✓ | group the outcome belongs to; `None` without groups or for ungrouped outcomes |
| `loading` | ✓ | outcome loading on this dimension; on a group row, the plain mean of the group's outcome loadings (outcomes scored in opposite directions cancel) |

With `outcome_groups`, one extra row per group follows the per-outcome rows.

### Per-leaf `stats` — `res['dim-1'].stats` — `PLSComponentStatsView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `cov_share` | ✓ | this dimension's share of the squared cross-covariance of all dimensions (with y, for `fit_pls` and `fit_regression`); sums to 1 over the dimensions |
| `score_corr` | ✓ | in-sample correlation of the word-side and outcome-side scores; for `fit_pls` and `fit_regression`, of the dimension's score with y, which can be negative |

---

## `ContrastResult`

### `stats` — `ContrastStatsView` (ScalarView)

| column | default | note |
|---|:---:|---|
| `cos_g1_g2` | ✓ | cosine of the two gradients |
| `diff_norm` | ✓ | length of `unit(g1) − unit(g2)` before it is normalized |

`words` and `clusters` have the continuous columns, with `contrast` empty.

---

## `LexiconResult`

### `stats` — `LexiconStatsView` (ScalarView)

Columns: `var_type`, `n_docs`, `n_tokens`. Default = full.

### `suggestions` — `SuggestionsView`

| column | default | note |
|---|:---:|---|
| `rank` | ✓ | orders the table meaningfully |
| `token` | ✓ | |
| `freq` | ✓ | trust signal for the correlation |
| `cov_all` |  | coverage is secondary; `corr` drives ranking |
| `cov_bal` |  | same |
| `corr` | ✓ | primary ranking signal |
| `pvalue` | ✓ | |
| `direction` | ✓ | `"positive" \| "negative" \| "none"` |

### `summary` — `SummaryView` (ScalarView; present only after `evaluate_lexicon`)

| column | default | note |
|---|:---:|---|
| `docs_any` | ✓ | docs with ≥ 1 lexicon hit |
| `cov_all` | ✓ | headline coverage |
| `q1` |  | quartile breakdown — secondary |
| `q4` |  | same |
| `corr_any` | ✓ | headline lexicon↔y correlation |
| `hits_mean` |  | mean can be noisy with skewed counts |
| `hits_median` | ✓ | robust central tendency |
| `types_mean` |  | — |
| `types_median` |  | niche vs. `hits_median` |
| `group_cov` |  | only populated when groups are provided |

---

## Quick recipes

```python
# Change a default globally, process-wide
from ssdiff.results import display
display.DEFAULT_COLS["SnippetsView"] = (
    "side", "doc_id", "cosine", "seed", "text_window", "text_surface"
)

# One-off: save everything, including diagnostic columns
result.snippets.save("snippets_full.csv", cols="all")

# One-off: a bespoke column order
result.docs.to_df(cols=["doc_id", "y_hat", "y_true", "residual"])

# Resize a view before exporting
result.words.pos(50).save("top50_pos.xlsx")     # needs ssdiff[results]
result.words.pos.save("top50_pos.csv", k=50)    # equivalent

# Clear specific caches
result.clear_cache("clusters")
result.clear_cache("snippets")
result.clear_cache()     # everything

# Disable save-hint footers in all reprs
from ssdiff import set_repr_hints
set_repr_hints(False)
```

---

## See also

- [`results.md`](results.md) — usage patterns for views, reports, reruns.
- [`api_reference.md`](api_reference.md) — fit methods that produce these results.
- [`architecture.md`](architecture.md) — how views compose internally.
