"""MultiPLSResult — PLS3 fit of several outcomes, one leaf per dimension.

Container of ``_PLSComponentResult`` leaves keyed by ``"dim-1"``,
``"dim-2"``, …. Mirrors the ``GroupResult`` / ``PairResult`` pattern: one
shared ``.test`` on the container, one ``.beta`` / ``.words`` /
``.outcomes`` / etc. per leaf. ``PLSResult`` and ``PCAOLSResult`` hold the
same leaves, without ``.outcomes``, for ``fit_pls(ssd_gradients=N)`` and
``fit_regression(ssd_gradients=N)``.

Access patterns (canonical):
- ``res["dim-1"]`` → ``_PLSComponentResult`` for one (rotated) dimension
- ``res["dim-1"].outcomes`` → outcome loadings on that dimension
- ``res.test(...)`` → rerun the LV1 test at the container level
- ``res.pls_info`` → ``{ssd_gradients, rotate, order, signs, rotation diagnostics}``;
  ``order`` and ``signs`` hold values for ``fit_multipls`` only

Power-user shortcuts (same data, different angle):
- ``res.words["dim-1"]`` → same as ``res["dim-1"].words``; returned by
  the ``_ShimView`` inherited from ``_MultiContainer``.
"""

from __future__ import annotations

import numpy as np

from ssdiff.results.core import ScalarView, TestView, View
from ssdiff.results.multi_container import _MultiContainer
from ssdiff.results.schema import Outcome
from ssdiff.results.single_result import _SingleResult


def _dim_label(key: str) -> str:
    """``"dim-2"`` → ``"Dim 2"``: a dimension leaf's heading in reprs, reports and the results page."""
    if key.startswith("dim-"):
        return f"Dim {key.split('-', 1)[1]}"
    return str(key)


def _dimension_sections(result, n_words: int | None) -> list:
    """Report sections of a result's dimension leaves.

    Shared by ``MultiPLSResult`` and a ``PLSResult`` or ``PCAOLSResult`` fit
    with ``ssd_gradients > 1``: rotation diagnostics, one row per dimension, then
    each dimension's outcome loadings (PLS3 leaves only) and, when
    ``n_words`` is set and embeddings are attached, its top words per pole.
    """
    from ssdiff.results.format import fmt_r
    from ssdiff.results.report import Section

    pi = next(iter(result.pls_info))
    sections = [
        Section(
            title="Rotation",
            kind="kv",
            rows=[
                ("kaiser_normalized", pi["kaiser_normalized"]),
                ("sweeps", pi["sweeps"]),
                ("V_converged", f"{pi['V_converged']:.4f}"),
            ],
        ),
        Section(
            title="Dimensions",
            kind="table",
            headers=["dim", "cov_share", "score_corr"],
            rows=[
                [_dim_label(key), fmt_r(leaf.stats.cov_share),
                 fmt_r(leaf.stats.score_corr, signed=True)]
                for key, leaf in result._leaves.items()
            ],
            numeric=[False, True, True],
        ),
    ]
    for key, leaf in result._leaves.items():
        heading = _dim_label(key)
        if hasattr(leaf, "outcomes"):
            sections.append(Section(
                title=f"{heading} — outcomes",
                kind="table",
                headers=["outcome", "group", "loading"],
                rows=[
                    [o.outcome, o.group if o.group is not None else "-",
                     fmt_r(o.loading, signed=True)]
                    for o in leaf.outcomes
                ],
                numeric=[False, False, True],
            ))
        if n_words and result.embeddings is not None:
            pos = [w for w in leaf.words if w.side == "pos"][:n_words]
            neg = [w for w in leaf.words if w.side == "neg"][:n_words]
            sections.append(Section(
                title=f"{heading} — words",
                kind="table",
                headers=["side", "rank", "word", "cos_β"],
                rows=[
                    [w.side, w.rank, w.word, fmt_r(w.cos_beta, signed=True)]
                    for w in pos + neg
                ],
                numeric=[False, True, False, True],
            ))
    return sections


# ---------- OutcomesView ----------

class OutcomesView(View[Outcome]):
    """Tabular view of outcome loadings (``V_rot`` column) on one dimension."""

    _name = "outcomes"
    _columns = ("outcome", "group", "loading")

    def __init__(self, rows: list[Outcome], *, _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return OutcomesView(self._rows[i], _no_trunc=True)
        return self._rows[i]


# ---------- per-dimension stats ----------

class PLSComponentStatsView(ScalarView):
    """Scalar view exposing one dimension's share of cross-covariance and score correlation."""

    _name = "stats"
    _columns = ("cov_share", "score_corr")

    def __init__(self, *, cov_share: float, score_corr: float):
        super().__init__()
        self._row = {"cov_share": float(cov_share), "score_corr": float(score_corr)}

    def __iter__(self):
        yield dict(self._row)


class _PLSComponentResult(_SingleResult):
    """One rotated dimension: a leaf inside ``MultiPLSResult``, ``PLSResult`` or ``PCAOLSResult``.

    ``key`` is ``"dim-1"`` / ``"dim-2"`` / …. The container computes the
    leaf's ``beta``, ``stats`` and, for PLS3 only, ``outcomes`` rows.
    ``beta`` is in the raw doc-vector space of the standard fit's ``beta``.
    For ``fit_pls`` and ``fit_regression`` it is one part of that fit's beta,
    and the leaves sum to it. For ``fit_multipls`` it is a rotated weight
    column divided by ``X_scale``.

    Has no independent ``.test`` and no p-value — use ``container.test(...)``.
    """

    _access = ("stats", "outcomes", "words", "clusters", "snippets")
    _arrays = ("x", "beta", "gradient", "alignment_scores")

    def __init__(self, *, container, key: str, beta: np.ndarray,
                 stats: PLSComponentStatsView, outcomes: OutcomesView | None = None):
        self._container = container
        self._key = key

        super().__init__(
            x=None,
            beta=beta,
            embeddings=container.embeddings,
            text=container.text,
            lexicon=container.lexicon,
            window=container.window,
            sif_a=container.sif_a,
        )
        # _x is served lazily through the .x property from the container.
        self._x = None
        self.stats = stats
        if outcomes is None:
            self._access = ("stats", "words", "clusters", "snippets")
        else:
            self.outcomes = outcomes

    @property
    def x(self) -> np.ndarray:
        """Container's x — shared read-only view, no per-leaf copy."""
        return self._container._x

    @property
    def words(self):
        """Words view tagged with this leaf's key as the contrast."""
        from ssdiff.results.continuous_result import WordsView

        cache_key = ("words", ())
        if cache_key in self._cache:
            return self._cache[cache_key]
        self._require_resource("embeddings", "words")

        rows = self._compute_words_rows(contrast=self._key)

        view = WordsView(rows)
        self._cache[cache_key] = view
        return view

    def _pole_names(self) -> tuple[str, str] | None:
        # A leaf of one fit is a part of that fit's beta, so in standardized
        # space its positive pole is the way that raises the prediction
        # (F_i' coef = size_i² ≥ 0). A PLS3 dimension has several
        # outcomes, so it has no such pole.
        from ssdiff.results.continuous_result import ContinuousResult
        c = self._container
        if isinstance(c, ContinuousResult):
            return c._pole_names()
        return None

    def __getstate__(self):
        state = super().__getstate__()
        state["_container"] = None
        return state


# ---------- PLSInfoView ----------

class PLSInfoView(ScalarView):
    """Scalar view exposing the rotation diagnostics of a fit's gradients (count, rotation, order, signs).

    ``order`` and ``signs`` are ``None`` for ``fit_pls`` and ``fit_regression``: those
    leaves are parts of one beta, with no reordering or sign flip to record.
    """

    _name = "pls_info"
    _columns = (
        "ssd_gradients", "rotate", "order", "signs",
        "kaiser_normalized", "sweeps", "V_converged", "random_state",
    )

    def __init__(
        self, *,
        ssd_gradients: int,
        rotate: str | None,
        rotation_meta: dict,
        random_state: int | None,
        order: np.ndarray | None = None,
        signs: np.ndarray | None = None,
    ):
        super().__init__()
        self._row = {
            "ssd_gradients": int(ssd_gradients),
            "rotate": rotate,
            "order": None if order is None else tuple(int(i) for i in order),
            "signs": None if signs is None else tuple(float(s) for s in signs),
            "kaiser_normalized": rotation_meta["kaiser_normalized"],
            "sweeps": rotation_meta["sweeps"],
            "V_converged": rotation_meta["V_converged"],
            "random_state": random_state,
        }

    def __iter__(self):
        yield dict(self._row)


# ---------- MultiPLSStatsView ----------

class MultiPLSStatsView(ScalarView):
    """Scalar view exposing model-level stats for MultiPLSResult."""

    _name = "stats"
    _columns = ("n", "q", "ssd_gradients", "rotate", "cov_explained", "pvalue")

    def __init__(self, *, n: int, q: int, ssd_gradients: int, rotate: str | None,
                 cov_explained: float, pvalue: float | None):
        super().__init__()
        self._row = {
            "n": int(n),
            "q": int(q),
            "ssd_gradients": int(ssd_gradients),
            "rotate": rotate,
            "cov_explained": float(cov_explained),
            "pvalue": float(pvalue) if pvalue is not None else float("nan"),
        }

    def __iter__(self):
        yield dict(self._row)


# ---------- MultiPLSTestView ----------

class MultiPLSTestView(TestView):
    """`.test` for MultiPLSResult — plskit's ``test_method="auto"`` PLS3 test at LV1.

    Statistic is the held-out LV1 correlation (``tanh`` of the mean
    Fisher-z over splits); the p-value is rotation-independent. Leaves
    carry no p-value.
    """

    _columns = ("name", "pvalue", "statistic", "n_splits", "n_perm", "random_state")
    _default_name = "auto"

    _DEFAULTS = dict(n_splits=None, n_perm=1000, seed=None)

    def _run(self, name, params):
        import plskit

        # Same rule as PLSTestView._run: the stored name is what "auto" picked.
        if name not in ("auto", self._test_name):
            raise TypeError(
                f"MultiPLSTestView only runs plskit's test_method='auto' "
                f"(got {name!r}). Pass kwargs only: "
                f".test(n_splits=..., n_perm=..., seed=...)."
            )
        unknown = set(params) - set(self._DEFAULTS)
        if unknown:
            raise TypeError(
                f"{type(self).__name__} got unexpected kwargs {sorted(unknown)!r}; "
                f"accepted: {tuple(self._DEFAULTS)!r}"
            )
        merged = {**self._DEFAULTS, **params}
        parent = self._parent
        r = plskit.pls3_confirmatory_test(
            parent._x, parent._y_raw, 1,
            test_method="auto",
            args={"n_perm": int(merged["n_perm"]),
                  **({} if merged["n_splits"] is None else {"n_splits": int(merged["n_splits"])})},
            pre_standardized_X=False,
            pre_standardized_Y=False,
            seed=merged["seed"],
        )
        info = {
            "pvalue": float(r.pvalue),
            "statistic": float(r.statistic),
            "n_splits": r.n_splits,
            "n_perm": r.n_perm,
            "random_state": r.seed,
        }
        return r.test_method, info

    def _on_rerun(self):
        self._parent._refresh_pvalue(self.pvalue)

    def _rerun_hint(self) -> str:
        return "Rerun: .test(n_splits=..., n_perm=..., seed=...)"


# ---------- MultiPLSResult ----------

class MultiPLSResult(_MultiContainer):
    """Container of ``_PLSComponentResult`` leaves — PLS3 dimensions.

    Typical use::

        res = ssd.fit_multipls(ssd_gradients=2, rotate="outcomes")
        res["dim-1"].outcomes      # outcome loadings on dimension 1
        res["dim-1"].words         # top words along dimension 1
        res.test(n_splits=100, n_perm=2000, seed=42)  # rerun the LV1 test
        res.pls_info               # rotation diagnostics
    """

    _access = (
        "stats", "pls_info", "test",
        "words", "clusters", "snippets",
        "beta", "gradient", "beta_norm", "alignment_scores",
        "outcome_names", "outcome_groups",
        "report()", "save_page(...)", "test(...)", "attach(...)",
    )
    _arrays = (
        "x", "y", "U", "V", "U_rot", "V_rot", "singular_values",
        "x_scores", "y_scores", "R",
    )

    def __init__(
        self,
        *,
        x: np.ndarray,
        y: np.ndarray,
        U: np.ndarray,
        V: np.ndarray,
        U_rot: np.ndarray,
        V_rot: np.ndarray,
        singular_values: np.ndarray,
        x_scores: np.ndarray,
        y_scores: np.ndarray,
        R: np.ndarray,
        order: np.ndarray,
        signs: np.ndarray,
        rotation_meta: dict,
        rotate: str | None,
        cov_explained: float,
        outcome_names: list[str],
        outcome_groups: dict[str, list[str]] | None,
        X_scale: np.ndarray,
        test_name: str | None,
        test_info: dict | None,
        # The following echo SSD state for reconstruction & re-running tests.
        embeddings=None, text=None, lexicon=None,
        window: int = 3, sif_a: float | None = 1e-3,
        random_state: int | None = None,
    ):
        super().__init__()
        self._x = np.asarray(x, dtype=np.float64)
        self._y_raw = np.asarray(y, dtype=np.float64)
        self.U = np.asarray(U, dtype=np.float64)
        self.V = np.asarray(V, dtype=np.float64)
        self._U_rot = np.asarray(U_rot, dtype=np.float64)
        self.U_rot = self._U_rot
        self.V_rot = np.asarray(V_rot, dtype=np.float64)
        self.singular_values = np.asarray(singular_values, dtype=np.float64)
        self.x_scores = np.asarray(x_scores, dtype=np.float64)
        self.y_scores = np.asarray(y_scores, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self._X_scale = np.asarray(X_scale, dtype=np.float64)

        self.ssd_gradients = int(self.U_rot.shape[1])
        self.rotate = rotate
        self.outcome_names = list(outcome_names)
        self.outcome_groups = (
            {g: list(m) for g, m in outcome_groups.items()}
            if outcome_groups is not None else None
        )
        self.random_state = random_state

        self.embeddings = embeddings
        self.text = text
        self.lexicon = set(lexicon) if lexicon else set()
        self.window = int(window)
        self.sif_a = None if sif_a is None else float(sif_a)

        pvalue = (test_info or {}).get("pvalue", float("nan"))
        self.stats = MultiPLSStatsView(
            n=self._x.shape[0], q=self._y_raw.shape[1], ssd_gradients=self.ssd_gradients,
            rotate=rotate, cov_explained=cov_explained, pvalue=pvalue,
        )

        self.pls_info = PLSInfoView(
            ssd_gradients=self.ssd_gradients,
            rotate=rotate,
            order=order,
            signs=signs,
            rotation_meta=rotation_meta,
            random_state=random_state,
        )

        self.test = MultiPLSTestView(
            parent=self,
            name=test_name,
            info=test_info,
        )

        self._leaves = self._build_leaves()

    # ------ property for x/y shims consistent with GroupResult ---------
    @property
    def x(self) -> np.ndarray:
        return self._x

    @property
    def y(self) -> np.ndarray:
        return self._y_raw

    # ------ leaf construction & key formatting ---------------------------
    def _build_leaves(self) -> dict:
        sigma2 = self.singular_values ** 2
        groups = self.outcome_groups or {}
        group_of = {name: g for g, members in groups.items() for name in members}
        leaves: dict = {}
        for i in range(self.ssd_gradients):
            # c_i = (R' Σ² R)_ii — dimension i's squared cross-covariance.
            c_i = float(self.R[:, i] ** 2 @ sigma2)
            stats = PLSComponentStatsView(
                cov_share=c_i / float(sigma2.sum()),
                score_corr=float(np.corrcoef(self.x_scores[:, i], self.y_scores[:, i])[0, 1]),
            )
            rows = [
                Outcome(outcome=name, group=group_of.get(name), loading=float(v))
                for name, v in zip(self.outcome_names, self.V_rot[:, i])
            ]
            by_name = {r.outcome: r.loading for r in rows}
            rows += [
                Outcome(outcome=g, group=g,
                        loading=float(np.mean([by_name[n] for n in members])))
                for g, members in groups.items()
            ]
            key = f"dim-{i+1}"
            leaves[key] = _PLSComponentResult(
                container=self, key=key, beta=self._U_rot[:, i] / self._X_scale,
                stats=stats, outcomes=OutcomesView(rows),
            )
        return leaves

    def _key_to_str(self, key: str) -> str:
        return key.replace("-", "_")

    def _key_repr(self, key: str) -> str:
        return _dim_label(key)

    def __setstate__(self, state):
        self.__dict__.update(state)
        for leaf in self._leaves.values():
            leaf._container = self

    # ------ p-value refresh (called from MultiPLSTestView._on_rerun) -----
    def _refresh_pvalue(self, new_pvalue: float | None) -> None:
        if new_pvalue is None:
            return
        self.stats = MultiPLSStatsView(**{**self.stats._row, "pvalue": new_pvalue})

    # ------ display --------------------------------------------------------
    def _summary(self) -> str:
        from ssdiff.results.format import fmt_count, fmt_p, fmt_r
        s = self.stats._row
        return (
            f"MultiPLSResult  ssd_gradients={s['ssd_gradients']}  q={s['q']}  rotate={s['rotate']}  "
            f"cov_explained={fmt_r(s['cov_explained'])}  "
            f"p={fmt_p(s['pvalue'])}  n={fmt_count(s['n'])}"
        )

    def _summary_html(self) -> str:
        return f"<p>{self._summary()}</p>"

    def _save_hint(self) -> str:
        return (
            "Save:  res['dim-1'].outcomes.save('dim1_outcomes.csv')\n"
            "       res['dim-1'].words.save('dim1_words.csv')\n"
            "       res.words.save('words.csv')             # per-leaf fan-out\n"
            "       res.report().save('report.md')          # narrative"
        )

    def _save_hint_html(self) -> str:
        return f"<pre class='ssd-save-hint'>{self._save_hint()}</pre>"

    # ------ report --------------------------------------------------------
    def report(self, *, top_words: bool | dict | None = True):
        """Report: fit summary, per-dimension outcome loadings and words.

        ``top_words`` accepts ``True`` / ``False`` / ``None`` / ``dict``:

        - ``False`` or ``None`` skips the words tables.
        - ``True`` includes them with defaults.
        - ``dict`` overrides defaults, e.g. ``top_words={"n": 10}``.

        Default: ``top_words={"n": 5}`` words per pole per leaf.
        ``clusters``, ``snippets`` and ``misdiagnosed`` are not accepted.
        """
        from ssdiff.results.format import fmt_count, fmt_p, fmt_r
        from ssdiff.results.report import Report, Section, _embeddings_row, _resolve_section

        tw = _resolve_section(top_words, {"n": 5}, name="top_words")

        s = self.stats._row
        stats_rows = [
            ("cov_explained", fmt_r(s["cov_explained"])),
            ("p-value", fmt_p(s["pvalue"])),
            ("n", fmt_count(s["n"])),
            ("q", s["q"]),
            ("ssd_gradients", s["ssd_gradients"]),
            ("rotate", s["rotate"]),
        ]
        provenance = _embeddings_row(self.embeddings)
        if provenance is not None:
            stats_rows.append(provenance)
        sections = [Section(title="Stats", kind="kv", rows=stats_rows)]
        sections += _dimension_sections(self, tw["n"] if tw else None)

        return Report(
            title=f"MultiPLSResult — ssd_gradients={self.ssd_gradients}, rotate={self.rotate}",
            subtitle=(
                f"(n = {fmt_count(s['n'])}, q = {s['q']}, "
                f"cov_explained = {fmt_r(s['cov_explained'])})"
            ),
            sections=sections,
        )
