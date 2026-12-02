"""ContinuousResult + PLSResult + PCAOLSResult."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ssdiff.results.core import ScalarView, TestView, View, _import_pandas
from ssdiff.results.display import _save_hint_enabled
from ssdiff.results.format import (
    fmt_count,
    fmt_d,
    fmt_p,
    fmt_r,
)
from ssdiff.results.multi_container import _MultiContainer
from ssdiff.results.report import (
    Report,
    Section,
    _build_cluster_section,
    _embeddings_row,
    _resolve_section,
)
from ssdiff.results.schema import (
    Cluster,
    ClusterWord,
    Doc,
    FitInfo,
    Snippet,
    Stats,
    TermTest,
    Word,
)
from ssdiff.results.single_result import _SingleResult


def _rolling_median(x: np.ndarray, window: int = 7) -> np.ndarray:
    """Rolling median with NaN-awareness. Used for sweep plot smoothing."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.full(n, np.nan)
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        w = x[lo:hi]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = float(np.median(w))
    return out


# ---------- FitInfoView (ScalarView) ----------
class FitInfoView(ScalarView):
    """ScalarView exposing backend fit configuration from ``FitInfo``."""

    _name = "fit_info"
    _columns = (
        "n_components", "p_at_k", "n_splits", "random_state",
        "k_min", "k_max", "k_step", "best_k", "pca_k_source",
        "formula", "family", "ssd_gradients", "rotate", "outcome",
    )

    def __init__(self, info: FitInfo):
        super().__init__()
        self._info = info

    def __iter__(self):
        yield {f: getattr(self._info, f) for f in self._columns}


# ---------- StatsView (ScalarView) ----------
class StatsView(ScalarView):
    """ScalarView exposing model-quality statistics from ``Stats`` (PLS backend)."""

    _name = "stats"
    _columns = (
        "backend", "r2", "pvalue",
        "n_raw", "n_kept", "n_dropped",
        "y_mean", "y_std", "beta_norm", "delta", "iqr_effect", "y_corr_pred",
    )

    def __init__(self, row: Stats):
        super().__init__()
        self._stats = row

    def __iter__(self):
        yield {f: getattr(self._stats, f) for f in self._columns}


class OLSStatsView(StatsView):
    """Stats view for PCA+OLS — adds r2_adj after r2."""
    _columns = (
        "backend", "r2", "r2_adj", "pvalue",
        "n_raw", "n_kept", "n_dropped",
        "y_mean", "y_std", "beta_norm", "delta", "iqr_effect", "y_corr_pred",
    )


# ---------- WordsView ----------
class WordsView(View[Word]):
    """Tabular view of nearest-neighbor words for both β poles.

    By default, display truncates to ``DEFAULT_MAX_ROWS`` split evenly between
    ``pos`` and ``neg`` sides.  Use ``.pos`` / ``.neg`` for one-sided access.
    """

    _name = "words"
    _columns = ("side", "rank", "word", "cos_beta", "contrast")

    def __init__(self, rows: list[Word], *, _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return WordsView(self._rows[i], _no_trunc=True)
        return self._rows[i]

    @property
    def pos(self) -> WordsViewSided:
        return WordsViewSided("pos", self._rows)

    @property
    def neg(self) -> WordsViewSided:
        return WordsViewSided("neg", self._rows)

    def to_text(self, max_rows: int | None = None, cols=None) -> str:
        from ssdiff.results.core import DEFAULT_MAX_ROWS
        if max_rows is None:
            max_rows = DEFAULT_MAX_ROWS
        if self._no_trunc:
            return super().to_text(max_rows=max_rows, cols=cols)
        pos_rows = [w for w in self._rows if w.side == "pos"]
        neg_rows = [w for w in self._rows if w.side == "neg"]
        if not pos_rows or not neg_rows:
            return super().to_text(max_rows=max_rows, cols=cols)
        per_side = max(1, max_rows // 2)
        shown = WordsView(pos_rows[:per_side] + neg_rows[:per_side], _no_trunc=True)
        out = View.to_text(shown, cols=cols)
        hidden = (len(pos_rows) - per_side) + (len(neg_rows) - per_side)
        if hidden > 0:
            out += f"\n... {hidden} more rows (use .pos / .neg for one side)"
        return out

    def _save_hint(self) -> str:
        return (super()._save_hint()
                + "\nSides: .pos   .neg → WordsViewSided (top 20; .pos(50) for more)")


class WordsViewSided(WordsView):
    """Words filtered to one β side.

    Defaults to 20 rows (by rank) for display AND export — iterating,
    saving to CSV, or rendering in the terminal all stop at 20. Call with
    a different ``k`` to resize:

        words.pos          → WordsViewSided, 20 rows
        words.pos(50)      → WordsViewSided, 50 rows (or fewer, if fewer available)
        words.pos(None)    → all available rows on this side
    """

    def __init__(self, side: str, all_rows: list[Word], k: int | None = 20,
                 *, _no_trunc: bool = False):
        side_rows = [w for w in all_rows if w.side == side]
        limited = side_rows if k is None else side_rows[:k]
        super().__init__(limited, _no_trunc=True)
        self._side_key = side
        self._all_side_rows = side_rows
        self._k = k

    def __call__(self, k: int | None = 20) -> WordsViewSided:
        return WordsViewSided(self._side_key, self._all_side_rows, k=k)

    def _save_hint(self) -> str:
        max_k = len(self._all_side_rows)
        current = "all" if self._k is None else str(self._k)
        return (View._save_hint(self)
                + f"\nRows:  (k) → first k "
                f"(current {current}, max {max_k}; k=None for all)")


# ---------- Clusters ----------
class ClusterWordsView(View[ClusterWord]):
    """Tabular view of word members for one cluster (obtained via ``clusters.pos(id).words``)."""

    _name = "cluster_words"
    _columns = ("cluster_id", "side", "word", "cos_centroid", "cos_beta", "contrast")

    def __init__(self, rows, *, _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return ClusterWordsView(self._rows[i], _no_trunc=True)
        return self._rows[i]

    def __call__(self, n: int | None = None) -> ClusterWordsView:
        """Return the first ``n`` rows (``None`` = all)."""
        if n is None:
            return ClusterWordsView(list(self._rows), _no_trunc=True)
        return ClusterWordsView(self._rows[:n], _no_trunc=True)


class ClusterWordsViewSided(ClusterWordsView):
    """Cluster-word rows for one β side.

    ``clusters.pos.words`` returns a ``ClusterWordsViewSided`` with all
    positive-side cluster word rows. Positional ``(n)`` slices to the first
    ``n`` rows (type-preserving). To zoom to one cluster, use
    ``clusters.pos(cluster_id).words`` — that yields a plain
    ``ClusterWordsView`` pre-filtered to that cluster.
    """

    def __init__(self, side: str, rows, *, _no_trunc: bool = False):
        super().__init__(rows, _no_trunc=_no_trunc)
        self._side = side

    def __call__(self, n: int | None = None) -> ClusterWordsViewSided:
        """Return the first ``n`` rows (``None`` = all). Type-preserving slice."""
        rows = list(self._rows) if n is None else self._rows[:n]
        return ClusterWordsViewSided(self._side, rows, _no_trunc=True)


def _write_docx_clusters(views, path, poles, *, cols=None, k=None) -> None:
    """Write cluster tables as they go into a paper's results section.

    One table per ``ClustersViewSided`` in *views*, the report's cluster
    table (``_build_cluster_section``): No., Size, the 10 words closest to
    the centroid, and the top snippet as the representative excerpt, a
    column left out without texts. *k* caps each table's rows. *poles* is
    the result's ``_pole_names()``, named in each caption. The layout is
    fixed, so *cols* only draws a warning.
    """
    from ssdiff.results.core import _require, _warn
    from ssdiff.results.report import _docx_section
    if cols is not None:
        _warn("The .docx clusters layout ignores `cols`.", stacklevel=4)
    docx = _require("docx", extra="results")
    doc = docx.Document()
    for view in views:
        name, sign = ("Positive", "+") if view._side == "pos" else ("Negative", "−")
        caption = f"{name} semantic clusters"
        if poles is not None:
            caption += f" ({sign}β̂ → {poles[view._side != 'pos']})"
        _docx_section(doc, _build_cluster_section(
            caption, view, n_clusters=len(view) if k is None else k, n_words=10,
            n_snippets=1, snippet_provider=view._cluster_snippets,
        ))
    doc.save(str(path))


class _FillsTopSnippet:
    """``to_dict`` / ``to_records`` / ``to_df`` that fill ``top_snippet`` first when asked for it.

    The class provides ``_ensure_filled_if_requested(keep)``.
    """

    def to_dict(self, cols=None):
        from ssdiff.results.core import _validate_cols
        self._ensure_filled_if_requested(_validate_cols(cols, self)[0])
        return super().to_dict(cols=cols)

    def to_records(self, cols=None):
        from ssdiff.results.core import _validate_cols
        self._ensure_filled_if_requested(_validate_cols(cols, self)[0])
        return super().to_records(cols=cols)

    def to_df(self, cols=None):
        from ssdiff.results.core import _validate_cols
        self._ensure_filled_if_requested(_validate_cols(cols, self)[0])
        return super().to_df(cols=cols)


class ClustersViewSided(_FillsTopSnippet, View[Cluster]):
    """Cluster summary view for one β pole.

    Callable with a positional ``cluster_id`` to zoom into one cluster;
    callable with recompute kwargs (``topn=``, ``k=``, …) to re-cluster.
    After zooming, ``.words`` / ``.snippets`` are pre-filtered to that
    cluster and their ``(n)`` call becomes a first-n row slice.
    """

    _name = "clusters"
    _columns = (
        "cluster_id", "side", "size", "coherence", "centroid_cos_beta",
        "contrast", "top_words", "top_snippet",
    )

    def __init__(self, parent: ContinuousResult, side: str,
                 rows: list[Cluster], words_rows: list[ClusterWord],
                 params: dict, *, cluster_id: int | None = None,
                 _no_trunc: bool = False, _top_snippet_filled: bool = False,
                 _top_snippets_n: int | None = None):
        super().__init__(_no_trunc=_no_trunc)
        self._parent = parent
        self._side = side
        self._rows = rows
        self._words_rows = words_rows
        self._params = dict(params)
        self._cluster_id = cluster_id
        self._top_snippet_filled = _top_snippet_filled
        self._top_snippets_n = _top_snippets_n

    def _cluster_snippets(self):
        """This side's cluster snippets for this view's clustering, or ``None`` without them.

        ``None`` when the parent has no text or embeddings. On a cold cache
        this runs the full ``_cluster_snippets_for`` extraction (SIF + cosine
        over all docs).
        """
        if getattr(self._parent, "text", None) is None:
            return None
        if getattr(self._parent, "embeddings", None) is None:
            return None
        try:
            return self._parent._cluster_snippets_for(
                self._side,
                **{k: v for k, v in self._params.items() if k != "side"},
            )
        except Exception:
            # _require_resource may still raise even when attrs look attached
            # (e.g. lexicon missing). Treat as "no snippets available."
            return None

    def _fill_top_snippets(self) -> None:
        """Populate ``top_snippet`` on every row from the cluster-snippet cache.

        No-op if already filled, or without snippets (see ``_cluster_snippets``):
        the extraction is the documented cost of opting ``top_snippet`` into a
        render or export.
        """
        import dataclasses
        if self._top_snippet_filled:
            return
        snips_view = self._cluster_snippets()
        if snips_view is None:
            return
        best_per_cid: dict[int, tuple[float, str]] = {}
        for s in snips_view._all_side_rows:
            if s.cluster_id is None:
                continue
            cur = best_per_cid.get(s.cluster_id)
            if cur is None or s.cosine > cur[0]:
                best_per_cid[s.cluster_id] = (s.cosine, s.text_window)
        self._rows = [
            dataclasses.replace(c, top_snippet=best_per_cid.get(c.cluster_id, (None, ""))[1])
            for c in self._rows
        ]
        self._top_snippet_filled = True

    def _ensure_filled_if_requested(self, keep) -> None:
        """Fill ``top_snippet`` only when the caller asked for that column.

        Default-cols paths (which exclude ``top_snippet``) never trigger fill
        and remain cheap. Opt-in paths (``cols="all"`` or an explicit list
        including ``"top_snippet"``) pay the one-time snippet-extraction cost.
        """
        if "top_snippet" in tuple(keep):
            self._fill_top_snippets()

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return ClustersViewSided(
                parent=self._parent, side=self._side,
                rows=self._rows[i], words_rows=self._words_rows,
                params=self._params, cluster_id=self._cluster_id,
                _no_trunc=True,
            )
        return self._rows[i]

    @property
    def params(self): return dict(self._params)

    def __call__(self, cluster_id=None, *, top_snippets: int | None = None,
                 **params) -> ClustersViewSided:
        """Zoom to one cluster (positional) or recompute (kwargs).

        * ``clusters.pos(N)`` → filter to cluster ``cluster_id=N``
        * ``clusters.pos(N, top_snippets=20)`` → zoom with custom sub-table size
        * ``clusters.pos(topn=50, k=3)`` → recompute with new params

        Cannot mix positional zoom and recompute kwargs in one call
        (``top_snippets=`` is the only kwarg allowed alongside a positional cluster_id).
        ``top_snippets=`` without a positional cluster_id raises ``TypeError`` —
        it only makes sense in zoom mode.
        """
        if cluster_id is not None and params:
            raise TypeError(
                "pass a positional cluster_id OR recompute kwargs, not both"
            )
        if top_snippets is not None and cluster_id is None:
            raise TypeError(
                "top_snippets= is only valid alongside a positional cluster_id"
            )
        if params:
            merged = {**self._params, **params}
            merged.pop("side", None)
            return self._parent._clusters_for(self._side, **merged)
        if cluster_id is None:
            return self
        if self._cluster_id is not None:
            raise TypeError(
                f"already filtered to cluster_id={self._cluster_id}; "
                f"chain .words(n) / .snippets(n) to slice rows"
            )
        filtered_rows = [c for c in self._rows if c.cluster_id == cluster_id]
        if not filtered_rows:
            raise KeyError(
                f"no cluster with cluster_id={cluster_id} on side={self._side!r}"
            )
        filtered_words = [
            w for w in self._words_rows if w.cluster_id == cluster_id
        ]
        return ClustersViewSided(
            parent=self._parent, side=self._side,
            rows=filtered_rows, words_rows=filtered_words,
            params=self._params, cluster_id=cluster_id, _no_trunc=True,
            _top_snippet_filled=self._top_snippet_filled,
            _top_snippets_n=top_snippets,
        )

    def save(self, path=None, *, cols=None, k=None):
        from ssdiff.results.core import _get_ext, _validate_cols
        if path is not None and _get_ext(str(path)) == "docx":
            _write_docx_clusters([self], path, self._parent._pole_names(), cols=cols, k=k)
            return
        keep, _ = _validate_cols(cols, self)
        self._ensure_filled_if_requested(keep)
        return super().save(path, cols=cols, k=k)

    _TOP_SNIPPET_TRUNCATE = 40
    _TOP_SNIPPETS_DEFAULT_N = 5

    def _resolve_top_snippets_n(self) -> int:
        return (self._top_snippets_n if self._top_snippets_n is not None
                else self._TOP_SNIPPETS_DEFAULT_N)

    def _top_snippets_subtable(self) -> str | None:
        """Build the text sub-table for the zoom view. Returns None if not zoomed.

        Returns the fallback string if no text / embeddings are attached.
        """
        if self._cluster_id is None:
            return None
        n = self._resolve_top_snippets_n()
        if getattr(self._parent, "text", None) is None \
                or getattr(self._parent, "embeddings", None) is None:
            return f"Top {n} snippets: (attach texts to populate)"
        try:
            snips_view = self._parent._cluster_snippets_for(
                self._side,
                **{k: v for k, v in self._params.items() if k != "side"},
            )
        except Exception:
            return f"Top {n} snippets: (attach texts to populate)"
        rows = [s for s in snips_view._all_side_rows
                if s.cluster_id == self._cluster_id]
        rows.sort(key=lambda s: s.cosine, reverse=True)
        rows = rows[:n]
        if not rows:
            return f"Top {n} cluster snippets:\n  (no snippets matched this cluster)"
        sub = SnippetsViewSided(
            side=self._side, all_rows=rows, k=None, _no_trunc=True,
        )
        body = sub.to_text(cols=("seed", "cosine", "doc_id", "text_window"))
        return f"Top {n} cluster snippets:\n{body}"

    def _top_snippets_subtable_html(self) -> str | None:
        if self._cluster_id is None:
            return None
        n = self._resolve_top_snippets_n()
        if getattr(self._parent, "text", None) is None \
                or getattr(self._parent, "embeddings", None) is None:
            return (f"<pre>Top {n} snippets: "
                    f"(attach texts to populate)</pre>")
        try:
            snips_view = self._parent._cluster_snippets_for(
                self._side,
                **{k: v for k, v in self._params.items() if k != "side"},
            )
        except Exception:
            return (f"<pre>Top {n} snippets: "
                    f"(attach texts to populate)</pre>")
        rows = [s for s in snips_view._all_side_rows
                if s.cluster_id == self._cluster_id]
        rows.sort(key=lambda s: s.cosine, reverse=True)
        rows = rows[:n]
        if not rows:
            return f"<pre>Top {n} cluster snippets: (none)</pre>"
        sub = SnippetsViewSided(
            side=self._side, all_rows=rows, k=None, _no_trunc=True,
        )
        body = sub.to_html(cols=("seed", "cosine", "doc_id", "text_window"))
        return f"<p><b>Top {n} cluster snippets:</b></p>{body}"

    def _zoom_to_text(self) -> str:
        """Compact zoom render: meta table + Words line + snippets sub-table."""
        from ssdiff.results.format import default_alignment, fmt_cell, fmt_table
        if not self._rows:
            return f"Cluster {self._cluster_id} ({self._side}): (no rows)"
        row = self._rows[0]
        meta_cols = ["size", "coherence", "centroid_cos_beta"]
        if getattr(row, "contrast", None):
            meta_cols.append("contrast")
        cells = [fmt_cell(getattr(row, c), c) for c in meta_cols]
        meta_table = fmt_table([cells], headers=meta_cols,
                               numeric=default_alignment(len(meta_cols)),
                               text_truncate=None)
        parts = [f"Cluster {self._cluster_id} ({self._side})", meta_table]
        if row.top_words:
            parts.append(f"Words: {row.top_words}")
        sub = self._top_snippets_subtable()
        if sub is not None:
            parts.append(sub)
        return "\n\n".join(parts)

    @staticmethod
    def _words_block(rows, label_fn) -> str | None:
        """Render a ``Words:`` block listing ``top_words`` per row.

        ``label_fn(row)`` returns the bracket label (e.g. ``"0"`` or
        ``"pos:0"``). Returns None when no row has any ``top_words`` to show.
        """
        lines = ["Words:"]
        for r in rows:
            tw = getattr(r, "top_words", "")
            if tw:
                lines.append(f"  [{label_fn(r)}] {tw}")
        return "\n".join(lines) if len(lines) > 1 else None

    def to_text(self, max_rows: int | None = None, cols=None) -> str:
        """Render aligned text; clip ``top_snippet`` to 40 chars when opted in.

        Fill is gated: if the resolved cols include ``top_snippet`` the lazy
        fill runs (one-time snippet extraction); otherwise it's skipped.

        When zoomed (``_cluster_id is not None``) and no explicit ``cols`` were
        passed, renders a compact view: small meta table, a ``Words:`` line,
        and the 'Top N cluster snippets' sub-table.

        For the multi-row default view (``cols`` is None), ``top_words`` is
        kept out of the table to avoid horizontal sprawl and listed below as a
        ``Words:`` block keyed by ``cluster_id``. Explicit ``cols=`` honors
        whatever the caller asked for.
        """
        from ssdiff.results.core import _project, _row_to_dict, _validate_cols, _warn
        from ssdiff.results.display import (
            DEFAULT_MAX_ROWS,
            DEFAULT_MAX_ROWS_BY_CLASS,
        )
        from ssdiff.results.format import default_alignment, fmt_cell, fmt_table
        if self._cluster_id is not None and cols is None:
            return self._zoom_to_text()
        cls_name = type(self).__name__
        if max_rows is None:
            max_rows = DEFAULT_MAX_ROWS_BY_CLASS.get(cls_name, DEFAULT_MAX_ROWS)
        keep, warning = _validate_cols(cols, self)
        if warning:
            _warn(warning)
        self._ensure_filled_if_requested(keep)
        display_keep = (tuple(c for c in keep if c != "top_words")
                        if cols is None else keep)
        all_rows = [_project(_row_to_dict(r), display_keep) for r in self]
        n = len(all_rows)
        if self._no_trunc or n <= max_rows:
            shown = all_rows
            shown_rows = list(self._rows)
            footer = None
        else:
            shown = all_rows[:max_rows]
            shown_rows = list(self._rows)[:max_rows]
            footer = f"... {n - max_rows} more rows"
        rows_seq = []
        for r in shown:
            cells = []
            for c in display_keep:
                val = r.get(c)
                if c == "top_snippet" and isinstance(val, str) \
                        and len(val) > self._TOP_SNIPPET_TRUNCATE:
                    val = val[: self._TOP_SNIPPET_TRUNCATE] + "…"
                cells.append(fmt_cell(val, c))
            rows_seq.append(cells)
        out = fmt_table(rows_seq, headers=list(display_keep),
                        numeric=default_alignment(len(display_keep)),
                        text_truncate=None)
        if footer:
            out = out + "\n" + footer
        if cols is None:
            block = self._words_block(shown_rows, lambda r: r.cluster_id)
            if block is not None:
                out = out + "\n\n" + block
        sub = self._top_snippets_subtable()
        if sub is not None:
            out = out + "\n\n" + sub
        return out

    def _zoom_to_html(self) -> str:
        """Compact zoom render in HTML — mirrors ``_zoom_to_text``."""
        if not self._rows:
            return (f"<pre>Cluster {self._cluster_id} "
                    f"({self._side}): (no rows)</pre>")
        row = self._rows[0]
        meta_cols = ["size", "coherence", "centroid_cos_beta"]
        if getattr(row, "contrast", None):
            meta_cols.append("contrast")
        header_html = "".join(f"<th>{c}</th>" for c in meta_cols)
        cell_html = "".join(f"<td>{getattr(row, c)}</td>" for c in meta_cols)
        meta_table = (f"<table><thead><tr>{header_html}</tr></thead>"
                      f"<tbody><tr>{cell_html}</tr></tbody></table>")
        parts = [f"<p><b>Cluster {self._cluster_id} "
                 f"({self._side})</b></p>", meta_table]
        if row.top_words:
            parts.append(f"<p><b>Words:</b> {row.top_words}</p>")
        sub = self._top_snippets_subtable_html()
        if sub is not None:
            parts.append(sub)
        return "\n".join(parts)

    def to_html(self, cols=None) -> str:
        if self._cluster_id is not None and cols is None:
            return self._zoom_to_html()
        from ssdiff.results.core import _validate_cols
        keep, _ = _validate_cols(cols, self)
        self._ensure_filled_if_requested(keep)
        body = View.to_html(self, cols=cols)
        sub = self._top_snippets_subtable_html()
        if sub is None:
            return body
        return body + "\n" + sub

    def __repr__(self) -> str:
        from ssdiff.results.display import _save_hint_enabled
        body = self.to_text()
        if _save_hint_enabled():
            return body + "\n\n" + self._save_hint()
        return body

    def _repr_html_(self) -> str:
        from ssdiff.results.display import _save_hint_enabled
        body = self.to_html()
        if _save_hint_enabled():
            return body + "\n" + self._save_hint_html()
        return body

    @property
    def words(self):
        """Per-side cluster-words view.

        Unzoomed → ``ClusterWordsViewSided`` (call with cluster_id to zoom).
        Zoomed   → ``ClusterWordsView`` pre-filtered to that cluster
                   (call with ``n`` for first-n slice).
        """
        if self._cluster_id is not None:
            return ClusterWordsView(list(self._words_rows))
        return ClusterWordsViewSided(side=self._side, rows=self._words_rows)

    @property
    def snippets(self) -> SnippetsViewSided:
        """Centroid-based snippets on this side.

        Unzoomed → ``SnippetsViewSided`` (call with cluster_id to zoom).
        Zoomed   → pre-filtered to this cluster (call with ``n`` for first-n slice).
        """
        all_side = self._parent._cluster_snippets_for(
            side=self._side,
            **{k: v for k, v in self._params.items() if k != "side"},
        )
        if self._cluster_id is None:
            return all_side
        return all_side(cluster_id=self._cluster_id)

    def _save_hint(self) -> str:
        base = super()._save_hint()
        if self._cluster_id is not None:
            return base + (
                f"\nCluster {self._cluster_id} ({self._side}):\n"
                f"  .words(n)    → first n words in this cluster (ClusterWordsView)\n"
                f"  .snippets(n) → first n snippets in this cluster"
            )
        ids = sorted({c.cluster_id for c in self._rows})
        if ids:
            examples = ", ".join(f"({i}).words" for i in ids[:3])
            zoom_line = (
                f"\nZoom: (cluster_id) → one cluster  "
                f"(e.g. {ids[0]}; available: "
                f"{', '.join(str(i) for i in ids[:6])}"
                f"{', …' if len(ids) > 6 else ''})"
            )
            words_line = (
                f"\nWords: .words → ClusterWordsViewSided (all on this side);"
                f" {examples} → one ClusterWordsView"
            )
        else:
            zoom_line = "\nZoom: (cluster_id) → one cluster"
            words_line = (
                "\nWords: .words → ClusterWordsViewSided   "
                "(cluster_id).words → ClusterWordsView"
            )
        topn = self._params.get("topn", 100)
        return base + zoom_line + words_line + (
            f"\nSnippets: .snippets → side snippets; "
            f"(cluster_id).snippets → one cluster"
            f"\nRecompute: (topn=50, k=3, …) (current topn={topn})"
        )


class ClustersView(_FillsTopSnippet, View[Cluster]):
    """Flat-iterable cluster view — pos rows, then neg rows.

    Exposes ``.pos`` / ``.neg`` for per-side access and ``.words`` for the
    combined cluster-words table. Supports ``.save()`` (inherited from
    ``View``) which writes all rows (pos then neg) to a single file.
    """

    _name = "clusters"
    _columns = (
        "cluster_id", "side", "size", "coherence", "centroid_cos_beta",
        "contrast", "top_words", "top_snippet",
    )

    def __init__(self, parent: ContinuousResult, *,
                 _rows_override: list[Cluster] | None = None,
                 _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._parent = parent
        self._rows_override = _rows_override

    @property
    def _rows(self) -> list[Cluster]:
        """Materialize pos + neg rows in canonical order (pos first)."""
        if self._rows_override is not None:
            return self._rows_override
        pos = list(self._parent._clusters_for("pos")._rows)
        neg = list(self._parent._clusters_for("neg")._rows)
        return pos + neg

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return ClustersView(
                self._parent,
                _rows_override=list(self._rows[i]),
                _no_trunc=True,
            )
        return self._rows[i]

    @property
    def pos(self) -> ClustersViewSided:
        return self._parent._clusters_for("pos")

    @property
    def neg(self) -> ClustersViewSided:
        return self._parent._clusters_for("neg")

    def _ensure_filled_if_requested(self, keep) -> None:
        """Fill ``top_snippet`` on both side views when asked for (see ``ClustersViewSided``)."""
        if "top_snippet" not in tuple(keep):
            return
        import dataclasses
        sides = (self.pos, self.neg)
        for v in sides:
            v._fill_top_snippets()
        if self._rows_override is not None:
            # A slice holds copies of the rows from before the fill.
            best = {(r.side, r.cluster_id): r.top_snippet for v in sides for r in v._rows}
            self._rows_override = [
                dataclasses.replace(r, top_snippet=best.get((r.side, r.cluster_id), r.top_snippet))
                for r in self._rows_override
            ]

    @property
    def words(self) -> ClusterWordsView:
        """Combined cluster-words across both sides."""
        pos_rows = self._parent._clusters_for("pos")._words_rows
        neg_rows = self._parent._clusters_for("neg")._words_rows
        return ClusterWordsView(list(pos_rows) + list(neg_rows))

    @property
    def snippets(self):
        raise AttributeError(
            "cluster snippets are per-side; use .pos.snippets or .neg.snippets, "
            "or result.cluster_snippets(side='pos')"
        )

    def _save_hint(self) -> str:
        return ("Save:  .save('clusters.csv')               # all rows (pos then neg)\n"
                "       .pos.save('clusters_pos.csv')\n"
                "       .neg.save('clusters_neg.csv')")

    def save(self, path=None, *, cols=None, k=None):
        """Write the view to ``path``, format from the extension (see ``View.save``).

        ``.docx`` writes one table per side, laid out for a paper (see
        ``_write_docx_clusters``); ``k`` caps each side's rows there.
        """
        from ssdiff.results.core import _get_ext, _validate_cols
        if path is None or _get_ext(str(path)) != "docx":
            self._ensure_filled_if_requested(_validate_cols(cols, self)[0])
            return super().save(path, cols=cols, k=k)
        views = [self.pos, self.neg]
        if self._rows_override is not None:
            # A slice of this view keeps only its own rows of each side.
            views = [ClustersViewSided(
                parent=v._parent, side=v._side, rows=[r for r in self._rows_override if r.side == v._side],
                words_rows=v._words_rows, params=v._params,
            ) for v in views]
        _write_docx_clusters(views, path, self._parent._pole_names(), cols=cols, k=k)

    def to_text(self, max_rows: int | None = None, cols=None) -> str:
        """Render combined pos + neg rows as a single table.

        Header summarizes per-side counts. ``side`` is included by default so
        rows remain disambiguated. ``top_words`` is dropped from the table for
        the default repr and listed below as a ``Words:`` block keyed by
        ``side:cluster_id``; explicit ``cols=`` honors whatever was asked for.
        """
        from ssdiff.results.core import _validate_cols
        rows = self._rows
        n_pos = sum(1 for r in rows if r.side == "pos")
        n_neg = sum(1 for r in rows if r.side == "neg")
        header = f"ClustersView — {n_pos} pos + {n_neg} neg"
        if cols is None:
            keep, _ = _validate_cols(cols, self)
            display_cols = tuple(c for c in keep if c != "top_words")
            body = View.to_text(self, max_rows=max_rows, cols=display_cols)
            shown = rows if max_rows is None else rows[:max_rows]
            block = ClustersViewSided._words_block(
                shown, lambda r: f"{r.side}:{r.cluster_id}",
            )
            if block is not None:
                return f"{header}\n{body}\n\n{block}"
            return f"{header}\n{body}"
        self._ensure_filled_if_requested(_validate_cols(cols, self)[0])
        body = View.to_text(self, max_rows=max_rows, cols=cols)
        return f"{header}\n{body}"

    def to_html(self, cols=None) -> str:
        from ssdiff.results.core import _validate_cols
        self._ensure_filled_if_requested(_validate_cols(cols, self)[0])
        rows = self._rows
        n_pos = sum(1 for r in rows if r.side == "pos")
        n_neg = sum(1 for r in rows if r.side == "neg")
        header = f"<p><b>ClustersView</b> — {n_pos} pos + {n_neg} neg</p>"
        body = View.to_html(self, cols=cols)
        return f"{header}\n{body}"

    def __repr__(self) -> str:
        body = self.to_text()
        if _save_hint_enabled():
            return body + "\n\n" + self._save_hint()
        return body

    def _repr_html_(self) -> str:
        body = self.to_html()
        if _save_hint_enabled():
            return (body
                    + f"\n<pre class='ssd-save-hint'>{self._save_hint()}</pre>")
        return body

# ---------- SnippetsView ----------
_SNIPPET_EXTRACTION_KWARGS = frozenset({"top_per_side", "min_cosine", "n_jobs"})


class SnippetsView(View[Snippet]):
    """Tabular view of text snippets extracted near seed words along the gradient.

    Use ``.pos`` / ``.neg`` for side filtering, and call the sided view with
    ``k`` / ``cluster_id=`` to resize or filter. The flat view's ``__call__``
    is reserved for **recomputing** with different extraction parameters
    (``top_per_side``, ``min_cosine``, ``n_jobs``). Text columns are truncated
    to 40 characters in terminal display; full text is preserved in exports.
    """

    _name = "snippets"
    _columns = (
        "snippet_id", "side", "doc_id", "cosine", "seed",
        "start_token_idx", "end_token_idx", "start_sent_idx", "end_sent_idx",
        "text_window", "text_surface", "text_lemmas",
        "cluster_id", "contrast",
    )

    def __init__(self, rows: list[Snippet], params: dict | None = None,
                 parent: ContinuousResult | None = None,
                 *, _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows
        self._params = dict(params or {})
        self._parent = parent

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return SnippetsView(self._rows[i], params=self._params,
                                parent=self._parent, _no_trunc=True)
        return self._rows[i]

    @property
    def params(self): return dict(self._params)

    @property
    def pos(self) -> SnippetsViewSided:
        """Snippets filtered to the β-positive side (default k=30)."""
        return SnippetsViewSided("pos", self._rows)

    @property
    def neg(self) -> SnippetsViewSided:
        """Snippets filtered to the β-negative side (default k=30)."""
        return SnippetsViewSided("neg", self._rows)

    def __call__(self, **params) -> SnippetsView:
        """Recompute snippets with updated extraction parameters.

        Accepts only extraction kwargs (``top_per_side``, ``min_cosine``,
        ``n_jobs``). Use ``.pos`` / ``.neg`` for side filtering, and
        ``.pos(k, cluster_id=...)`` for per-cluster filtering.
        """
        if self._parent is None:
            return self
        unknown = set(params) - _SNIPPET_EXTRACTION_KWARGS
        if unknown:
            raise TypeError(
                f"SnippetsView() got unexpected kwargs {sorted(unknown)!r}. "
                f"Accepted extraction kwargs: {sorted(_SNIPPET_EXTRACTION_KWARGS)}. "
                f"Use .pos / .neg for side filtering, or "
                f".pos(cluster_id=...) for cluster filtering."
            )
        merged = {**self._params, **params}
        return self._parent._snippets_for(**merged)

    def _save_hint(self) -> str:
        top_per_side = self._params.get("top_per_side", 30)
        return (super()._save_hint()
                + "\nSides: .pos   .neg → SnippetsViewSided "
                  "(top 30; .pos(50) / .pos(cluster_id=0) for more)"
                + f"\nSize:  (top_per_side=100) → recompute "
                  f"(current {top_per_side})")


_UNSET = object()


class SnippetsViewSided(SnippetsView):
    """Snippets filtered to one β side.

    Positional ``__call__`` is always **row count**::

        snippets.pos(50)     → first 50 rows
        snippets.pos(None)   → all rows on this side

    To filter by cluster, zoom at the clusters view — use
    ``clusters.pos(cluster_id).snippets`` — or pass the explicit
    ``cluster_id=`` keyword.
    """

    def __init__(self, side: str, all_rows: list[Snippet],
                 k: int | None = 30, cluster_id: int | None = None,
                 *, _no_trunc: bool = False):
        side_rows = [s for s in all_rows if s.side == side]
        if cluster_id is not None:
            side_rows = [s for s in side_rows if s.cluster_id == cluster_id]
        limited = side_rows if k is None else side_rows[:k]
        super().__init__(limited, params={"side": side}, _no_trunc=True)
        self._side_key = side
        self._all_side_rows = side_rows
        self._all_rows = all_rows
        self._k = k
        self._cluster_id = cluster_id

    def __call__(self, k: int | None = _UNSET, *,
                 cluster_id=_UNSET) -> SnippetsViewSided:
        """Resize rows (positional ``k``) and/or filter by cluster (``cluster_id=``)."""
        new_k = k if k is not _UNSET else self._k
        new_cid = cluster_id if cluster_id is not _UNSET else self._cluster_id
        return SnippetsViewSided(
            self._side_key, self._all_rows, k=new_k, cluster_id=new_cid,
        )

    def _save_hint(self) -> str:
        max_k = len(self._all_side_rows)
        current_k = "all" if self._k is None else str(self._k)
        rows_line = (
            f"\nRows:  (k) → first k "
            f"(current {current_k}, max {max_k}; k=None for all)"
        )
        base = View._save_hint(self)
        if self._cluster_id is not None:
            return (base
                    + f"\n[filtered to cluster_id={self._cluster_id}]"
                    + rows_line)
        return base + rows_line


# ---------- DocsView ----------
class DocsView(View[Doc]):
    """Tabular view of per-document predictions and alignment scores.

    Supports sorting accessors (``.pos()``, ``.neg()``, ``.misdiagnosed()``)
    and single-doc detail lookup via ``.id(doc_id)``.
    """

    _name = "docs"
    _columns = ("doc_id", "y_true", "y_hat", "residual", "alignment_score")

    def __init__(self, rows: list[Doc], *, parent: ContinuousResult | None = None,
                 _no_trunc: bool = False, _preview: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows
        self._parent = parent
        self._preview = _preview

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return DocsView(self._rows[i], parent=self._parent, _no_trunc=True)
        return self._rows[i]

    def pos(self, k: int = 20) -> DocsView:
        """Docs most aligned with β-pos (highest y_hat)."""
        return DocsView(
            sorted(self._rows, key=lambda d: -d.y_hat)[:k],
            parent=self._parent, _no_trunc=True,
        )

    def neg(self, k: int = 20) -> DocsView:
        """Docs most aligned with β-neg (lowest y_hat)."""
        return DocsView(
            sorted(self._rows, key=lambda d: d.y_hat)[:k],
            parent=self._parent, _no_trunc=True,
        )

    def misdiagnosed(self, k: int = 20, direction: str = "both") -> DocsView:
        """Docs with largest prediction error.

        ``direction`` selects the residual sign:
          * ``"both"``  — largest |residual| (default)
          * ``"over"``  — model over-predicts (residual < 0)
          * ``"under"`` — model under-predicts (residual > 0)
        """
        if direction == "both":
            rows = sorted(self._rows, key=lambda d: -abs(d.residual))[:k]
        elif direction == "over":
            rows = sorted(self._rows, key=lambda d: d.residual)[:k]
        elif direction == "under":
            rows = sorted(self._rows, key=lambda d: -d.residual)[:k]
        else:
            raise ValueError(
                f"direction must be one of 'both'/'over'/'under', got {direction!r}"
            )
        return DocsView(rows, parent=self._parent, _no_trunc=True)

    def id(self, doc_id: int) -> DocDetailView:
        """Return a DocDetailView for the document with the given ``doc_id``.

        Parameters
        ----------
        doc_id : int
            Document index (aligns with the text's document index).

        Raises
        ------
        KeyError
            If no document with this ``doc_id`` exists in the view.
        """
        matches = [d for d in self._rows if d.doc_id == doc_id]
        if not matches:
            raise KeyError(f"No doc with doc_id={doc_id}")
        raw_text = _lookup_raw_text(self._parent, doc_id)
        text = getattr(self._parent, "text", None)
        tokens = text is not None and text.pre_docs is None
        return DocDetailView(matches[0], raw_text, from_tokens=tokens)

    def to_text(self, max_rows: int | None = None, cols=None) -> str:
        from ssdiff.results.core import DEFAULT_MAX_ROWS
        if max_rows is None:
            max_rows = DEFAULT_MAX_ROWS
        if self._preview and len(self._rows) > 10:
            sorted_rows = sorted(self._rows, key=lambda d: d.y_hat)
            neg = DocsView(sorted_rows[:5], _no_trunc=True)
            pos = DocsView(list(reversed(sorted_rows[-5:])), _no_trunc=True)
            header = f"Docs — preview of {len(self._rows)} (β-pos 5 / β-neg 5 by y_hat)"
            return (f"{header}\n\n"
                    f"pos 5:\n{pos.to_text(cols=cols)}\n\n"
                    f"neg 5:\n{neg.to_text(cols=cols)}")
        return super().to_text(max_rows=max_rows, cols=cols)

    def _save_hint(self) -> str:
        return (super()._save_hint()
                + "\nSlice: .pos()   .neg()   .pos(10)   .id(5)   .misdiagnosed(10)")


def _lookup_raw_text(parent, doc_id: int):
    """Original text of `doc_id` from parent.text, or None for token-list texts."""
    text = getattr(parent, "text", None)
    pre = getattr(text, "pre_docs", None)
    if not pre or doc_id < 0 or doc_id >= len(pre):
        return None
    return pre[doc_id].raw


class DocDetailView(ScalarView):
    """Single-doc view: stats + original pre-lemma text (when texts attached)."""

    _name = "doc"
    _columns = ("doc_id", "y_true", "y_hat", "residual", "alignment_score")

    def __init__(self, doc: Doc, raw_text, from_tokens: bool = False):
        super().__init__()
        self._doc = doc
        self._raw_text = raw_text
        self._no_text = (
            "the texts came in as token lists" if from_tokens else "attach texts to see original text"
        )

    def __iter__(self):
        yield {f: getattr(self._doc, f) for f in self._columns}

    def to_text(self, max_rows: int | None = None, cols=None) -> str:
        body = super().to_text(max_rows=max_rows, cols=cols)
        if self._raw_text is None:
            return body + f"\n\nText:  ({self._no_text})"
        text_block = "  " + str(self._raw_text).replace("\n", "\n  ")
        return body + "\n\nText:\n" + text_block

    def to_html(self, cols=None) -> str:
        base = super().to_html(cols=cols)
        if self._raw_text is None:
            tail = f"<p><i>({self._no_text})</i></p>"
        else:
            import html as _h
            tail = f"<h4>Text</h4><pre>{_h.escape(str(self._raw_text))}</pre>"
        return base + tail

    def __repr__(self) -> str:
        return self.to_text()

    def _repr_html_(self) -> str:
        return self.to_html()


# ---------- Sweep / SplitTest ----------
@dataclass(frozen=True, slots=True)
class SweepRow:
    k: int
    var_explained: float
    mean_coherence: float
    mean_abs_cosb: float
    aggregate: float
    n_clusters: int
    total_size: int
    beta_delta_1_minus_cos: float
    interp_hat: float
    interp_resid: float
    interp_resid_z: float
    interp_auck: float
    stab_good_raw: float
    stab_z_raw: float
    stab_auck_raw: float
    joint_score: float


class SweepView(View[SweepRow]):
    _name = "sweep"
    _columns = (
        "k", "var_explained", "mean_coherence", "mean_abs_cosb",
        "aggregate", "n_clusters", "total_size", "beta_delta_1_minus_cos",
        "interp_hat", "interp_resid", "interp_resid_z", "interp_auck",
        "stab_good_raw", "stab_z_raw", "stab_auck_raw", "joint_score",
    )

    def __init__(self, rows, *, _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return SweepView(self._rows[i], _no_trunc=True)
        return self._rows[i]


# ---------- Covariates ----------
@dataclass(frozen=True, slots=True)
class CovariateRow:
    """One fixed-effect coefficient of the formula, as in ``model.summary()``.

    ``statistic`` is a t or z value, whichever the summary tests with;
    ``ci_low`` / ``ci_high`` are the 95% bounds of ``model.confint()``.
    """
    term: str
    estimate: float
    se: float
    statistic: float
    p_value: float
    ci_low: float
    ci_high: float


class CovariatesView(View[CovariateRow]):
    _name = "covariates"
    _columns = ("term", "estimate", "se", "statistic", "p_value", "ci_low", "ci_high")

    def __init__(self, rows, *, _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return CovariatesView(self._rows[i], _no_trunc=True)
        return self._rows[i]


class RegressionTestView(View[TermTest]):
    _name = "test"
    _columns = ("label", "name", "pvalue", "statistic", "df", "df_resid", "r2_delta")

    def __init__(self, rows, *, _no_trunc: bool = False):
        super().__init__(_no_trunc=_no_trunc)
        self._rows = rows

    def __iter__(self): return iter(self._rows)
    def __len__(self): return len(self._rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return RegressionTestView(self._rows[i], _no_trunc=True)
        return self._rows[i]


def _summary_text(s, blocks) -> str:
    """The compact summary: glmm's summary *s* with the SSD blocks below its fixed effects.

    *blocks* has one ``(title, header, rows)`` per block; each row is
    ``(label, cells, p)``, the cells filling the columns before ``p``. ``p``
    is NaN when glmm could not compute it (printed ``NA`` with no stars, as
    glmm prints its own rows).
    """
    from glmm.summary import stars

    lines = s.text().rstrip("\n").split("\n")
    # Column widths and the closing "---" mirror the fixed-effects
    # table of glmm's Summary.text() (glmm 0.9.4) - change together.
    # The label column also fits the SSD labels.
    labels = [row[0] for _, _, rows in blocks for row in rows]
    name_w = max([12, *map(len, labels), *map(len, s.coef_names)])
    widths = [12, 12] + ([10] if s.coef_df is not None else []) + [10, 10]

    def line(label, cells, p):
        cells = [*cells, *[""] * (len(widths) - 1 - len(cells)), p]
        return f"{label:<{name_w}} " + " ".join(f"{c:>{w}}" for c, w in zip(cells, widths))

    added = []
    for title, header, rows in blocks:
        added += ["", f"{title}:", line("", header, "p")]
        added += [
            line(label, cells, fmt_p(p) if np.isfinite(p) else "NA")
            + (f" {stars(p)}" if np.isfinite(p) else "")
            for label, cells, p in rows
        ]
    end = lines.index("---")
    lines[end:end] = added
    return "\n".join(lines)


class PLSTestView(TestView):
    """`.test` for PLSResult — plskit's ``test_method="auto"`` confirmatory test at the fitted k."""

    _columns = ("name", "pvalue", "split_r2", "n_splits", "random_state")
    _default_name = "auto"

    _DEFAULTS = dict(n_splits=None, seed=None)

    def _run(self, name, params):
        """Dispatch to plskit and return (method that ran, info_dict)."""
        import plskit

        # The stored name is the method "auto" picked last time; "auto"
        # picks it again, since the choice depends on X alone.
        if name not in ("auto", self._test_name):
            raise TypeError(
                f"PLSTestView only runs plskit's test_method='auto' "
                f"(got {name!r}). Pass kwargs only: "
                f".test(n_splits=..., seed=...)."
            )
        unknown = set(params) - set(self._DEFAULTS)
        if unknown:
            raise TypeError(
                f"{type(self).__name__} got unexpected kwargs {sorted(unknown)!r}; "
                f"accepted: {tuple(self._DEFAULTS)!r}"
            )
        merged = {**self._DEFAULTS, **params}
        parent = self._parent
        n_comp = parent.fit_info.p_at_k or parent.fit_info.n_components or 1
        n_splits = merged["n_splits"]
        r = plskit.pls1_confirmatory_test(
            parent.x.astype(float, copy=False),
            parent.y.astype(float, copy=False),
            int(n_comp),
            test_method="auto",
            args=None if n_splits is None else {"n_splits": int(n_splits)},
            pre_standardized=False,
            seed=merged["seed"],
            # A fit with a formula is tested with the same covariates.
            covariates=parent._raw_diagnostics.get("covariates"),
        )
        info = {
            "pvalue": float(r.pvalue),
            "statistic": float(r.statistic),
            "split_r2": float(r.statistic),
            "n_splits": r.n_splits,
            "random_state": r.seed,
        }
        return r.test_method, info

    def _on_rerun(self):
        """Propagate the updated p-value back to parent stats after a rerun."""
        self._parent._refresh_stats_pvalue(self.pvalue)

    def _rerun_hint(self) -> str:
        return "Rerun: .test(n_splits=..., seed=...)"


class PCAOLSTestView(TestView):
    """`.test` for PCAOLSResult — the fit's own test: ``"f_test"`` or ``"lrt"``."""

    _columns = ("name", "pvalue", "statistic", "df", "df_resid", "r2_delta")
    _default_name = "f_test"

    def _run(self, name, params):
        """Return (name, info_dict) for the stored test; rerun is a no-op (analytic test)."""
        if name != self._test_name:
            raise ValueError(
                f"Unknown test {name!r} for this fit. Available: ({self._test_name!r},)"
            )
        # The test is analytic and computed at fit. Rerun is a no-op;
        # we return the current stored values so repeated calls stay consistent.
        return name, dict(self._info)

    def _on_rerun(self):
        # No state to refresh — pvalue is unchanged.
        pass

    def _rerun_hint(self) -> str:
        return f"Rerun: .test({self._test_name!r})   # only test available for this fit"


def _is_text_coef(name: str) -> bool:
    """True for a coefficient with a text component column among its ``:`` parts."""
    return any(part.startswith("_ssd_") for part in name.split(":"))


def _stat_cell(x: float) -> str:
    return f"{x:.4g}" if np.isfinite(x) else "NA"


class _RegressionModelView:
    """statsmodels names on a ``fit_regression`` result.

    One glmm fit (``model``) backs the whole regression, so a leaf, a
    container keyed by term and one keyed by text show the same values. A
    text term has K component coefficients and no single estimate: it
    appears only in ``pvalues``, as the Wald test of its coefficients.
    ``params``, ``bse``, ``tvalues``, ``conf_int()`` and ``cov_params()``
    hold the covariates (``model``'s coefficients without the ``_ssd_*``
    ones). These need pandas (``pip install ssdiff[results]``).

    Attributes
    ----------
    params, bse, tvalues : pandas.Series
        Covariate estimates, standard errors and ``params / bse`` (a t
        value; a z value for a non-Gaussian model).
    pvalues : pandas.Series
        The covariates' p-values, then one row per text term (``ssd(essay)``,
        ``sexM:ssd(essay)``, …, the result keys): the Wald test of that
        term's coefficients (F for OLS, χ² otherwise).
    fvalue, f_pvalue : float
        F-test of the whole model against ``outcome ~ 1``; OLS only (Gaussian,
        identity link, no random effects), else NaN.
    llr, llr_pvalue : float
        Likelihood-ratio test of the whole model against ``outcome ~ 1``
        with the same random effects and offsets; every model that is not
        OLS, else NaN. Both ML fits.
    df_model : int
        Fixed coefficients without the intercept: the covariates' plus K
        per text term (aliased coefficients not counted).
    df_resid : int
        ``nobs`` minus the fixed coefficients, for every model; for a mixed
        model this is not a Satterthwaite df.
    nobs : int
    rsquared, rsquared_adj : float
        The whole model's R²; NaN for GLMs and mixed models.
    aic, bic, llf : float
        From ``model``.
    resid, fittedvalues : pandas.Series
        Response residuals (y − fitted) and fitted means, indexed by the kept
        rows of ``data`` (its index for a DataFrame, row positions
        otherwise).
    random_effects : dict of str to pandas.DataFrame
        One table per grouping factor: a row per level, a column per
        random-effect term. Empty without random effects.

    A formula without an intercept (``y ~ 0 + …``) has no nested
    intercept-only model: ``fvalue``, ``f_pvalue``, ``llr`` and
    ``llr_pvalue`` are NaN.
    """

    # Set by fit_regression on every leaf; containers copy their first leaf's.
    _term_tests: tuple = ()
    _joint_tests: tuple = ()
    _whole_test: dict | None = None
    _obs_index = None

    def _first_leaf(self):
        return self

    def _covariate_idx(self) -> list[int]:
        return [i for i, n in enumerate(self.model.names) if not _is_text_coef(n)]

    def _covariate_series(self, values):
        pd = _import_pandas()
        idx = self._covariate_idx()
        return pd.Series(np.asarray(values, dtype=float)[idx],
                         index=[self.model.names[i] for i in idx])

    @property
    def params(self):
        return self._covariate_series(self.model.beta)

    @property
    def bse(self):
        return self._covariate_series(self.model.se)

    @property
    def tvalues(self):
        m = self.model
        return self._covariate_series(np.asarray(m.beta, dtype=float) / np.asarray(m.se, dtype=float))

    @property
    def pvalues(self):
        pd = _import_pandas()
        cov = self._covariate_series(self.model.summary_object().p_value)
        terms = pd.Series([t.pvalue for t in self._term_tests],
                          index=[t.label for t in self._term_tests], dtype=float)
        return pd.concat([cov, terms])

    def conf_int(self, alpha: float = 0.05):
        """Covariate confidence intervals at level ``1 - alpha``, columns ``[0, 1]``."""
        pd = _import_pandas()
        idx = self._covariate_idx()
        ci = np.asarray(self.model.confint(level=1 - alpha), dtype=float)[idx]
        return pd.DataFrame(ci, index=[self.model.names[i] for i in idx], columns=[0, 1])

    def cov_params(self):
        """Covariance matrix of the covariate estimates."""
        pd = _import_pandas()
        idx = self._covariate_idx()
        names = [self.model.names[i] for i in idx]
        return pd.DataFrame(np.asarray(self.model.vcov, dtype=float)[np.ix_(idx, idx)],
                            index=names, columns=names)

    @property
    def fvalue(self) -> float:
        return self._whole_test["fvalue"]

    @property
    def f_pvalue(self) -> float:
        return self._whole_test["f_pvalue"]

    @property
    def llr(self) -> float:
        return self._whole_test["llr"]

    @property
    def llr_pvalue(self) -> float:
        return self._whole_test["llr_pvalue"]

    def _n_fixed(self) -> int:
        return int((~np.asarray(self.model.aliased, dtype=bool)).sum())

    @property
    def df_model(self) -> int:
        return self._n_fixed() - ("(Intercept)" in self.model.names)

    @property
    def df_resid(self) -> int:
        return int(self.model.nobs) - self._n_fixed()

    @property
    def nobs(self) -> int:
        return int(self.model.nobs)

    @property
    def rsquared(self) -> float:
        return float(self.model.r_squared)

    @property
    def rsquared_adj(self) -> float:
        return float(self.model.adj_r_squared)

    @property
    def aic(self) -> float:
        return float(self.model.aic)

    @property
    def bic(self) -> float:
        return float(self.model.bic)

    @property
    def llf(self) -> float:
        return float(self.model.loglik)

    @property
    def resid(self):
        pd = _import_pandas()
        return pd.Series(np.asarray(self.model.residuals(), dtype=float), index=self._obs_index)

    @property
    def fittedvalues(self):
        pd = _import_pandas()
        return pd.Series(np.asarray(self.model.fitted, dtype=float), index=self._obs_index)

    @property
    def random_effects(self) -> dict:
        pd = _import_pandas()
        out = {}
        for block in self.model.ranef_blocks:
            table = pd.DataFrame(np.asarray(block["values"], dtype=float),
                                 index=block["levels"], columns=block["terms"])
            # (x || g) gives one block per term of the same group.
            g = block["group"]
            out[g] = pd.concat([out[g], table], axis=1) if g in out else table
        return out

    def summary(self) -> str:
        """Print the compact model summary and return it as text.

        glmm's summary of ``model`` without the text's own rows (``_ssd_*``,
        also inside an interaction) in the fixed effects and their
        correlations. Below the fixed effects, a text-term table: one row per
        text term with the df, statistic and p of its Wald test, the text rows
        of ``pvalues``. With several text terms, the joint tests of ``test``
        (all text terms; each text) follow, with the R² they add (OLS only).
        The other blocks (fit criteria, residuals, random effects, R²)
        describe the full model, text included. ``model.summary()`` prints
        the full glmm summary.
        """
        terms = self._term_tests
        blocks = [("Text terms", ["df", "F value" if terms[0].name == "wald_f" else "Chisq"],
                   [(t.label, [f"{t.df:g}", _stat_cell(t.statistic)], t.pvalue) for t in terms])]
        if len(terms) > 1:
            joint = self._joint_tests
            has_r2 = any(t.r2_delta is not None and np.isfinite(t.r2_delta) for t in joint)
            blocks.append((
                "Joint tests",
                ["ΔR²" if has_r2 else "", "F value" if joint[0].name == "f_test" else "Chisq"],
                [(
                    t.label or "all text terms",
                    [fmt_r(t.r2_delta, digits=3) if has_r2 else "", _stat_cell(t.statistic)],
                    t.pvalue,
                ) for t in joint],
            ))
        text = _summary_text(self._first_leaf()._model_summary_without_text(), blocks)
        print(text)
        return text


# ---------- ContinuousResult ----------
class ContinuousResult(_SingleResult):
    """Shared base for continuous-outcome results (PLS / PCA+OLS).

    Attributes
    ----------
    beta : ndarray of shape (D,)
        Raw regression direction in embedding space. Carries magnitude — use
        this when scale matters: prediction (``d_i · beta`` ≈ outcome on
        standardized scale), effect size via ``beta_norm``, regression-style
        reasoning.
    gradient : ndarray of shape (D,)
        Unit-length version of ``beta`` — the **semantic gradient**.
        Direction most strongly associated with higher outcome. Use this when
        only direction matters: cosine similarity, nearest-neighbor lookup,
        clustering of semantic poles.
    beta_norm : float
        Magnitude ‖β_K‖ of the regression direction. Effect-size summary:
        how much the standardized outcome changes per unit move along
        ``gradient``.
    alignment_scores : ndarray of shape (n,)
        Per-document **SSD alignment score** (s_i = d_i · gradient); cosine
        similarity between each **personal concept vector (PCV)** and the
        semantic gradient. Cached on first access.
    pls_info : PLSInfoView | None
        Rotation diagnostics of the gradients of ``fit_pls(ssd_gradients=N)``
        or ``fit_regression(ssd_gradients=N)`` with N > 1; ``None`` for one
        gradient. The gradients themselves are the leaves ``result["dim-1"]``
        … ``result["dim-N"]``.
    """

    _stats_view_cls: type[StatsView] = StatsView

    def __init__(
        self,
        *,
        backend: str,
        x: np.ndarray,
        beta: np.ndarray,
        keep_mask: np.ndarray,
        n_raw: int, n_kept: int, n_dropped: int,
        y: np.ndarray,
        _y_mean: np.ndarray, _y_scale: np.ndarray, _x_mean: np.ndarray,
        r2: float, pvalue: float, r2_adj: float | None = None,
        embeddings=None, text=None,
        lexicon: set | None = None, window: int = 3, sif_a: float | None = 1e-3,
        sif_counts: tuple[dict[str, int], int] | None,
        use_full_doc: bool = False,
        fit_info: FitInfo | dict | None = None,
        raw_diagnostics: dict | None = None,
        model=None,
        residuals: np.ndarray | None = None,
        y_hat: np.ndarray | None = None,
        dims: dict | None = None,
    ):
        """Construct a continuous result from backend outputs.

        Parameters
        ----------
        backend : str
            Backend label (``"PLS"`` or ``"PCA+OLS"``).
        x : ndarray of shape (n_kept, D)
            Per-document embedding vectors (personal concept vectors, PCVs) after
            filtering.
        beta : ndarray of shape (D,)
            Raw regression direction in embedding space.
        keep_mask : ndarray of shape (n_raw,) of bool
            Boolean mask over all ``n_raw`` documents; True for those
            retained (valid outcome and a document vector).  Used to align ``doc_id`` with the text's document indices.
        n_raw, n_kept, n_dropped : int
            Document counts before and after filtering.
        y : ndarray of shape (n_kept,)
            Outcome values on their original scale (after any inverse transform).
        _y_mean : ndarray of shape (1,)
            Mean used to standardize ``y`` at fit time (for back-transform).
        _y_scale : ndarray of shape (1,)
            Standard deviation used to standardize ``y`` at fit time.
        _x_mean : ndarray of shape (D,)
            Column means used to center ``x`` at fit time.
        r2 : float
            In-sample R² reported by the backend.
        pvalue : float
            P-value from the initial significance test (may be updated later via
            ``result.test(...)``).
        r2_adj : float or None
            Adjusted R² (PCA+OLS only; ``None`` for PLS).
        embeddings : Embeddings or None
            Word-embedding model for nearest-neighbor and cluster views.
        text : SSD or None
            The text the result was fit on, for snippet extraction.
        lexicon : set or None
            Optional seed tokens that constrain snippet extraction.
        window : int
            Token window size passed to the snippet extractor.
        sif_a : float or None
            SIF smoothing parameter for snippet vector computation; ``None``
            means no SIF weighting.
        sif_counts : (word_counts, total_tokens) or None
            SIF word counts of the training documents, reused by
            :meth:`predict`. ``None`` when ``sif_a`` is None.
        use_full_doc : bool
            Whether the fit used full-document vectors (``True``) or seed
            contexts (``False``); :meth:`predict` builds vectors the same way.
        fit_info : FitInfo, dict, or None
            Backend hyperparameters (n_components, pca_k, etc.).  A dict is
            converted to FitInfo automatically.
        raw_diagnostics : dict or None
            Backend-specific extra outputs (PLS X-scores, PCA components, etc.)
            forwarded to the subclass.
        model : glmm.Fit or None
            The glmm fit of y on the formula and the text. When given,
            ``docs.residual`` is its response residual, so the covariates
            are taken out of it.
        residuals : ndarray of shape (n,) or None
            ``docs.residual``, in y's units, when the backend computes it
            itself; takes precedence over ``model``. ``None`` gives
            ``y − y_hat``, or ``model``'s residual when a model is given.
        y_hat : ndarray of shape (n,) or None
            ``docs.y_hat``, in y's units, when ``beta`` is only one term of
            the model's fit; ``stats.y_corr_pred`` is then ``|corr(y, y_hat)|``.
            ``None`` predicts from ``beta``.
        dims : dict or None
            The rotated parts of beta of ``ssd_gradients=N``, N > 1, from
            ``fit_pls`` or ``fit_regression``: ``"beta"`` (D, N) in raw
            doc-vector space, ``"score_corr"`` and ``"cov_share"`` (N,), and
            ``"rotate"``, ``"rotation_meta"`` as in ``PLSInfoView``. ``None``
            for one gradient.
        """
        super().__init__(
            x=x, beta=beta,
            embeddings=embeddings, text=text,
            lexicon=lexicon, window=window, sif_a=sif_a,
        )
        self._keep_mask = keep_mask
        self.y = y
        self._y_mean = _y_mean
        self._y_scale = _y_scale
        self._x_mean = _x_mean
        self._sif_counts = sif_counts
        self.use_full_doc = use_full_doc

        if fit_info is None:
            fit_info = FitInfo()
        elif isinstance(fit_info, dict):
            fit_info = FitInfo(**fit_info)
        self.fit_info = FitInfoView(fit_info)
        self._raw_diagnostics = dict(raw_diagnostics or {})

        # Stats describes the input y. The effect sizes stay in _y_scale, the
        # unit beta was fit in: y's SD, 1 on a non-Gaussian link scale.
        y_scale = float(_y_scale[0])
        x_norms = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
        x_norms = np.maximum(x_norms, 1e-12)
        cos_align = ((x / x_norms) @ self.gradient).ravel()
        yhat_std = (x @ self.beta).ravel()
        # A non-Gaussian model's beta is on the link scale; y_hat is its fitted mean on the response scale.
        linear = model is None or (model.family == "gaussian" and model.link == "identity")
        yhat_raw = self._predict_x(x) if linear else np.asarray(model.fitted, dtype=float)
        if y_hat is not None:
            yhat_raw = yhat_std = np.asarray(y_hat, dtype=float)

        denom = float(np.std(y) * np.std(yhat_std))
        corr = float(np.corrcoef(y, yhat_std)[0, 1]) if denom > 0 else 0.0
        if not np.isfinite(corr):
            corr = 0.0
        delta = 0.10 * self.beta_norm * y_scale
        q75, q25 = np.percentile(cos_align, [75, 25])
        iqr_effect = float(q75 - q25) * self.beta_norm * y_scale

        stats_row = Stats(
            backend=backend, r2=r2, r2_adj=r2_adj, pvalue=pvalue,
            n_raw=n_raw, n_kept=n_kept, n_dropped=n_dropped,
            y_mean=float(np.mean(y)), y_std=float(np.std(y)), beta_norm=self.beta_norm,
            delta=delta, iqr_effect=iqr_effect, y_corr_pred=abs(corr),
        )
        self.stats = self._stats_view_cls(stats_row)

        keep_idx = np.where(keep_mask)[0] if keep_mask is not None else np.arange(len(y))
        self.model = model
        if residuals is None:
            residuals = y - yhat_raw if model is None else np.asarray(model.residuals(), dtype=float)
        self.docs = DocsView(
            [
                Doc(doc_id=int(keep_idx[i]),
                    y_true=float(y[i]),
                    y_hat=float(yhat_raw[i]),
                    residual=float(residuals[i]),
                    alignment_score=float(cos_align[i]))
                for i in range(len(y))
            ],
            parent=self, _preview=True,
        )

        # Subclasses set self.test in their own __init__.
        self.test: TestView | None = None

        from ssdiff.results.multi_pls_result import (
            PLSComponentStatsView,
            PLSInfoView,
            _PLSComponentResult,
        )

        self.pls_info = None
        self._leaves = {}
        if dims is not None:
            n_dims = dims["beta"].shape[1]
            self.pls_info = PLSInfoView(
                ssd_gradients=n_dims, rotate=dims["rotate"],
                rotation_meta=dims["rotation_meta"],
                random_state=self.fit_info.random_state,
            )
            for i in range(n_dims):
                key = f"dim-{i + 1}"
                self._leaves[key] = _PLSComponentResult(
                    container=self, key=key, beta=dims["beta"][:, i],
                    stats=PLSComponentStatsView(
                        cov_share=dims["cov_share"][i], score_corr=dims["score_corr"][i],
                    ),
                )
            self._access = (*self._access[:2], "pls_info", *self._access[2:], "keys()")

    # ------ gradient leaves (ssd_gradients=N, N > 1) ----------------------
    def __getitem__(self, key):
        return self._leaves[key]

    def keys(self) -> list:
        return list(self._leaves.keys())

    def attach(self, texts=None, embeddings=None):
        """``Result.attach``, then the same text and embeddings on every gradient leaf."""
        super().attach(texts=texts, embeddings=embeddings)
        for leaf in self._leaves.values():
            leaf.text = self.text
            leaf.embeddings = self.embeddings
        return self

    def __setstate__(self, state):
        self.__dict__.update(state)
        # A pickle of an older result has neither attribute.
        self.__dict__.setdefault("_leaves", {})
        self.__dict__.setdefault("pls_info", None)
        for leaf in self._leaves.values():
            leaf._container = self

    def _key_repr(self, key: str) -> str:
        from ssdiff.results.multi_pls_result import _dim_label
        return _dim_label(key)

    def _access_hint(self) -> str:
        hint = super()._access_hint()
        if not self._leaves:
            return hint
        return hint + "\n  dims:    " + "  ".join(f"[{k!r}]" for k in self._leaves)

    def _refresh_stats_pvalue(self, new_pvalue: float | None) -> None:
        """Rebuild self.stats with an updated pvalue.

        Called by TestView after a rerun so that stats.pvalue and test.pvalue
        always agree.
        """
        from dataclasses import replace as _replace
        if new_pvalue is None:
            return
        new_stats = _replace(self.stats._stats, pvalue=float(new_pvalue))
        self.stats = self._stats_view_cls(new_stats)

    @property
    def covariates(self) -> CovariatesView:
        """The formula's coefficients in ``model``, with the text held fixed.

        One row per coefficient (a factor gives one per level after the
        first), on y's scale, or on the link scale for a non-Gaussian
        ``fit_regression`` model. The text's own rows (``_ssd_*``, also
        inside an interaction) are left out: ``test`` tests the text. Empty
        without a formula, and when the intercept is the only row.
        """
        if self.model is None or self.fit_info.formula is None:
            return CovariatesView([])
        s = self.model.summary_object()
        ci = self.model.confint()
        rows = [
            CovariateRow(
                term=term, estimate=float(s.estimate[i]), se=float(s.std_error[i]),
                statistic=float(s.statistic[i]), p_value=float(s.p_value[i]),
                ci_low=float(ci[i, 0]), ci_high=float(ci[i, 1]),
            )
            for i, term in enumerate(s.coef_names) if not _is_text_coef(term)
        ]
        return CovariatesView([] if [r.term for r in rows] == ["(Intercept)"] else rows)

    def summary(self) -> str:
        """Print the compact summary, a header and the Text block, and return it as text."""
        text = (f"{self.stats.backend} fit [ssdiff]\nNumber of obs: {self.stats.n_kept}"
                "\n\n" + self._text_block())
        print(text)
        return text

    def _model_summary_without_text(self):
        """``model.summary_object()`` without the ``_ssd_*`` coefficients.

        Relies on the field names of glmm's ``Summary`` dataclass (glmm 0.9.4).
        """
        from dataclasses import replace

        s = self.model.summary_object()
        keep = np.array([not _is_text_coef(n) for n in s.coef_names])
        idx = np.flatnonzero(keep)
        aliased = np.asarray(s.aliased)[keep]
        corr = None
        if s.corr_fixed is not None and len(idx) >= 2:
            corr = np.asarray(s.corr_fixed)[np.ix_(idx, idx)]
        return replace(
            s,
            formula=self._formula_shown,
            coef_names=[s.coef_names[i] for i in idx],
            estimate=np.asarray(s.estimate)[keep],
            std_error=np.asarray(s.std_error)[keep],
            statistic=np.asarray(s.statistic)[keep],
            p_value=np.asarray(s.p_value)[keep],
            aliased=aliased,
            coef_df=None if s.coef_df is None else np.asarray(s.coef_df)[keep],
            corr_fixed=corr,
            n_aliased=int(aliased.sum()),
        )

    def _predict_x(self, x: np.ndarray) -> np.ndarray:
        """Outcome, in original units, for document vectors *x* of shape (n, D)."""
        y_mean = float(self._y_mean[0])
        y_std = float(self._y_scale[0])
        return y_mean + y_std * ((x - self._x_mean) @ self.beta).ravel()

    def predict(self, texts) -> np.ndarray:
        """Predict the outcome for new documents.

        Document vectors are built as in the fit: same embeddings, lexicon,
        window, ``sif_a`` and full-document or seed-context mode, with SIF
        weights from the training documents' word counts. For wordpack
        embeddings, rows of words new to the fit are read from the file.

        Parameters
        ----------
        texts : list of str or list of token lists
            In the form of the fit's text: strings for a fit on strings
            (tokenized with the result's wordpack and its stopwords), token
            lists for a fit on token lists.

        Returns
        -------
        ndarray of shape (len(texts),)
            Predicted outcome in its original units. ``NaN`` for a document
            that gets no vector: none of its words is in the embeddings, or,
            in seed-context mode, it contains no lexicon word.

        Raises
        ------
        TypeError
            Texts in the other form than the fit's (strings vs token lists).
        NotImplementedError
            A fit with a formula, or a ``fit_regression`` fit with a model
            other than Gaussian identity-link. Its prediction needs the
            covariates and random effects of the new documents, or the
            model's intercept and inverse link, which the result does not
            apply.
        """
        from ssdiff.utils.vectors import build_and_normalize_doc_vectors

        if self.stats.backend == "PCA+GLMM" or self.fit_info.formula is not None:
            raise NotImplementedError(
                "predict() works only for fits without a formula, and for "
                "fit_regression() only with the Gaussian family."
            )
        self._require_resource("embeddings", "predict()")
        new = self._text_from(texts, self.embeddings)
        X, keep = build_and_normalize_doc_vectors(
            new.docs, new.embeddings, self.lexicon,
            window=self.window, sif_a=self.sif_a,
            use_full_doc=self.use_full_doc, sif_counts=self._sif_counts,
        )
        out = np.full(len(new), np.nan)
        if X.shape[0]:
            out[keep] = self._predict_x(X)
        return out

    model = None
    # The model formula the summary shows; set by fit_regression.
    _formula_shown = None
    _access = (
        "stats", "fit_info", "words", "clusters", "snippets", "docs", "test",
        "summary()",
        "report()", "save_page(...)", "test(...)", "predict(...)", "attach(...)",
    )
    _arrays = ("x", "y", "beta", "gradient", "alignment_scores")

    def _summary(self) -> str:
        s = self.stats
        return (f"{type(self).__name__}  r²={fmt_r(s.r2)}  "
                f"p={fmt_p(s.pvalue)}  "
                f"n={fmt_count(s.n_kept)}  backend={s.backend}")

    def _summary_html(self) -> str:
        s = self.stats
        return (f"<p><b>{type(self).__name__}</b> "
                f"r²={fmt_r(s.r2)} · p={fmt_p(s.pvalue)} · "
                f"n={fmt_count(s.n_kept)} · "
                f"backend={s.backend}</p>")

    def _save_hint(self) -> str:
        cls = type(self).__name__.lower().replace("result", "")
        return (
            f"Save:  {cls}.report().save('report.md')    # narrative report\n"
            f"       {cls}.words.save('words.csv')       # per-view file output\n"
            f"       {cls}.docs.to_df()                  # pandas DataFrame"
        )

    def _save_hint_html(self) -> str:
        return f"<pre class='ssd-save-hint'>{self._save_hint()}</pre>"

    def _pole_names(self) -> tuple[str, str] | None:
        # None when the fit recorded no outcome name, e.g. a result pickled
        # before FitInfo had one.
        y = self.fit_info.outcome
        return None if y is None else (f"higher {y}", f"lower {y}")

    # -------- report --------------------------------------------------
    def report(self, *,
               clusters: bool | dict | None = True,
               top_words: bool | dict | None = True,
               extreme_docs: bool | dict | None = True,
               misdiagnosed: bool | dict | None = True) -> Report:
        """Build a multi-section narrative Report for this result.

        ``Stats`` and ``Fit info`` are always included. The remaining sections
        accept ``True`` / ``False`` / ``None`` / ``dict``:

        - ``False`` or ``None`` skips the section.
        - ``True`` (the default for every section) renders with defaults.
        - ``dict`` overrides defaults, e.g. ``clusters={"n": 20}``.

        Section defaults and dict keys
        ------------------------------
        - ``clusters`` — ``{"n": 10, "n_words": 5, "n_snippets": 1}``:
          clusters per side, words listed inside each cluster row, and
          snippets shown in the "Representative Excerpt" column. Set
          ``n_snippets=0`` to drop the excerpt column.
        - ``top_words`` — ``{"n": 5}`` words per pole.
        - ``extreme_docs`` — ``{"n": 5}`` pos + ``n`` neg.
        - ``misdiagnosed`` — ``{"n": 5}`` over + ``n`` under.

        With gradient leaves (``ssd_gradients > 1``), their rotation, one row
        per gradient and each gradient's words follow; ``top_words`` also sets
        the words listed per gradient.

        Returns
        -------
        Report
            A ``Report`` object that can be rendered with ``.to_text()``,
            ``.to_html()``, or saved with ``.save('report.md')``.
        """
        tw = _resolve_section(top_words, {"n": 5}, name="top_words")
        cl = _resolve_section(
            clusters,
            {"n": 10, "n_words": 5, "n_snippets": 1},
            name="clusters",
        )
        ed = _resolve_section(extreme_docs, {"n": 5}, name="extreme_docs")
        md = _resolve_section(misdiagnosed, {"n": 5}, name="misdiagnosed")

        sections = []
        s = self.stats
        stat_rows = [
            ("backend", s.backend),
            ("r²", fmt_r(s.r2)),
        ]
        if "r2_adj" in s.columns:
            stat_rows.append(("r²_adj", fmt_r(s.r2_adj)))
        stat_rows.extend([
            ("p-value", fmt_p(s.pvalue)),
            ("n_raw", fmt_count(s.n_raw)),
            ("n_kept", fmt_count(s.n_kept)),
            ("β norm", fmt_d(s.beta_norm)),
            ("Δ (Q4−Q1)", fmt_d(s.iqr_effect)),
        ])
        provenance = _embeddings_row(self.embeddings)
        if provenance is not None:
            stat_rows.append(provenance)
        sections.append(Section(title="Stats", kind="kv", rows=stat_rows))

        fit_rows = self._fit_info_rows()
        if fit_rows:
            sections.append(Section(title="Fit info", kind="kv", rows=fit_rows))
        sections += self._word_sections(cl, tw)
        sections += self._doc_sections(ed, md)

        if self._leaves:
            from ssdiff.results.multi_pls_result import _dimension_sections
            sections += _dimension_sections(self, tw["n"] if tw else None)

        return Report(
            title=f"{type(self).__name__} — r² = {fmt_r(s.r2)}",
            subtitle=f"(n = {fmt_count(s.n_kept)})",
            sections=sections,
        )

    def _fit_info_rows(self) -> list:
        """Rows of the report's "Fit info" section: the fit settings that were set."""
        fi = self.fit_info
        fit_rows = []
        if fi.n_components is not None:
            fit_rows.append(("n_components", fi.n_components))
        if fi.p_at_k is not None:
            fit_rows.append(("p_at_k", fi.p_at_k))
        if fi.pca_k_source is not None:
            fit_rows.append(("pca_k_source", fi.pca_k_source))
        if fi.random_state is not None:
            fit_rows.append(("random_state", fi.random_state))
        if fi.ssd_gradients is not None:
            fit_rows.append(("ssd_gradients", fi.ssd_gradients))
        if fi.rotate is not None:
            fit_rows.append(("rotate", fi.rotate))
        return fit_rows

    def _word_sections(self, cl: dict | None, tw: dict | None) -> list[Section]:
        """The report's cluster tables (one per side) and top-words table."""
        sections = []
        if cl and self.embeddings is not None:
            n_cl = cl["n"]
            n_words = cl["n_words"]
            n_snippets = cl["n_snippets"]
            for side in ("pos", "neg"):
                clusters_view = getattr(self.clusters, side)
                sections.append(_build_cluster_section(
                    title=f"Clusters ({side}, top {n_cl})",
                    clusters_view=clusters_view,
                    n_clusters=n_cl,
                    n_words=n_words,
                    n_snippets=n_snippets,
                    snippet_provider=clusters_view._cluster_snippets,
                ))

        if tw and self.embeddings is not None:
            n_tw = tw["n"]
            pos_words = [w for w in self.words if w.side == "pos"][:n_tw]
            neg_words = [w for w in self.words if w.side == "neg"][:n_tw]
            rows = []
            for w in pos_words + neg_words:
                rows.append([w.side, w.rank, w.word, fmt_r(w.cos_beta, signed=True)])
            sections.append(Section(title=f"Top words (n={n_tw} per side)",
                                    kind="table",
                                    headers=["Side", "Rank", "Word", "cos_β"],
                                    rows=rows,
                                    numeric=[False, True, False, True]))
        return sections

    def _doc_sections(self, ed: dict | None, md: dict | None) -> list[Section]:
        """The report's extreme-document and misdiagnosed tables, with a snippet per document."""
        sections = []
        doc_snip_idx: dict[int, str] | None = None
        pre_docs = None
        if (ed or md) and getattr(self, "text", None) is not None:
            try:
                best: dict[int, tuple[float, str]] = {}
                for sn in self.snippets:
                    score = abs(sn.cosine)
                    cur = best.get(sn.doc_id)
                    if cur is None or score > cur[0]:
                        best[sn.doc_id] = (score, sn.text_window)
                doc_snip_idx = {k: v[1] for k, v in best.items()}
                pre_docs = getattr(self.text, "pre_docs", None)
            except Exception:
                doc_snip_idx = None
                pre_docs = None

        def _doc_snippet(doc_id: int) -> str:
            # Prefer the β-aligned anchor; otherwise fall back to the doc's
            # first surface sentence so misdiagnosed docs always show context.
            text = doc_snip_idx.get(doc_id, "") if doc_snip_idx else ""
            if text:
                return text
            if pre_docs is not None and 0 <= doc_id < len(pre_docs):
                sents = getattr(pre_docs[doc_id], "sents_surface", None) or []
                if sents:
                    return sents[0]
            return ""

        def _doc_table(title, picks):
            headers = ["doc_id", "y_true", "y_hat", "residual"]
            numeric = [True, True, True, True]
            include_snip = doc_snip_idx is not None
            if include_snip:
                headers.append("snippet")
                numeric.append(False)
            rows = []
            for d in picks:
                row = [d.doc_id, fmt_d(d.y_true), fmt_d(d.y_hat),
                       fmt_d(d.residual)]
                if include_snip:
                    row.append(_doc_snippet(d.doc_id))
                rows.append(row)
            return Section(
                title=title, kind="table",
                headers=headers, rows=rows, numeric=numeric,
            )

        if ed:
            n_ed = ed["n"]
            for side_name, picker in (("pos", self.docs.pos),
                                      ("neg", self.docs.neg)):
                sections.append(_doc_table(
                    f"Docs — {side_name} {n_ed}", picker(n_ed),
                ))

        if md:
            n_md = md["n"]
            for direction in ("over", "under"):
                sections.append(_doc_table(
                    f"Misdiagnosed — {direction}-predicted {n_md}",
                    self.docs.misdiagnosed(n_md, direction=direction),
                ))
        return sections


# ---------- PLSResult ----------
class PLSResult(ContinuousResult):
    """PLS1 result.

    Attributes
    ----------
    n_components : int
        Number of PLS latent components fit.
    component_scores : ndarray of shape (n, A)
        PLS1 X-scores T — per-document projection onto each of the A
        latent components.
    component_weights : ndarray of shape (D, A)
        PLS1 X-weights W in embedding space (unit-normed).
    find_k_result : plskit.FindKOptimalResult | None
        Full ``plskit.pls1_find_k_optimal`` output when ``k="auto"``;
        ``None`` otherwise. Inspect ``find_k_result.k_star``,
        ``find_k_result.cv_scores``, ``find_k_result.pvalues``.
    cv_scores : dict | None
        Flat ``{k: cv_score}`` dict — convenience copy of
        ``find_k_result.cv_scores`` (None when ``k`` was an int).
    """

    _arrays = (
        "x", "y", "beta", "gradient", "alignment_scores",
        "component_scores", "component_weights",
    )

    def __init__(self, *, test_name: str | None = None,
                 test_info: dict | None = None, **kw):
        """Construct a PLS result, pulling extra PLS diagnostics from ``raw_diagnostics``.

        Parameters
        ----------
        test_name : str or None
            Name of the initial test (if one was run at fit time).
        test_info : dict or None
            Info dict from the initial test run (must contain ``"pvalue"``).
        **kw
            All remaining arguments forwarded to ``ContinuousResult.__init__``.
        """
        kw.setdefault("backend", "PLS")
        super().__init__(**kw)
        self.test = PLSTestView(
            parent=self, name=test_name, info=test_info,
        )
        raw = self._raw_diagnostics
        self.find_k_result = raw.get("find_k_result")
        self.cv_scores = (
            dict(self.find_k_result.cv_scores)
            if self.find_k_result is not None
            and self.find_k_result.cv_scores is not None
            else None
        )
        self.n_components = int(self.fit_info.n_components or 0)
        self.component_scores = raw.get("component_scores")
        self.component_weights = raw.get("component_weights")

    def _text_block(self) -> str:
        fi, t = self.fit_info, self.test
        formula = fi.formula is not None
        head = f"PLS, k = {fi.n_components}" + (" (on the residuals of the formula)" if formula else "")
        if t.pvalue is None:
            test = "test not run"
        else:
            at_k = f", k = {fi.p_at_k}" if fi.p_at_k not in (None, fi.n_components) else ""
            test = f"split-half test ({t.name}{at_k}): p = {fmt_p(t.pvalue)}"
        r2 = f"{'partial R²' if formula else 'R²'} = {fmt_r(self.stats.r2, digits=3)}"
        return f"Text:  {head}\n       {test}\n       {r2}"


# ---------- PCAOLSResult ----------
class PCAOLSResult(_RegressionModelView, ContinuousResult):
    """PCA regression result (``SSD.fit_regression``).

    Also has the statsmodels names of ``_RegressionModelView`` (``params``,
    ``pvalues``, ``conf_int()``, ``fvalue``, …) and its ``summary()``.

    Attributes
    ----------
    model : glmm.Fit
        The glmm fit of y on the formula and the K component scores
        (``_ssd_pca_1`` … ``_ssd_pca_K``; the response is ``_ssd_y``):
        covariate coefficients, random effects, ``.summary()``.
    sweep_result : PCAKSelectionResult | None
        Full PCA sweep diagnostics. The **PCA sweep** procedure selects K
        by joint interpretability+stability score. ``None`` when
        ``fit_regression(fixed_k=...)`` was used.
    pca_k : int
        Number of PCA components used.
    pca_components : ndarray of shape (K, D)
        PCA loadings V_K — the first K principal directions of the
        standardized PCV matrix.
    pca_weights : ndarray of shape (K,)
        Regression weights w_K of the K components in ``model``;
        ``β = V_K w_K / x_scale``.
    """

    _stats_view_cls = OLSStatsView
    _access = (
        "stats", "fit_info", "words", "clusters", "snippets", "docs", "sweep",
        "test", "covariates", "params", "pvalues", "model", "summary()", "conf_int(...)",
        "report()", "save_page(...)", "test(...)", "predict(...)", "attach(...)",
    )
    _arrays = (
        "x", "y", "beta", "gradient", "alignment_scores",
        "pca_components", "pca_weights",
    )

    def __init__(self, *, sweep: list | None = None,
                 test_name: str | None = None,
                 test_info: dict | None = None, **kw):
        """Construct a PCA+OLS result, pulling sweep data and PCA components from diagnostics.

        Parameters
        ----------
        sweep : list of dict or None
            Per-K sweep rows (keys matching :class:`SweepRow` fields) used to
            populate the ``.sweep`` SweepView.
        test_name : str or None
            Name of the initial test; defaults to ``"f_test"``.
        test_info : dict or None
            Info dict from the initial test run (must contain ``"pvalue"``).
        **kw
            All remaining arguments forwarded to ``ContinuousResult.__init__``.
        """
        kw.setdefault("backend", "PCA+OLS")
        super().__init__(**kw)
        self.sweep = SweepView([
            SweepRow(
                k=int(r["k"]),
                var_explained=float(r["var_explained"]),
                mean_coherence=float(r["mean_coherence"]),
                mean_abs_cosb=float(r["mean_abs_cosb"]),
                aggregate=float(r["aggregate"]),
                n_clusters=int(r["n_clusters"]),
                total_size=int(r["total_size"]),
                beta_delta_1_minus_cos=float(r["beta_delta_1_minus_cos"]),
                interp_hat=float(r["interp_hat"]),
                interp_resid=float(r["interp_resid"]),
                interp_resid_z=float(r["interp_resid_z"]),
                interp_auck=float(r["interp_auck"]),
                stab_good_raw=float(r["stab_good_raw"]),
                stab_z_raw=float(r["stab_z_raw"]),
                stab_auck_raw=float(r["stab_auck_raw"]),
                joint_score=float(r["joint_score"]),
            )
            for r in (sweep or [])
        ])
        self.sweep_result = self._raw_diagnostics.get("sweep_result")
        self.pca_k = int(self.fit_info.n_components or 0)
        self.pca_components = self._raw_diagnostics.get("pca_components")
        self.pca_weights = self._raw_diagnostics.get("pca_weights")
        # Default test = F-test; pvalue is whatever came from fit.
        default_info = test_info or {"pvalue": kw.get("pvalue")}
        self.test = PCAOLSTestView(
            parent=self, name=test_name or "f_test", info=default_info,
        )

    def _text_block(self) -> str:
        t = self.test
        test = "test not run" if t.pvalue is None else f"{t.name}: p = {fmt_p(t.pvalue)}"
        return (f"Text:  PCA+OLS, K = {self.fit_info.n_components}\n       {test}\n"
                f"       R² = {fmt_r(self.stats.r2, digits=3)}")

    def _save_hint(self) -> str:
        return (
            "Save:  ols.report().save('report.md')        # narrative\n"
            "       ols.words.save('words.csv')           # data\n"
            "       ols.plot_sweep('sweep.png')           # chart"
        )

    def plot_sweep(self, path: str | None = None, *, dpi: int = 300):
        """Dual-axis PCA-K sweep chart.

        Returns the matplotlib ``Figure``. When ``path`` is given the figure
        is also written to disk; otherwise it is shown interactively.

        Raises RuntimeError when `sweep_result is None`.
        """
        if self.sweep_result is None:
            raise RuntimeError(
                "No sweep data — fit_regression() was called with an explicit "
                "fixed_k. Re-run with fixed_k=None to enable "
                "the PCA-K sweep."
            )

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib is required for plot_sweep(). "
                "Install it with: pip install ssdiff[results]"
            ) from None

        rows = self.sweep_result.df_joined
        x = [r["PCA_K"] for r in rows]
        y_left = np.array([r.get("interp_resid_z", np.nan) for r in rows])
        y_right = np.array([r.get("beta_delta_1_minus_cos", np.nan) for r in rows])

        y_right_smooth = _rolling_median(y_right, window=7)

        fig, ax1 = plt.subplots()

        ax1.plot(x, y_left, marker="o", color="tab:blue",
                 label="detrended interpretability (z)")
        ax1.axhline(0.0, linewidth=1, color="0.6")
        ax1.set_xlabel("PCA_K")
        ax1.set_ylabel("Detrended interpretability (z)", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")

        ax2 = ax1.twinx()
        ax2.plot(x, y_right_smooth, linewidth=2, color="tab:orange",
                 label="beta change (smoothed 1-cos)")
        ax2.set_ylabel("Beta change (smoothed 1 - cosine)", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        ax1.axvline(self.sweep_result.best_k, color="red", linewidth=2,
                     label=f"best K = {self.sweep_result.best_k}")

        fig.tight_layout()

        if path is not None:
            fig.savefig(path, dpi=dpi)
        else:
            plt.show()

        return fig


# ---------- RegressionResult ----------
class RegressionResult(_RegressionModelView, _MultiContainer):
    """One ``PCAOLSResult`` leaf per text term of a ``fit_regression`` formula.

    Typical use::

        res = ssd.fit_regression("y ~ age + group*ssd()")
        res.keys()                     # ['ssd(essay)', 'grouplow:ssd(essay)', ...]
        res["grouplow:ssd(essay)"].words

    A leaf's ``beta`` is the gradient of its term alone: the gradient of a
    group is the sum of ``res["ssd(essay)"].beta`` and that group's leaf.
    ``model``, ``fit_info``, ``sweep`` and ``covariates`` are the same for
    every leaf, and so are the statsmodels names of ``_RegressionModelView``
    (``params``, ``pvalues``, ``conf_int()``, ``fvalue``, …) and ``summary()``.

    From ``ssdiff.fit_regression`` with several texts the result is keyed by
    text name; each entry is a ``RegressionResult`` keyed by term, or a
    ``PCAOLSResult`` for a text with one term. ``text`` is ``None``, and
    ``fit_info``, ``sweep`` and ``n_no_vector`` are dicts keyed by text name.
    ``words``, ``clusters`` and ``snippets`` are keyed by term, across texts.
    """

    _access = (
        "stats", "fit_info", "sweep", "covariates", "params", "pvalues", "test", "model",
        "words", "clusters", "snippets",
        "beta", "gradient", "beta_norm", "alignment_scores", "conf_int(...)", "report()",
        "attach(...)",
    )

    def __init__(
        self,
        leaves: dict[str, PCAOLSResult | RegressionResult],
        tests: list[TermTest],
        *,
        by_text: bool = False,
    ):
        super().__init__()
        self._leaves = dict(leaves)
        self.test = RegressionTestView(list(tests))
        first = self._first_leaf()
        self.model = first.model
        self.fit_args = first.fit_args
        self._formula_shown = first._formula_shown
        self._term_tests, self._joint_tests = first._term_tests, first._joint_tests
        self._whole_test, self._obs_index = first._whole_test, first._obs_index
        self.stats = first._stats_view_cls(
            replace(first.stats._stats, beta_norm=None, delta=None, iqr_effect=None)
        )
        self._by_text = by_text
        if by_text:
            # Each entry is one text: its own settings, sweep and counts.
            self.text = None
            self.embeddings = None
            self.fit_info = {k: v.fit_info for k, v in self._leaves.items()}
            self.sweep = {k: v.sweep for k, v in self._leaves.items()}
            self.n_no_vector = {k: v.n_no_vector for k, v in self._leaves.items()}
        else:
            self.text = first.text
            self.embeddings = first.embeddings
            self.lexicon, self.window, self.sif_a = first.lexicon, first.window, first.sif_a
            self.fit_info = first.fit_info
            self.sweep = first.sweep
            self.n_no_vector = first.n_no_vector

    def _view_leaves(self) -> dict:
        """One leaf per term, keyed by term label, also when a text's entry holds several terms."""
        from ssdiff.results.page import _regression_leaves
        return {key: leaf for _, key, leaf in _regression_leaves(self)}

    def _zoom_path(self, key) -> str:
        # Views are keyed by term, but a result of several texts is keyed by text name.
        from ssdiff.results.page import _regression_leaves
        name = next((n for n, k, _ in _regression_leaves(self) if k == key), None)
        if name is None:
            return f"result[{key!r}]"
        if isinstance(self._leaves[name], RegressionResult):
            return f"result[{name!r}][{key!r}]"
        return f"result[{name!r}]"

    def _first_leaf(self) -> PCAOLSResult:
        first = next(iter(self._leaves.values()))
        return first._first_leaf() if isinstance(first, RegressionResult) else first

    def attach(self, texts=None, embeddings=None):
        """``Result.attach`` for a one-text result; for several texts, ``texts`` and
        ``embeddings`` are dicts keyed by text name, each forwarded to that text's entry."""
        if not self._by_text:
            return super().attach(texts=texts, embeddings=embeddings)
        for given in (texts, embeddings):
            if given is not None and not isinstance(given, dict):
                raise TypeError(
                    "attach() on a result of several texts takes dicts keyed by text "
                    f"name, e.g. texts={{'essay': ...}}; got {type(given).__name__}."
                )
        for name, entry in self._leaves.items():
            entry.attach(
                texts=(texts or {}).get(name), embeddings=(embeddings or {}).get(name)
            )
        return self

    @property
    def covariates(self) -> CovariatesView:
        """The formula's coefficients with the text terms held fixed; see ``PCAOLSResult.covariates``."""
        return self._first_leaf().covariates

    def report(self, *,
               clusters: bool | dict | None = True,
               top_words: bool | dict | None = True,
               extreme_docs: bool | dict | None = True,
               misdiagnosed: bool | dict | None = True) -> Report:
        """Build a multi-section narrative Report for this regression.

        The model, its fit settings, the text-term tests, the joint tests
        (with several terms) and the covariates come first. Then each term's
        clusters and top words, and each text's extreme and misdiagnosed
        documents. The keywords and their defaults are those of
        ``PCAOLSResult.report()``.
        """
        from ssdiff.results.page import _regression_leaves

        tw = _resolve_section(top_words, {"n": 5}, name="top_words")
        cl = _resolve_section(
            clusters,
            {"n": 10, "n_words": 5, "n_snippets": 1},
            name="clusters",
        )
        ed = _resolve_section(extreme_docs, {"n": 5}, name="extreme_docs")
        md = _resolve_section(misdiagnosed, {"n": 5}, name="misdiagnosed")

        leaves = _regression_leaves(self)
        # Every term of a text shares the text's settings and the model's y_hat,
        # so the text-level sections come from its first leaf.
        first_of_text = {}
        for name, _, leaf in leaves:
            first_of_text.setdefault(name, leaf)

        s = self.stats
        model_rows = [("formula", self._formula_shown), ("r²", fmt_r(s.r2))]
        if "r2_adj" in s.columns:
            model_rows.append(("r²_adj", fmt_r(s.r2_adj)))
        p_model = self.f_pvalue if np.isfinite(self.f_pvalue) else self.llr_pvalue
        model_rows += [("n_raw", fmt_count(s.n_raw)), ("n_kept", fmt_count(s.n_kept)),
                       ("p (model vs. outcome ~ 1)", fmt_p(p_model))]
        sections = [Section(title="Model", kind="kv", rows=model_rows)]

        for name, leaf in first_of_text.items():
            fit_rows = leaf._fit_info_rows()
            provenance = _embeddings_row(leaf.embeddings)
            if provenance is not None:
                fit_rows.append(provenance)
            if fit_rows:
                title = f"Fit info — {name}" if self._by_text else "Fit info"
                sections.append(Section(title=title, kind="kv", rows=fit_rows))

        terms = self._term_tests
        by_key = {key: leaf for _, key, leaf in leaves}
        sections.append(Section(
            title="Text terms", kind="table",
            headers=["term", "df", "F" if terms[0].name == "wald_f" else "χ²", "p",
                     "β norm", "Δ (Q4−Q1)"],
            rows=[[t.label, f"{t.df:g}", fmt_d(t.statistic), fmt_p(t.pvalue),
                   fmt_d(by_key[t.label].stats.beta_norm),
                   fmt_d(by_key[t.label].stats.iqr_effect)] for t in terms],
            numeric=[False, True, True, True, True, True],
        ))
        if len(terms) > 1:
            # Mirrors the "Joint tests" block of summary().
            joint = self._joint_tests
            has_r2 = any(t.r2_delta is not None and np.isfinite(t.r2_delta) for t in joint)
            stat = "F" if joint[0].name == "f_test" else "χ²"
            sections.append(Section(
                title="Joint tests", kind="table",
                headers=["test", *(["ΔR²"] if has_r2 else []), stat, "p"],
                rows=[[t.label or "all text terms",
                       *([fmt_r(t.r2_delta, digits=3)] if has_r2 else []),
                       fmt_d(t.statistic), fmt_p(t.pvalue)] for t in joint],
                numeric=[False, *([True] if has_r2 else []), True, True],
            ))
        if len(self.covariates):
            sections.append(Section(
                title="Covariates", kind="table",
                headers=["term", "estimate", "SE", "statistic", "p",
                         "95% CI low", "95% CI high"],
                rows=[[c.term, fmt_d(c.estimate), fmt_d(c.se), fmt_d(c.statistic),
                       fmt_p(c.p_value), fmt_d(c.ci_low), fmt_d(c.ci_high)]
                      for c in self.covariates],
                numeric=[False] + [True] * 6,
            ))

        for _, key, leaf in leaves:
            for sec in leaf._word_sections(cl, tw):
                sec.title = f"{key} — {sec.title}"
                sections.append(sec)
        for name, leaf in first_of_text.items():
            for sec in leaf._doc_sections(ed, md):
                if self._by_text:
                    sec.title = f"{name} — {sec.title}"
                sections.append(sec)

        return Report(
            title=f"RegressionResult — {self._formula_shown}",
            subtitle=f"(n = {fmt_count(s.n_kept)}, r² = {fmt_r(s.r2)})",
            sections=sections,
        )

    def _summary(self) -> str:
        return (f"RegressionResult  {self._formula_shown}\n"
                f"  {'texts' if self._by_text else 'terms'}: {', '.join(self._leaves)}")
