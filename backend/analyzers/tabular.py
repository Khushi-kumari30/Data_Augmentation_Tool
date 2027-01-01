"""Summaries, statistics, and chart data for a tabular dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils.tabular_ops import (
    as_numeric,
    category_value_counts,
    class_counts,
    column_kinds,
    counts_for_edges,
    dataframe_records,
    edge_labels,
    histogram_edges,
    is_identifier_like,
    is_integer_like,
    json_value,
    numeric_values,
    round_number,
    suggest_target,
)


def _column_profile(df: pd.DataFrame, col: Any, kind: str) -> dict:
    series = df[col]
    unique = int(series.nunique(dropna=True))
    profile: dict[str, Any] = {
        "name": str(col),
        "kind": kind,
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "unique": unique,
        "identifier": bool(is_identifier_like(series)),
        "integer": bool(kind == "numerical" and is_integer_like(series)),
    }
    if unique <= 30:
        counts = series.dropna().value_counts()
        profile["classes"] = [
            {"value": json_value(label), "count": int(count)}
            for label, count in counts.items()
        ]
    return profile


def _numeric_stat_row(series: pd.Series) -> dict:
    numeric = as_numeric(series)
    observed = numeric.dropna()
    if len(observed) > 1:
        std_val: Any = observed.std(ddof=1)
    elif len(observed) == 1:
        std_val = 0
    else:
        std_val = None

    return {
        "mean": round_number(observed.mean()) if len(observed) else None,
        "median": round_number(observed.median()) if len(observed) else None,
        "min": round_number(observed.min()) if len(observed) else None,
        "max": round_number(observed.max()) if len(observed) else None,
        "std": round_number(std_val) if std_val is not None else None,
        "missing": int(series.isna().sum()),
    }


def _categorical_stat_row(series: pd.Series) -> dict:
    observed = series.dropna()
    if observed.empty:
        return {
            "unique": 0,
            "most_frequent": None,
            "frequency": 0,
            "missing": int(series.isna().sum()),
        }

    counts = observed.value_counts()
    return {
        "unique": int(observed.nunique()),
        "most_frequent": json_value(counts.index[0]),
        "frequency": int(counts.iloc[0]),
        "missing": int(series.isna().sum()),
    }


def _distributions(
    df: pd.DataFrame,
    numerical_cols: list[Any],
    categorical_cols: list[Any],
) -> dict:
    numeric_charts: dict[str, dict] = {}
    for col in numerical_cols[:12]:
        values = numeric_values(df[col])
        edges = histogram_edges(values)
        numeric_charts[str(col)] = {
            "labels": edge_labels(edges),
            "counts": counts_for_edges(values, edges),
        }

    category_charts: dict[str, dict] = {}
    for col in categorical_cols[:12]:
        counts = category_value_counts(df[col])
        top = counts.head(8)
        category_charts[str(col)] = {
            "labels": [str(label) for label in top.index.tolist()],
            "counts": [int(count) for count in top.tolist()],
            "total_categories": int(counts.shape[0]),
        }
    return {"numerical": numeric_charts, "categorical": category_charts}


def _correlation(df: pd.DataFrame, numerical_cols: list[Any]) -> dict | None:
    cols = numerical_cols[:12]
    if len(cols) < 2:
        return None

    subset = pd.DataFrame({str(col): as_numeric(df[col]) for col in cols})
    corr = subset.corr().round(3)
    labels = [str(col) for col in cols]
    matrix = []
    for row_label in labels:
        row = []
        for col_label in labels:
            value = corr.loc[row_label, col_label]
            row.append(None if pd.isna(value) else float(value))
        matrix.append(row)
    return {"columns": labels, "matrix": matrix}


def build_analysis(
    df: pd.DataFrame,
    filename: str,
    load_messages: list[str] | None = None,
    offset: int = 0,
    limit: int = 8,
) -> dict:
    """Build the public analysis payload for one uploaded table."""
    raw_kinds = column_kinds(df)
    col_keys = list(df.columns)

    def _kind_for(col: Any) -> str:
        if col in raw_kinds:
            return raw_kinds[col]
        return raw_kinds.get(str(col), "categorical")

    columns = [_column_profile(df, col, _kind_for(col)) for col in col_keys]
    numerical_cols = [col for col in col_keys if _kind_for(col) == "numerical"]
    categorical_cols = [col for col in col_keys if _kind_for(col) == "categorical"]

    missing = int(df.isna().sum().sum()) if not df.empty else 0
    duplicates = int(df.duplicated().sum()) if not df.empty else 0

    target = suggest_target(df, raw_kinds)
    distribution = (
        class_counts(df[target]) if (target is not None and target in df.columns) else {}
    )

    issues: list[str] = []
    if missing:
        issues.append(f"{missing} missing value{'s' if missing != 1 else ''} found")
    if duplicates:
        issues.append(f"{duplicates} duplicate row{'s' if duplicates != 1 else ''} found")
    if distribution:
        counts = list(distribution.values())
        max_c = max(counts)
        min_c = min(counts)
        if max_c > 0 and (min_c / max_c) < 0.5:
            issues.append("Class imbalance detected")

    cells = max(1, df.shape[0] * df.shape[1])
    quality = 100
    quality -= min(40, round(missing / cells * 100))
    if duplicates:
        quality -= min(20, round(duplicates / max(1, len(df)) * 100))
    if any(issue.startswith("Class imbalance") for issue in issues):
        quality -= 15
    quality = max(0, int(quality))

    safe_offset = max(0, int(offset))
    safe_limit = min(50, max(1, int(limit)))

    return {
        "modality": "tabular",
        "filename": filename,
        "quality_score": quality,
        "summary": {
            "total_items": int(len(df)),
            "issues_found": len(issues),
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "numerical_columns": len(numerical_cols),
            "categorical_columns": len(categorical_cols),
            "missing_values": missing,
            "duplicate_rows": duplicates,
        },
        "issues": issues,
        "messages": list(load_messages or []),
        "metrics": {
            "numerical": [
                {"column": str(col), **_numeric_stat_row(df[col])}
                for col in numerical_cols
            ],
            "categorical": [
                {"column": str(col), **_categorical_stat_row(df[col])}
                for col in categorical_cols
            ],
            "distributions": _distributions(df, numerical_cols, categorical_cols),
            "correlation": _correlation(df, numerical_cols),
        },
        "class_distribution": distribution,
        "suggested_target": None if target is None else str(target),
        "columns": columns,
        "preview": dataframe_records(df, safe_offset, safe_limit),
        "preview_info": {
            "offset": safe_offset,
            "limit": safe_limit,
            "total": int(len(df)),
            "which": "original",
        },
    }


def _aligned_categories(
    original: pd.Series,
    augmented: pd.Series,
    limit: int = 8,
) -> dict:
    orig_counts = category_value_counts(original)
    aug_counts = category_value_counts(augmented)

    label_to_raw: dict[str, Any] = {}
    ordered_labels: list[str] = []

    for series_counts in (orig_counts, aug_counts):
        for raw_label in series_counts.index.tolist():
            key = str(raw_label)
            if key not in label_to_raw:
                label_to_raw[key] = raw_label
            if key not in ordered_labels and len(ordered_labels) < limit:
                ordered_labels.append(key)

    def _lookup(counts: pd.Series, key: str) -> int:
        raw = label_to_raw[key]
        if raw in counts.index:
            return int(counts.loc[raw])
        if key in counts.index:
            return int(counts.loc[key])
        return 0

    return {
        "labels": ordered_labels,
        "original": [_lookup(orig_counts, key) for key in ordered_labels],
        "augmented": [_lookup(aug_counts, key) for key in ordered_labels],
    }


def _numeric_chart(original: pd.Series, augmented: pd.Series) -> dict:
    orig_vals = numeric_values(original)
    aug_vals = numeric_values(augmented)

    if orig_vals.size == 0 and aug_vals.size == 0:
        combined = np.array([], dtype=float)
    elif orig_vals.size == 0:
        combined = aug_vals
    elif aug_vals.size == 0:
        combined = orig_vals
    else:
        combined = np.concatenate([orig_vals, aug_vals])

    edges = histogram_edges(combined)
    return {
        "labels": edge_labels(edges),
        "original": counts_for_edges(orig_vals, edges),
        "augmented": counts_for_edges(aug_vals, edges),
    }


def build_comparison(
    original: pd.DataFrame,
    final: pd.DataFrame,
    generated_count: int,
    highlight_columns: list[Any] | None = None,
    class_column: Any | None = None,
) -> dict:
    """Compare the stored original table with the augmented result."""
    raw_kinds = column_kinds(original)
    final_cols = set(final.columns)

    def _kind_for(col: Any) -> str:
        if col in raw_kinds:
            return raw_kinds[col]
        return raw_kinds.get(str(col), "categorical")

    highlighted = [col for col in (highlight_columns or []) if col in original.columns]
    numerical_cols = [col for col in highlighted if _kind_for(col) == "numerical"]
    categorical_cols = [col for col in highlighted if _kind_for(col) == "categorical"]

    for col in original.columns:
        kind = _kind_for(col)
        if kind == "numerical" and col not in numerical_cols and len(numerical_cols) < 6:
            numerical_cols.append(col)
        if kind == "categorical" and col not in categorical_cols and len(categorical_cols) < 6:
            categorical_cols.append(col)

    numeric_summary = []
    for col in numerical_cols:
        before = _numeric_stat_row(original[col])
        after = _numeric_stat_row(final[col]) if col in final_cols else {}
        numeric_summary.append(
            {
                "column": str(col),
                "original_mean": before["mean"],
                "augmented_mean": after.get("mean"),
                "original_median": before["median"],
                "augmented_median": after.get("median"),
                "original_std": before["std"],
                "augmented_std": after.get("std"),
            }
        )

    percentage = 0.0
    if len(original) > 0:
        percentage = round((len(final) - len(original)) / len(original) * 100, 2)

    class_chart = None
    if (
        class_column is not None
        and class_column in original.columns
        and class_column in final_cols
    ):
        class_chart = _aligned_categories(
            original[class_column], final[class_column], limit=12
        )

    return {
        "original_rows": int(len(original)),
        "generated_rows": int(generated_count),
        "final_rows": int(len(final)),
        "percentage_increase": percentage,
        "numeric_summary": numeric_summary,
        "charts": {
            "numerical": {
                str(col): _numeric_chart(original[col], final[col])
                for col in numerical_cols
                if col in final_cols
            },
            "categorical": {
                str(col): _aligned_categories(original[col], final[col])
                for col in categorical_cols
                if col in final_cols
            },
            "class_distribution": class_chart,
        },
    }
