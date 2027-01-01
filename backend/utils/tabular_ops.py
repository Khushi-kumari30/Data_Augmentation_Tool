"""Small dataframe helpers shared by tabular analysis and augmentation."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd

from utils.errors import DatasetError


def python_scalar(value):
    """Convert a NumPy scalar to a plain Python value."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    return value


def json_value(value):
    """Convert one cell into something the API can return as JSON."""
    if value is None or value is pd.NA:
        return None
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return None

    value = python_scalar(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    text = str(value)
    if len(text) > 300:
        return text[:300] + "..."
    return text


def round_number(value, digits=4):
    """Round a statistic for display. Missing statistics stay null."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, digits)


def as_numeric(series: pd.Series) -> pd.Series:
    """Return a numeric view without changing the stored column."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    return pd.to_numeric(series, errors="coerce")


def column_kind(series: pd.Series) -> str:
    """Classify a column as numerical or categorical.

    Boolean and datetime columns are categorical. An object column is treated
    as numerical only when almost every observed value can be parsed as a number.
    """
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    observed = int(series.notna().sum())
    if observed == 0:
        return "categorical"
    numeric = int(as_numeric(series).notna().sum())
    if numeric / observed >= 0.9:
        return "numerical"
    return "categorical"


def column_kinds(df: pd.DataFrame) -> dict[str, str]:
    return {str(column): column_kind(df[column]) for column in df.columns}


def is_integer_like(series: pd.Series) -> bool:
    """True when every observed value is a whole number."""
    numeric = as_numeric(series).dropna()
    if numeric.empty:
        return False
    values = numeric.to_numpy(dtype=float)
    return bool(np.all(np.isfinite(values)) and np.all(np.isclose(values, np.round(values))))


def is_identifier_like(series: pd.Series) -> bool:
    """True when nearly every row has its own value, as with an ID column."""
    observed = series.dropna()
    return len(observed) >= 5 and int(observed.nunique()) == len(observed)


def class_counts(series: pd.Series) -> dict[str, int]:
    labels = series.where(series.notna(), other="(missing)").map(lambda value: str(json_value(value) if value != "(missing)" else "(missing)"))
    counts = labels.value_counts()
    return {str(label): int(count) for label, count in counts.items()}


def suggest_target(df: pd.DataFrame, kinds: dict[str, str]) -> str | None:
    """Pick a likely class column so the overview can show class balance."""
    preferred = {"label", "target", "class", "churn", "y", "outcome", "category"}
    for column in df.columns:
        name = str(column).strip().lower()
        unique = int(df[column].nunique(dropna=True))
        if name in preferred and 2 <= unique <= 30:
            return str(column)

    candidates = []
    for column in df.columns:
        unique = int(df[column].nunique(dropna=True))
        if 2 <= unique <= 12:
            # Prefer columns that already look like categories.
            priority = 0 if kinds[str(column)] == "categorical" else 1
            candidates.append((priority, unique, str(column)))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def dataframe_records(df: pd.DataFrame, offset: int = 0, limit: int = 8) -> list[dict]:
    view = df.iloc[max(0, offset): max(0, offset) + limit]
    records = []
    for raw in view.to_dict(orient="records"):
        records.append({str(key): json_value(value) for key, value in raw.items()})
    return records


def numeric_values(series: pd.Series) -> np.ndarray:
    values = as_numeric(series).to_numpy(dtype=float)
    return values[np.isfinite(values)]


def histogram_edges(values: np.ndarray, bins: int = 8) -> np.ndarray:
    if values.size == 0:
        return np.array([0.0, 1.0])
    low = float(np.min(values))
    high = float(np.max(values))
    if math.isclose(low, high):
        pad = 0.5 if math.isclose(low, 0.0) else max(abs(low) * 0.05, 0.5)
        return np.array([low - pad, high + pad])
    unique_count = int(np.unique(np.round(values, 6)).size)
    bin_count = max(1, min(bins, unique_count))
    return np.linspace(low, high, bin_count + 1)


def counts_for_edges(values: np.ndarray, edges: np.ndarray) -> list[int]:
    if values.size == 0:
        return [0] * (len(edges) - 1)
    counts, _ = np.histogram(values, bins=edges)
    return [int(count) for count in counts]


def edge_labels(edges: np.ndarray) -> list[str]:
    labels = []
    for left, right in zip(edges[:-1], edges[1:]):
        labels.append(f"{left:.2f} to {right:.2f}")
    return labels


def category_value_counts(series: pd.Series) -> pd.Series:
    labels = series.map(lambda value: "(missing)" if pd.isna(value) else str(json_value(value)))
    return labels.value_counts()


def require_columns(df: pd.DataFrame, requested, kind: str, kinds: dict[str, str]) -> list[str]:
    """Validate a column selection coming from the browser."""
    if requested is not None and not isinstance(requested, list):
        raise DatasetError("Select columns by name.")
    if requested is not None and any(not isinstance(column, str) or not column.strip() for column in requested):
        raise DatasetError("Select columns by name.")

    matching = [column for column in df.columns if kinds[str(column)] == kind]
    if requested is None:
        if kind == "numerical":
            chosen = [column for column in matching if not is_identifier_like(df[column])]
            if not chosen:
                chosen = list(matching)
        else:
            chosen = list(matching)
    else:
        unknown = [column for column in requested if column not in df.columns]
        if unknown:
            raise DatasetError("These columns are not in the dataset: " + ", ".join(unknown) + ".")
        wrong_kind = [column for column in requested if kinds.get(column) != kind]
        expected = "numerical" if kind == "numerical" else "categorical"
        if wrong_kind:
            raise DatasetError(
                "These columns are not "
                + expected
                + " and cannot be used for this technique: "
                + ", ".join(wrong_kind)
                + "."
            )
        chosen = list(requested)

    if not chosen:
        if kind == "numerical":
            raise DatasetError("Select at least one numerical column.")
        raise DatasetError("Select at least one categorical column.")
    return [str(column) for column in chosen]


def positive_int(value, label: str, maximum: int = 100_000):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise DatasetError(f"{label} must be a whole number.")
    try:
        if isinstance(value, float) and not value.is_integer():
            raise DatasetError(f"{label} must be a whole number.")
        number = int(value)
    except (TypeError, ValueError):
        raise DatasetError(f"{label} must be a whole number.") from None
    if number < 1 or number > maximum:
        raise DatasetError(f"{label} must be between 1 and {maximum}.")
    return number


def random_seed(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise DatasetError("Random seed must be a whole number.")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise DatasetError("Random seed must be a whole number.") from None
    if number < 0 or number > 2_147_483_647:
        raise DatasetError("Random seed must be between 0 and 2147483647.")
    return number


def unit_interval(value, label: str, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise DatasetError(f"{label} must be a number from 0 to 1.") from None
    if math.isnan(number) or number < 0 or number > 1:
        raise DatasetError(f"{label} must be a number from 0 to 1.")
    return number


def flag(params: dict, name: str, default: bool = False) -> bool:
    if name not in params or params[name] is None:
        return default
    value = params[name]
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def constraints_for(params: dict) -> dict:
    constraints = params.get("constraints") or {}
    if not isinstance(constraints, dict):
        raise DatasetError("Column constraints must be a JSON object of column names.")
    cleaned = {}
    for column, rule in constraints.items():
        if not isinstance(column, str) or not isinstance(rule, dict):
            raise DatasetError("Each column constraint needs a minimum, a maximum, or both.")
        cleaned_rule = {}
        for bound in ("min", "max"):
            if rule.get(bound) is None or rule.get(bound) == "":
                continue
            try:
                cleaned_rule[bound] = float(rule[bound])
            except (TypeError, ValueError):
                raise DatasetError(f"The {bound} constraint for {column} must be a number.") from None
        if "min" in cleaned_rule and "max" in cleaned_rule and cleaned_rule["min"] > cleaned_rule["max"]:
            raise DatasetError(f"The minimum for {column} cannot be greater than the maximum.")
        if cleaned_rule:
            cleaned[column] = cleaned_rule
    return cleaned
