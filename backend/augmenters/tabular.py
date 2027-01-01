"""Tabular augmentation techniques.

Each technique returns newly generated rows. The original DataFrame passed in
is never mutated. The caller decides whether to export only the generated rows
or concatenate them with the original rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils.errors import DatasetError
from utils.tabular_ops import (
    as_numeric,
    column_kinds,
    constraints_for,
    flag,
    is_identifier_like,
    is_integer_like,
    positive_int,
    python_scalar,
    random_seed,
    require_columns,
    unit_interval,
)

TECHNIQUE_ALIASES: dict[str, str] = {
    "numerical_noise": "numerical_noise",
    "noise": "numerical_noise",
    "gaussian_noise": "numerical_noise",
    "random_oversampling": "random_oversampling",
    "oversampling": "random_oversampling",
    "random_oversample": "random_oversampling",
    "smote": "smote",
    "smotenc": "smote",
    "categorical": "categorical",
    "categorical_augmentation": "categorical",
    "categorical_value_augmentation": "categorical",
    "row_variation": "row_variation",
    "row_duplication": "row_variation",
    "duplication": "row_variation",
}


def normalize_technique(name: str) -> str:
    if not isinstance(name, str):
        raise DatasetError("Choose an augmentation technique.")
    technique = TECHNIQUE_ALIASES.get(name.strip().lower())
    if technique is None:
        raise DatasetError(
            "Unknown technique. Choose numerical noise, random oversampling, SMOTE, "
            "categorical augmentation, or row variation."
        )
    return technique


def _kind_for_column(kinds: dict[str, str], column: Any) -> str:
    if column in kinds:
        return kinds[column]
    return kinds.get(str(column), "categorical")


def _sample_rows(df: pd.DataFrame, n_rows: int, seed: int | None) -> pd.DataFrame:
    if len(df) < 1:
        raise DatasetError("The dataset has no rows to sample from.")
    return df.sample(n=n_rows, replace=True, random_state=seed).reset_index(drop=True)


def _apply_bounds(
    values: np.ndarray,
    observed: np.ndarray,
    column: Any,
    clip: bool,
    prevent_negative: bool,
    constraints: dict[str, dict[str, Any]],
) -> np.ndarray:
    low: float | None = None
    high: float | None = None

    finite = observed[np.isfinite(observed)] if observed.size else observed
    if clip and finite.size:
        low = float(np.min(finite))
        high = float(np.max(finite))

    if prevent_negative:
        low = 0.0 if low is None else max(0.0, low)

    rule = constraints.get(str(column)) or constraints.get(column) or {}
    rule_min = rule.get("min")
    rule_max = rule.get("max")

    if rule_min is not None:
        min_val = float(rule_min)
        low = min_val if low is None else max(low, min_val)
    if rule_max is not None:
        max_val = float(rule_max)
        high = max_val if high is None else min(high, max_val)

    if low is not None and high is not None and low > high:
        raise DatasetError(
            f"Invalid bounds for column '{column}': minimum ({low:g}) is greater than maximum ({high:g})."
        )

    if low is None and high is None:
        return values

    return np.clip(
        values,
        -np.inf if low is None else low,
        np.inf if high is None else high,
    )


def _write_numeric(values: np.ndarray, original: pd.Series) -> pd.Series:
    if is_integer_like(original):
        rounded = np.where(np.isnan(values), np.nan, np.round(values))
        return pd.Series(rounded, index=range(len(values))).astype("Int64")
    return pd.Series(values, index=range(len(values)))


def _row_count(params: dict[str, Any]) -> int:
    count = positive_int(params.get("n_rows"), "Number of rows to generate")
    if count is None:
        raise DatasetError("Enter how many rows to generate.")
    return int(count)


def _numeric_modification(
    df: pd.DataFrame,
    params: dict[str, Any],
    kinds: dict[str, str],
    mode: str,
):
    """Sample existing rows, then modify only the selected numerical columns."""
    columns = require_columns(df, params.get("columns"), "numerical", kinds)
    n_rows = _row_count(params)
    seed = random_seed(params.get("seed"))
    intensity = unit_interval(
        params.get(
            "noise_intensity",
            params.get("noise_level", params.get("variation_intensity")),
        ),
        "Intensity",
        0.15 if mode == "noise" else 0.1,
    )
    clip = flag(params, "clip_to_original_range", False)
    prevent_negative = flag(params, "prevent_negative", False)
    constraints = constraints_for(params)

    generated = _sample_rows(df, n_rows, seed)
    rng = np.random.default_rng(seed)

    skipped: list[str] = []
    modified_cols: list[str] = []

    for column in columns:
        observed = as_numeric(df[column]).dropna().to_numpy(dtype=float)
        current = as_numeric(generated[column]).to_numpy(dtype=float)
        if observed.size == 0 or not np.any(np.isfinite(current)):
            skipped.append(str(column))
            continue

        if mode == "noise":
            std = float(np.std(observed, ddof=0))
            fallback_scale = (abs(float(np.mean(observed))) or 1.0) * 0.05
            scale = intensity * (std if std > 0 else fallback_scale)
            delta = rng.normal(0.0, scale, size=current.shape[0])
        else:
            span = float(np.max(observed) - np.min(observed))
            fallback_span = abs(float(np.mean(observed))) or 1.0
            limit = intensity * (span if span > 0 else fallback_span)
            delta = rng.uniform(-limit, limit, size=current.shape[0])

        finite_mask = np.isfinite(current)
        updated = current.copy()
        updated[finite_mask] = current[finite_mask] + delta[finite_mask]
        updated = _apply_bounds(
            updated, observed, column, clip, prevent_negative, constraints
        )

        if is_integer_like(df[column]):
            updated = np.where(np.isnan(updated), np.nan, np.round(updated))
            updated = _apply_bounds(
                updated, observed, column, clip, prevent_negative, constraints
            )

        generated[column] = _write_numeric(updated, df[column])
        modified_cols.append(str(column))

    if not modified_cols:
        raise DatasetError(
            "The selected numerical columns have no observed values to augment."
        )

    verb = "Added Gaussian noise to" if mode == "noise" else "Duplicated rows and varied"
    changes = [
        f"{verb} {', '.join(modified_cols)} with intensity {intensity:g}."
    ]
    if seed is not None:
        changes.append(
            f"Random seed {seed} was used so the same settings can be repeated."
        )

    warnings: list[str] = []
    if skipped:
        warnings.append(
            "These columns had no observed values and were left unchanged: "
            + ", ".join(skipped)
            + "."
        )
    return generated, changes, warnings


def numerical_noise(df: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]):
    return _numeric_modification(df, params, kinds, "noise")


def row_variation(df: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]):
    return _numeric_modification(df, params, kinds, "variation")


def random_oversampling(
    df: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]
):
    """Copy complete existing rows, with replacement, without changing cells."""
    del kinds
    seed = random_seed(params.get("seed"))
    raw_n_rows = params.get("n_rows")
    n_rows = (
        positive_int(raw_n_rows, "Number of rows to generate")
        if raw_n_rows not in (None, "")
        else None
    )

    if n_rows is None:
        percentage = params.get("sampling_percentage")
        if percentage in (None, ""):
            raise DatasetError(
                "Enter the number of additional rows or a sampling percentage."
            )
        try:
            pct = float(percentage)
        except (TypeError, ValueError):
            raise DatasetError("Sampling percentage must be a number.") from None
        if not np.isfinite(pct) or pct <= 0 or pct > 1000:
            raise DatasetError(
                "Sampling percentage must be greater than 0 and at most 1000."
            )
        n_rows = max(1, int(round(len(df) * pct / 100.0)))
        if n_rows > 100_000:
            raise DatasetError(
                "Sampling percentage would create more than 100000 rows. Choose a smaller value."
            )

    generated = _sample_rows(df, int(n_rows), seed)
    changes = [f"Randomly sampled {n_rows} complete existing rows with replacement."]
    if seed is not None:
        changes.append(
            f"Random seed {seed} was used so the same settings can be repeated."
        )
    return generated, changes, []


def _category_choices(series: pd.Series):
    observed = series.dropna()
    if observed.empty:
        return [], np.array([], dtype=float)
    counts = observed.value_counts(dropna=True)
    labels = [python_scalar(label) for label in counts.index.tolist()]
    probabilities = (counts / counts.sum()).to_numpy(dtype=float)
    return labels, probabilities


def categorical_augmentation(
    df: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]
):
    """Create rows from real categories only without inventing unseen values."""
    columns = require_columns(df, params.get("columns"), "categorical", kinds)
    n_rows = _row_count(params)
    seed = random_seed(params.get("seed"))
    rate = unit_interval(
        params.get("perturbation_rate", params.get("noise_intensity")),
        "Perturbation rate",
        0.3,
    )
    mode = params.get("categorical_mode") or "perturb"
    if mode not in {"perturb", "resample"}:
        raise DatasetError("Categorical mode must be perturb or resample.")

    generated = _sample_rows(df, n_rows, seed)
    rng = np.random.default_rng(seed)
    empty_columns: list[str] = []
    zero_draw_columns: list[str] = []

    for column in columns:
        labels, probabilities = _category_choices(df[column])
        if not labels:
            empty_columns.append(str(column))
            continue

        if mode == "resample":
            draws = rng.choice(len(labels), size=n_rows, p=probabilities)
            generated[column] = [labels[int(index)] for index in draws]
            continue

        mask = rng.random(n_rows) < rate
        draw_count = int(mask.sum())
        if draw_count == 0:
            zero_draw_columns.append(str(column))
            continue

        draws = rng.choice(len(labels), size=draw_count, p=probabilities)
        values = generated[column].tolist()
        for row_index, draw in zip(np.flatnonzero(mask), draws):
            values[int(row_index)] = labels[int(draw)]
        generated[column] = values

    if len(empty_columns) == len(columns):
        raise DatasetError(
            "The selected categorical columns have no observed values."
        )

    col_names = ", ".join(str(col) for col in columns)
    if mode == "resample":
        changes = [
            f"Sampled new values for {col_names} from the categories already present in each column."
        ]
    else:
        changes = [
            f"Sampled existing rows and replaced values in {col_names} "
            f"with probability {rate:g}, using only categories already in the data."
        ]
    if seed is not None:
        changes.append(
            f"Random seed {seed} was used so the same settings can be repeated."
        )

    warnings: list[str] = []
    if mode == "resample":
        warnings.append(
            "Resampling draws each selected column on its own, so combinations that never appear in the original data can be created."
        )
    if zero_draw_columns:
        warnings.append(
            "Perturbation rate was too low to modify any cells in: "
            + ", ".join(zero_draw_columns)
            + "."
        )
    if empty_columns:
        warnings.append(
            "These columns had no observed values and were left unchanged: "
            + ", ".join(empty_columns)
            + "."
        )
    return generated, changes, warnings


def _match_label(labels: list[Any], raw: Any) -> Any:
    for label in labels:
        if label == raw and type(label) is type(raw):
            return label
    for label in labels:
        if label == raw:
            return label
    for label in labels:
        if str(label) == str(raw):
            return label
    available = ", ".join(str(label) for label in labels)
    raise DatasetError(
        f"Class '{raw}' was not found in the target column. Available classes: {available}."
    )


def smote_augmentation(
    df: pd.DataFrame, params: dict[str, Any], kinds: dict[str, str]
):
    """Synthesize rows with SMOTE or SMOTENC without mutating the input."""
    target = params.get("target_column")
    if not isinstance(target, str) or not target.strip():
        raise DatasetError("Select a target column for SMOTE.")
    if target not in df.columns:
        raise DatasetError(f"The target column '{target}' was not found.")

    warnings: list[str] = []
    usable = df
    missing_target = int(df[target].isna().sum())
    if missing_target:
        usable = df[df[target].notna()].copy()
        warnings.append(
            f"{missing_target} row{'s' if missing_target != 1 else ''} with a missing target "
            "were left out of SMOTE. The stored original dataset was not changed."
        )
    if len(usable) < 2:
        raise DatasetError("SMOTE needs at least two rows with a target value.")

    class_count = int(usable[target].nunique(dropna=True))
    if class_count < 2:
        raise DatasetError("SMOTE needs at least two classes in the target column.")
    if class_count > 30:
        raise DatasetError(
            "This target has too many distinct values for SMOTE. Choose a class column with 30 or fewer classes."
        )

    feature_columns = [col for col in usable.columns if col != target]
    if not feature_columns:
        raise DatasetError(
            "SMOTE needs at least one feature column besides the target."
        )

    numerical = [
        col for col in feature_columns if _kind_for_column(kinds, col) == "numerical"
    ]
    categorical = [
        col for col in feature_columns if _kind_for_column(kinds, col) == "categorical"
    ]

    identifier_columns = [
        str(col) for col in numerical if is_identifier_like(usable[col])
    ]
    if identifier_columns:
        warnings.append(
            "These numerical columns look like identifiers and may receive new in-between values: "
            + ", ".join(identifier_columns)
            + ". Remove them before augmentation if the original IDs must stay unchanged."
        )

    if not numerical:
        raise DatasetError(
            "SMOTE builds new rows by interpolating numerical features. This selection has no numerical features "
            "besides the target. Use categorical augmentation or random oversampling instead."
        )

    y_labels = [python_scalar(value) for value in usable[target].tolist()]
    counts = pd.Series(y_labels).value_counts()
    majority_count = int(counts.max())
    mode = params.get("balance_mode") or "auto"
    if mode not in {"auto", "minority"}:
        raise DatasetError("Balance mode must be auto or minority.")

    if mode == "minority":
        requested = params.get("minority_class")
        minority_label = (
            counts.idxmin()
            if requested in (None, "")
            else _match_label(list(counts.index), requested)
        )
        current = int(counts.loc[minority_label])
        if params.get("target_count") not in (None, ""):
            final_count = positive_int(
                params.get("target_count"), "Desired class size"
            )
            if final_count is None:
                raise DatasetError("Enter a valid desired class size.")
        elif params.get("n_rows") not in (None, ""):
            extra = positive_int(
                params.get("n_rows"), "Number of rows to generate"
            )
            if extra is None:
                raise DatasetError("Enter how many rows to generate.")
            final_count = current + int(extra)
        else:
            final_count = majority_count

        if int(final_count) <= current:
            raise DatasetError(
                f"The selected class already has {current} rows. Choose a desired size larger than {current}."
            )
        sampling_strategy: Any = {minority_label: int(final_count)}
        neighbor_pool = current
        described_class = str(minority_label)
    else:
        if counts.nunique() == 1 and int(counts.min()) == majority_count:
            raise DatasetError(
                "The classes are already balanced. Choose a specific class and a larger desired size to generate more rows."
            )
        sampling_strategy = "auto"
        smaller = counts[counts < majority_count]
        neighbor_pool = (
            int(smaller.min()) if not smaller.empty else int(counts.min())
        )
        described_class = "the smaller classes"

    if neighbor_pool < 2:
        raise DatasetError(
            f"SMOTE cannot run because {described_class} has only {neighbor_pool} sample. "
            "At least 2 samples are required in a class before neighbors can be found."
        )

    k_neighbors = min(5, neighbor_pool - 1)
    if k_neighbors < 5:
        warnings.append(
            f"The neighbor count was reduced to {k_neighbors} because {described_class} "
            f"has only {neighbor_pool} samples."
        )

    encoded, categorical_indexes, imputed, category_labels = _encode_features(
        usable, feature_columns, categorical
    )
    if imputed:
        warnings.append(
            "Missing values in "
            + ", ".join(str(col) for col in imputed)
            + " were filled only inside the SMOTE calculation. Numbers use the median and categories use the most common value. The stored original dataset was not changed."
        )

    seed = random_seed(params.get("seed"))
    synthetic_x, synthetic_y, smote_warnings = _run_smote(
        encoded,
        np.array(y_labels, dtype=object),
        categorical_indexes,
        sampling_strategy,
        k_neighbors,
        seed,
    )
    warnings.extend(smote_warnings)

    generated = _decode_features(
        synthetic_x,
        synthetic_y,
        usable,
        feature_columns,
        category_labels,
        target,
    )
    generated = generated.reindex(columns=list(df.columns))

    changes = [
        f"Applied {'SMOTENC' if categorical_indexes else 'SMOTE'} using '{target}' as the class column."
    ]
    if mode == "minority":
        changes.append(f"Generated extra rows for class {described_class}.")
    else:
        changes.append(
            "Balanced the smaller classes toward the size of the largest class."
        )
    if seed is not None:
        changes.append(
            f"Random seed {seed} was used so the same settings can be repeated."
        )
    return generated, changes, warnings


def _encode_features(
    df: pd.DataFrame, feature_columns: list[Any], categorical: list[Any]
):
    """Turn mixed columns into a numeric matrix without mutating the source table."""
    encoded = pd.DataFrame(index=df.index)
    categorical_indexes: list[int] = []
    category_labels: dict[Any, list[Any]] = {}
    imputed: list[Any] = []
    categorical_set = set(categorical)

    for position, column in enumerate(feature_columns):
        if column in categorical_set:
            observed = df[column].dropna()
            if observed.empty:
                raise DatasetError(
                    f"Column '{column}' has no observed values, so SMOTE cannot use it."
                )
            mode = python_scalar(observed.mode(dropna=True).iloc[0])
            if df[column].isna().any():
                imputed.append(column)
            filled = df[column].map(
                lambda value, mode=mode: mode
                if pd.isna(value)
                else python_scalar(value)
            )
            labels: list[Any] = []
            lookup: dict[tuple[str, str], int] = {}
            codes: list[int] = []
            for value in filled.tolist():
                key = (type(value).__name__, str(value))
                if key not in lookup:
                    lookup[key] = len(labels)
                    labels.append(value)
                codes.append(lookup[key])
            encoded[column] = codes
            category_labels[column] = labels
            categorical_indexes.append(position)
        else:
            numeric = as_numeric(df[column])
            if numeric.notna().sum() == 0:
                raise DatasetError(
                    f"Column '{column}' has no observed numbers, so SMOTE cannot use it."
                )
            if numeric.isna().any():
                imputed.append(column)
            median = float(numeric.median())
            encoded[column] = numeric.fillna(median).astype(float)

    return encoded, categorical_indexes, imputed, category_labels


def _run_smote(
    encoded: pd.DataFrame,
    y: np.ndarray,
    categorical_indexes: list[int],
    sampling_strategy: Any,
    k_neighbors: int,
    seed: int | None,
):
    warnings: list[str] = []
    try:
        if categorical_indexes:
            from imblearn.over_sampling import SMOTENC

            sampler = SMOTENC(
                categorical_features=categorical_indexes,
                sampling_strategy=sampling_strategy,
                random_state=seed,
                k_neighbors=k_neighbors,
            )
        else:
            from imblearn.over_sampling import SMOTE

            sampler = SMOTE(
                sampling_strategy=sampling_strategy,
                random_state=seed,
                k_neighbors=k_neighbors,
            )
        resampled_x, resampled_y = sampler.fit_resample(
            encoded.to_numpy(dtype=float), y
        )
    except ImportError:
        raise DatasetError(
            "SMOTE is unavailable because imbalanced-learn is not installed in this Python environment."
        ) from None
    except ValueError:
        raise DatasetError(
            "SMOTE could not run with these settings. A class may have too few samples for the requested amount. "
            "Choose a smaller increase or a class with more rows."
        ) from None

    original_x = encoded.to_numpy(dtype=float)
    resampled_x = np.asarray(resampled_x, dtype=float)
    resampled_y = np.asarray(resampled_y, dtype=object)
    row_count = len(original_x)

    if len(resampled_x) <= row_count:
        raise DatasetError(
            "SMOTE did not generate any synthetic rows. No data was changed."
        )

    if not np.allclose(
        resampled_x[:row_count], original_x, rtol=1e-5, atol=1e-8, equal_nan=True
    ):
        warnings.append(
            "Resampled prefix differed slightly from the original rows; extracting trailing synthetic rows."
        )

    return resampled_x[row_count:], resampled_y[row_count:], warnings


def _decode_features(
    synthetic_x: np.ndarray,
    synthetic_y: np.ndarray,
    source: pd.DataFrame,
    feature_columns: list[Any],
    category_labels: dict[Any, list[Any]],
    target: Any,
) -> pd.DataFrame:
    decoded = pd.DataFrame(index=range(len(synthetic_x)))
    for position, column in enumerate(feature_columns):
        column_values = synthetic_x[:, position]
        if column in category_labels:
            labels = category_labels[column]
            decoded[column] = [
                labels[
                    int(
                        np.clip(
                            int(round(float(value))), 0, len(labels) - 1
                        )
                    )
                ]
                for value in column_values
            ]
        else:
            decoded[column] = _write_numeric(
                column_values, source[column]
            ).to_numpy()

    known_labels = [
        python_scalar(value) for value in source[target].dropna().unique().tolist()
    ]
    decoded[target] = [_match_label(known_labels, value) for value in synthetic_y]
    return decoded


def apply_augmentation(
    df: pd.DataFrame, technique: str, params: dict[str, Any] | None
):
    """Return ``(normalized_technique, generated_rows, changes, warnings)``.

    ``df`` is treated as read-only. Callers can concatenate ``generated_rows``
    onto a copy of the original table when exporting a combined dataset.
    """
    if not isinstance(params, dict):
        raise DatasetError("Augmentation settings must be a JSON object.")

    kinds = column_kinds(df)
    normalized = normalize_technique(technique)
    dispatch = {
        "numerical_noise": numerical_noise,
        "random_oversampling": random_oversampling,
        "smote": smote_augmentation,
        "categorical": categorical_augmentation,
        "row_variation": row_variation,
    }
    generated, changes, warnings = dispatch[normalized](df, params, kinds)
    generated = generated.reset_index(drop=True)
    if list(generated.columns) != list(df.columns):
        generated = generated.reindex(columns=list(df.columns))
    return normalized, generated, changes, warnings
