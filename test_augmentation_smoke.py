from pathlib import Path
import sys
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from augmenters.tabular import apply_augmentation


def main():
    df = pd.read_csv("sample_tabular.csv")
    snapshot = df.copy(deep=True)

    runs = [
        (
            "numerical_noise",
            {
                "columns": ["age", "income", "credit_score"],
                "n_rows": 6,
                "noise_intensity": 0.1,
                "prevent_negative": True,
                "seed": 42,
            },
            6,
        ),
        (
            "row_variation",
            {
                "columns": ["age", "income", "credit_score"],
                "n_rows": 4,
                "variation_intensity": 0.1,
                "prevent_negative": True,
                "seed": 42,
            },
            4,
        ),
        (
            "random_oversampling",
            {"n_rows": 5, "seed": 42},
            5,
        ),
        (
            "categorical",
            {
                "columns": ["plan"],
                "n_rows": 4,
                "perturbation_rate": 0.5,
                "categorical_mode": "perturb",
                "seed": 42,
            },
            4,
        ),
        (
            "smote",
            {
                "target_column": "approved",
                "balance_mode": "minority",
                "minority_class": "no",
                "seed": 42,
            },
            6,
        ),
    ]

    for tech, params, expected_rows in runs:
        norm, gen, changes, warnings = apply_augmentation(df, tech, params)
        assert norm == tech
        assert len(gen) == expected_rows
        assert list(gen.columns) == list(df.columns)
        assert df.equals(snapshot), f"{tech} mutated the original DataFrame"
        print(f"[AUGMENT] {norm}: rows={len(gen)} | warnings={warnings} | changes={changes[0]}")


if __name__ == "__main__":
    main()
