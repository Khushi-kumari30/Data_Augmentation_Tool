import json
import pandas as pd

from analyzers.tabular import build_analysis, build_comparison
from augmenters.tabular import apply_augmentation


def main():
    df = pd.read_csv("sample_tabular.csv")
    original_snapshot = df.copy(deep=True)

    analysis = build_analysis(df, filename="sample_tabular.csv", offset=0, limit=5)
    assert analysis["summary"]["rows"] == 12
    assert analysis["summary"]["missing_values"] > 0
    assert analysis["summary"]["duplicate_rows"] == 1
    assert any("duplicate" in msg.lower() for msg in analysis["issues"])
    json.dumps(analysis)

    tech, gen_noise, changes, warnings = apply_augmentation(
        df,
        "numerical_noise",
        {
            "columns": ["age", "income", "credit_score"],
            "n_rows": 6,
            "noise_intensity": 0.1,
            "prevent_negative": True,
            "seed": 42,
        },
    )
    assert tech == "numerical_noise"
    assert len(gen_noise) == 6
    assert df.equals(original_snapshot), "Original DataFrame was mutated!"

    _, gen_smote, _, _ = apply_augmentation(
        df,
        "smote",
        {
            "target_column": "approved",
            "balance_mode": "minority",
            "minority_class": "no",
            "seed": 42,
        },
    )
    combined = pd.concat([df, gen_smote], ignore_index=True)

    comp = build_comparison(
        original=df,
        final=combined,
        generated_count=len(gen_smote),
        highlight_columns=["income", "credit_score", "plan"],
        class_column="approved",
    )
    assert comp["final_rows"] == len(combined)
    json.dumps(comp)

    print("Analysis score:", analysis["quality_score"], "| Issues:", analysis["issues"])
    print("Noise changes:", changes, "| Warnings:", warnings)
    print("SMOTE generated rows:", len(gen_smote), "| % increase:", comp["percentage_increase"])


if __name__ == "__main__":
    main()
