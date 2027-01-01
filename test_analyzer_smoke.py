import json
from pathlib import Path
import sys
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from analyzers.tabular import build_analysis, build_comparison
from augmenters.tabular import apply_augmentation


def main():
    df = pd.read_csv("sample_tabular.csv")
    snapshot = df.copy(deep=True)

    analysis = build_analysis(df, filename="sample_tabular.csv", offset=0, limit=5)
    assert analysis["summary"]["rows"] == 12
    assert analysis["summary"]["missing_values"] > 0
    assert analysis["summary"]["duplicate_rows"] == 1
    assert any("duplicate" in msg.lower() for msg in analysis["issues"])
    json.dumps(analysis)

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
    assert df.equals(snapshot)
    json.dumps(comp)

    print("[ANALYZER] score:", analysis["quality_score"], "| issues:", analysis["issues"])
    print(
        "[COMPARISON] original_rows:",
        len(df),
        "| final_rows:",
        comp["final_rows"],
        "| % increase:",
        comp["percentage_increase"],
    )


if __name__ == "__main__":
    main()
