import argparse
from pathlib import Path

import pandas as pd

from src.analyze import analyze_feedback, summarize_dataframe
from src.llm_layer import build_llm_prompt, generate_markdown_report


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "public_feedback_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze civic feedback and generate decision-ready outputs.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_FILE,
        help="Path to the feedback CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where reports and analyzed data will be written.",
    )
    parser.add_argument(
        "--city-name",
        default="Demo Smart City",
        help="City name used in the generated LLM prompt.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    analyzed_df = analyze_feedback(df)
    summary = summarize_dataframe(analyzed_df)

    analyzed_df.to_csv(output_dir / "analyzed_feedback.csv", index=False)
    (output_dir / "city_report.md").write_text(
        generate_markdown_report(analyzed_df, summary),
        encoding="utf-8",
    )
    (output_dir / "llm_prompt.txt").write_text(
        build_llm_prompt(analyzed_df, city_name=args.city_name),
        encoding="utf-8",
    )

    print("Analysis complete.")
    print(f"Processed {len(analyzed_df)} feedback entries from: {args.input.resolve()}")
    print(f"Saved analyzed dataset to: {output_dir / 'analyzed_feedback.csv'}")
    print(f"Saved city report to: {output_dir / 'city_report.md'}")
    print(f"Saved LLM prompt to: {output_dir / 'llm_prompt.txt'}")


if __name__ == "__main__":
    main()
