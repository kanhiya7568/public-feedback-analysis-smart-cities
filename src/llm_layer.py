from __future__ import annotations

import pandas as pd


def build_llm_prompt(df: pd.DataFrame, city_name: str = "Smart City") -> str:
    """Create an LLM-ready prompt from analyzed civic feedback."""
    negative = df[df["sentiment"] == "Negative"]
    urgent = df.sort_values("urgency", ascending=False).head(5)
    category_counts = df["category"].value_counts().to_dict()
    ward_counts = df["ward"].value_counts().to_dict()

    return f"""You are an urban governance analyst for {city_name}.

Use the structured citizen feedback insights below to write:
1. an executive summary
2. the top 5 civic concerns
3. ward-wise hotspots
4. recommended municipal actions for the next 7 days
5. long-term improvement suggestions

Overall statistics:
- Total feedback entries: {len(df)}
- Negative feedback count: {len(negative)}
- Category distribution: {category_counts}
- Ward distribution: {ward_counts}

Most urgent complaints:
{urgent[['feedback_id', 'ward', 'category', 'urgency', 'feedback_text']].to_string(index=False)}

Write the summary in a professional tone for city administrators.
"""


def generate_markdown_report(df: pd.DataFrame, summary: dict[str, object]) -> str:
    """Create a local markdown report without requiring an external LLM."""
    top_categories = df["category"].value_counts().head(5)
    ward_summary = summary["ward_breakdown"].head(10).to_string(index=False)
    urgent_summary = summary["top_urgent_issues"].to_string(index=False)

    return f"""# Smart City Public Feedback Report

## Overview

- Total feedback processed: {summary['total_feedback']}
- Most common issue category: {summary['most_common_category']}
- Negative feedback count: {summary['negative_feedback_count']}
- Average urgency score: {summary['average_urgency']}

## Top Categories

{top_categories.to_string()}

## Key Observations

1. A large share of complaints are concentrated around essential urban services such as sanitation, roads, water supply, and public safety.
2. Higher urgency records indicate immediate risks related to sewage overflow, broken infrastructure, traffic hazards, and non-functional utilities.
3. Some feedback is positive, showing that cleanliness drives and street sweeping improvements are visible to citizens.
4. Governance-related complaints show a need for faster response tracking and more transparent grievance resolution.

## Ward-Level Snapshot

```text
{ward_summary}
```

## Highest Priority Complaints

```text
{urgent_summary}
```

## Recommended Actions

1. Resolve emergency sanitation, sewage, and road hazards within 24 to 48 hours.
2. Escalate non-functional street lights, traffic signals, and public safety risks to field teams immediately.
3. Review repeated water supply and leakage complaints for infrastructure maintenance planning.
4. Improve digital grievance status tracking to strengthen citizen trust.
5. Use the category and ward trends to allocate municipal resources more efficiently.
"""
