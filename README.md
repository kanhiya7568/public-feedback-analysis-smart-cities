# Public Feedback Analysis System for Smart Cities Using Deep NLP and LLMs

This project analyzes citizen feedback collected by smart-city platforms such as mobile apps, helplines, web portals, and social channels. It combines practical NLP techniques with an LLM-ready reporting layer to help municipal teams understand public sentiment, detect urgent issues, and prioritize action.

## About

The system is built as a practical civic-tech analytics workflow for turning raw, unstructured citizen feedback into structured, decision-ready outputs. It is suitable for academic presentation, portfolio use, and early smart-city analytics prototyping.

## Problem Statement

City administrations receive large volumes of unstructured feedback:

- complaints about roads, drainage, garbage, water, and electricity
- suggestions for traffic, public safety, and civic services
- multilingual or informal messages with spelling variations
- repeated complaints from specific wards or neighborhoods

Manual review is slow and inconsistent. This system turns raw text into structured insights.

## Project Goals

- clean and normalize public feedback text
- classify feedback into smart-city service categories
- detect sentiment and urgency
- discover recurring topics using topic modeling
- generate ward-wise and category-wise summaries
- produce an LLM-ready briefing for decision-makers

## Project Structure

```text
.
|-- data/
|   `-- public_feedback_sample.csv
|-- outputs/
|-- src/
|   |-- __init__.py
|   |-- analyze.py
|   |-- llm_layer.py
|   `-- preprocess.py
|-- notebooks/
|-- main.py
|-- requirements.txt
`-- README.md
```

## Features

- Text preprocessing for noisy civic feedback
- Rule-based category detection for smart-city departments
- Lexicon-based sentiment analysis baseline
- Urgency scoring for crisis-like complaints
- Topic extraction using TF-IDF + NMF
- Automated markdown report generation
- Optional LLM prompt creation for advanced executive summaries


## Tech Stack
- Python
- NLP
- Scikit-learn
- Pandas
- NumPy
- TF-IDF
- NMF
- Matplotlib

## Sample Categories

- `Sanitation`
- `Roads`
- `Water Supply`
- `Electricity`
- `Traffic`
- `Public Safety`
- `Governance`
- `Parks & Public Spaces`

## Installation

```bash
pip install -r requirements.txt
```

## Run

Default run:

```bash
python main.py
```

Custom input, output directory, and city label:

```bash
python main.py --input data/public_feedback_sample.csv --output-dir outputs --city-name "Indore Smart City"
```

## Output

Running the pipeline creates:

- `outputs/analyzed_feedback.csv`
- `outputs/city_report.md`
- `outputs/llm_prompt.txt`

## Methodology

### 1. Preprocessing

- lowercase conversion
- punctuation and URL cleanup
- whitespace normalization
- stopword filtering

### 2. NLP Analysis

- category inference through civic keyword dictionaries
- sentiment scoring through positive and negative lexicons
- urgency estimation using high-severity complaint signals
- topic extraction using NMF on TF-IDF vectors

### 3. LLM Layer

The project includes an LLM-ready prompt builder that converts the analyzed data into a concise instruction block for a large language model. This is useful for:

- executive summaries
- ward-level alerts
- action recommendations
- trend explanation for city command centers

## Example Use Cases

- Smart city command center dashboards
- Municipal grievance analysis
- Ward-level escalation monitoring
- Citizen satisfaction studies
- Urban policy research projects

## Future Improvements

- multilingual support for Hindi and regional languages
- transformer-based civic intent classification
- live dashboard with Streamlit or Flask
- integration with GIS and ward maps
- anomaly detection for sudden complaint spikes
- fine-tuned LLM summarization on civic datasets

## Suggested Presentation Title

**Public Feedback Analysis System for Smart Cities Using Deep NLP and LLMs**

## Suggested Research Abstract

This project presents an intelligent public feedback analysis system for smart cities using Natural Language Processing and Large Language Model oriented summarization. The system processes unstructured citizen feedback gathered from digital grievance platforms and social participation channels. It performs text cleaning, sentiment detection, service-category classification, urgency scoring, and topic discovery to identify major civic issues across city wards. The processed outputs are converted into decision-ready summaries that can support municipal authorities in prioritizing action, improving service delivery, and strengthening citizen engagement. The architecture is designed as a practical baseline for future integration with transformer models, multilingual pipelines, and real-time smart-city dashboards.
