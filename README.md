# natal_chart_GNN

A GNN-based approach to predicting vocation (actor vs. non-actor) from
astrological natal charts. Planets are nodes, aspects are edges.

## Data
Charts sourced from [Astrodienst Astro-DataBank](https://www.astro.com/astro-databank/).
Due to licensing, the raw CSV is not included. Place `natal_charts_aa_complete.csv`
in the project root before running.

## Installation
pip install -r requirements.txt

## Usage
python train.py

## Key Results
- AUC: 0.58–0.60 (real positions) vs. 0.56 (shuffled control)
- Recall: 43.5% (real) vs. 1.2% (shuffled)
- Suggests astrological structure carries predictive signal

## License
MIT
