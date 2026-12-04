# E-above: where and when e-taxis pay off in New York

Phase 1 (exploratory analysis) for the Data Science for Business module at Hochschule Furtwangen University, guided by Prof. Holger Ziekow.
Presented by Apoorv Chaturvedi and Rupan Dutta, 7 December 2026.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/capoorv6/e-above-taxi-analysis/blob/main/E-above_analysis.ipynb)

## What is here

| File | What it is |
|---|---|
| `E-above_analysis.ipynb` | The full analysis as a notebook, with every output and chart saved. Open it here on GitHub to read it, or in Colab to run it. |
| `E-above_analysis.py` | The same code as a Spyder script (cells marked with `# %%`). |
| `charts/` | The charts used on the slides. |
| `requirements.txt` | Python libraries used. |

## Data

NYC Taxi & Limousine Commission (TLC) yellow taxi trip records, January 2015 (12.7 million trips), with a summer check on July 2015 (11.6 million trips), and the TLC taxi zone lookup. The data files are not stored here because of their size; the first notebook cell downloads them from the TLC website.

## Key results

| Number | Meaning |
|---|---|
| 97.5% | of 500,000 sampled trips are usable after cleaning |
| 93% | of pickups are in Manhattan; peak at 6–7 pm |
| 21% | average tip of the fare (card trips; cash tips are not recorded) |
| 95% < 16 km | single trips are short, so range is no problem per trip |
| ≈ 15,000 a day | taxis end up in Brooklyn or the Bronx with no passenger back: about 4.1 million empty km a month (upper estimate) |
| July 2015 check | every finding holds: 92% Manhattan, tips 20.9%, ≈ 14,600 empty returns a day |

## How to run

- **In the browser:** click "Open in Colab" and choose Runtime → Run all (about 2 minutes, including the download).
- **On your own computer:** install the libraries in `requirements.txt` (Anaconda already has all except possibly `pyarrow`), put the data files (January, July and the zone lookup) next to the script and run it in Spyder or Jupyter.
