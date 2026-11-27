# Installation Guide

## Prerequisites

- Python 3.10 or later
- Internet access for Yahoo Finance downloads
- Optional: Google Colab or VS Code

## Setup Steps

1. Clone or open the project folder.
2. Create a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Recommended Environment

- VS Code for local development
- Google Colab for fast experimentation and model training

## Verify Installation

Run the following command to download data and validate the pipeline:

```bash
python main.py --symbol RELIANCE.NS --period 10y --collect-only
```

Then run the full pipeline:

```bash
python main.py --symbol RELIANCE.NS --period 10y
```
