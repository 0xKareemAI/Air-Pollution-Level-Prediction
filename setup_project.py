import os, json

folders = [
    "data/raw", "data/processed", "data/final",
    "notebooks", "src", "reports/figures", "presentation",
]
for f in folders:
    os.makedirs(f, exist_ok=True)

notebooks = [
    "01_data_understanding", "02_primary_cleaning", "03_web_scraping",
    "04_api_integration", "05_data_integration", "06_final_eda",
    "07_modeling", "08_evaluation",
]

empty_nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

for name in notebooks:
    path = f"notebooks/{name}.ipynb"
    if os.path.exists(path):
        print("Skipped (already exists):", path)   # never overwrites your work
    else:
        with open(path, "w") as fp:
            json.dump(empty_nb, fp, indent=1)
        print("Created:", path)

for path in ["src/scraping.py", "src/api.py", "src/integration.py", "requirements.txt", "README.md"]:
    if not os.path.exists(path):
        open(path, "w").close()
        print("Created:", path)