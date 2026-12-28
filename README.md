# Predicting road traffic accidents (DLMCSPCSP01, Phase 3)

Severity classification, monthly forecasting and map-area prediction on British accident data, 2005-2017.
This is a research prototype, not a safety warning system.

## Install
Python 3.12 is recommended (tested with 3.12).

    pip install -r requirements.txt

## Data
Download "UK Road Safety: Traffic Accidents and Vehicles" from
https://www.kaggle.com/datasets/tsiaras/uk-road-safety-accidents-and-vehicles
and unzip Accident_Information.csv and Vehicle_Information.csv into this folder.
The data is not stored in this repository.

## Run

    python phase3_accidents.py

New output is written to `phase3_results/`. The results used in the report are in `results/`.
The run needs a few minutes and enough memory for the large CSV files (tested with 3 GB).
