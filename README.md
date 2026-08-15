# Generic Neural Network Trainer

This project is a compact C++17 binary-classification training pipeline built around a schema-driven data-prep layer. It is designed to work with tabular CSV datasets in a reusable way, while keeping the default railway example as a working reference.

The project supports:

- schema-based preprocessing for binary, cyclical, continuous, and categorical features
- 80/20 train/validation splitting
- configurable epochs, batch size, learning rate, and network width
- model export to JSON for reproducibility
- prediction export to CSV
- a default dataset example under data/railways

---

## Project structure

```text
neural/
├── CMakeLists.txt
├── README.md
├── config.json
├── data_prep.cpp
├── data_prep.h
├── neural_net.cpp
├── omnibus_lrt.cpp
├── data/
│   └── railways/
│       ├── ir_train.csv
│       ├── ir_test.csv
│       ├── ir_data_dictionary.csv
│       └── ir_sample_submission.csv
├── build/
│   └── neural_net.exe
├── model_export.json
├── predictions.csv
├── railway_delay_neural_study.md
└── .git/
```

Notes:

- source code and config live in the repo root
- data files are kept under data/<dataset_name>/
- generated binaries go into build/
- training output and model export are generated as artifacts

---

## Prerequisites

- Windows 10/11
- CMake 3.14 or newer
- C++17 compiler (MSVC recommended on Windows)
- Git
- PowerShell or Command Prompt

---

## Build

From the project root:

```powershell
cmake -S . -B build
cmake --build build --config Release
```

This produces the executable:

```text
build\neural_net.exe
```

---

## Run the project

Use the default config file:

```powershell
.\build\neural_net.exe --config config.json
```

You can also override values directly from the command line:

```powershell
.\build\neural_net.exe --mode trainval --train data/railways/ir_train.csv --test data/railways/ir_test.csv --epochs 30 --batch-size 32 --lr 0.05 --hidden-width 16 --hidden-layers 1
```

Available modes:

- trainval
- test
- predict

---

## Configuration

The project reads runtime settings from config.json. This is the main configuration file for training and evaluation.

Example:

```json
{
  "mode": "trainval",
  "data_dir": "data",
  "dataset_name": "railways",
  "train_csv": "data/railways/ir_train.csv",
  "test_csv": "data/railways/ir_test.csv",
  "target_column": "is_delayed",
  "binary_columns": ["is_weekend", "is_peak_hour"],
  "cyclical_columns": ["month", "day_of_week", "departure_hour"],
  "cyclical_periods": [12.0, 7.0, 24.0],
  "continuous_columns": ["distance_km", "psr_count"],
  "categorical_columns": ["train_type", "season"],
  "ignore_columns": ["journey_id", "train_number"],
  "epochs": 30,
  "batch_size": 32,
  "lr": 0.05,
  "hidden_width": 16,
  "hidden_layers": 1,
  "prediction_output": "predictions.csv"
}
```

The schema is the key abstraction:

- binary columns are treated as 0/1 values
- cyclical columns are encoded with sine and cosine pairs
- continuous columns are scaled to a common range
- categorical columns are one-hot encoded
- ignored columns are skipped completely

---

## Dataset contract

To use another dataset, define a schema that matches your CSV file.

The rules are:

1. each column must be assigned to one logical group
2. the target column must be known
3. the same feature names and order must be used for training and testing
4. the CSV must have a consistent header row

A typical dataset folder should look like this:

```text
data/
└── my_dataset/
    ├── train.csv
    ├── test.csv
    └── optional_metadata.csv
```

Then set the paths and schema in config.json.

---

## Output files

After training, the project creates:

- model_export.json: trained weights, biases, topology, feature names, and metadata
- predictions.csv: prediction output for unlabeled data in predict mode

This makes the model explainable and portable.

---

## Validation strategy

The default project uses:

- 80% for training
- 20% for validation

This keeps the evaluation honest and prevents the model from being scored on its own training rows.

---

## Typical workflow

```powershell
# 1. configure the dataset and hyperparameters
# edit config.json

# 2. build the project
cmake -S . -B build
cmake --build build --config Release

# 3. run the training pipeline
.\build\neural_net.exe --config config.json

# 4. inspect the results
Get-Content model_export.json
```

---

## Git workflow

If you are starting from this repo, use:

```powershell
git checkout -b main
git add README.md data_prep.h data_prep.cpp neural_net.cpp config.json
git commit -m "Add generic schema-based neural network project"
git push -u origin main
```

If you already have a remote configured, the push command is simply:

```powershell
git push -u origin main
```

---

## Notes

- keep all paths relative so the project is portable
- do not hardcode absolute Windows paths into source files
- use config.json to preserve exact experiment settings
- keep the schema and target column explicit when working with new datasets

---

## Summary

This repo is meant to be a clean, reusable template for tabular binary classification with a neural network in C++. The architecture is intentionally generic: data prep, training, and export are separated so the same project can be reused across different datasets with very little change.
