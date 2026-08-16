# Neural Network Trainer

This project is a compact C++17 binary classification workflow for tabular CSV data. It is built around a generic schema-driven preparation layer, so the same training pipeline can be reused for different datasets without being hardcoded to one sample project.

The current implementation includes:

- schema-based preprocessing for binary, cyclical, continuous, and categorical columns
- automatic 80/20 train/validation splitting
- configurable epochs, batch size, learning rate, and hidden layer layout
- model export to JSON
- prediction export to CSV
- per-batch training diagnostics for learning behavior inspection

---

## Project structure

```text
C:\self\neural
├── CMakeLists.txt
├── README.md
├── .gitignore
├── config/
│   └── config.json
├── src/
│   ├── neural_net.cpp
│   ├── data_prep.cpp
│   └── omnibus_lrt.cpp
├── include/
│   └── data_prep.h
├── data/
│   ├── .gitkeep
│   ├── example_project/
│   │   ├── .gitkeep
│   │   ├── ir_train.csv
│   │   ├── ir_test.csv
│   │   ├── ir_data_dictionary.csv
│   │   └── ir_sample_submission.csv
│   └── processed/
│       └── .gitkeep
├── build/
│   └── neural_net.exe
├── runs/
│   └── timestamped experiment folders such as:
│       └── 20260815_183835_example_project/
│           └── report.md
├── .git/
└── .vscode/
```

Notes:

- source code is under [src](src)
- public headers are under [include](include)
- runtime config lives under [config](config)
- raw dataset files are kept under [data](data)
- generated experiment artifacts are stored under [runs](runs)
- the repo root stays minimal and clean
- timestamped run folders are intentionally kept out of Git by the ignore rules

---

## Prerequisites

- Windows 10/11
- CMake 3.14+
- C++17 compiler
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

All runtime parameters must be set in the JSON config file. The default config is located under [config/config.json](config/config.json).

```powershell
.\build\neural_net.exe --config config\config.json
```

The CLI is intentionally minimal. Do not pass model, training, or batch settings as flags; set them in the JSON and keep all experiments reproducible.

Generated reports and batch outputs are written to timestamped folders under [runs](runs). This keeps the root directory clean and makes each experiment easy to review and compare.

Valid modes in the JSON are:

- trainval
- test
- predict

---

## Configuration

The project reads runtime settings from [config/config.json](config/config.json). This is the single source of truth for all parameters. A typical config includes:

```json
{
  "mode": "trainval",
  "data_dir": "data",
  "dataset_name": "example_project",
  "train_csv": "data/example_project/ir_train.csv",
  "test_csv": "data/example_project/ir_test.csv",
  "target_column": "is_delayed",
  "epochs": 30,
  "batch_size": 32,
  "learning_rate": 0.05,
  "hidden_width": 16,
  "hidden_layers": 1,
  "prediction_output": "predictions.csv",
  "model_output": "model_export.json"
}
```

The schema layer is the key abstraction:

- binary columns are read as 0/1 values
- cyclical values are encoded with sine/cosine pairs
- continuous values are normalized by feature range
- categorical values are one-hot encoded
- ignored columns are skipped entirely

---

## Setup for a new dataset

This section is intentionally written so an LLM or another agent can follow it deterministically without guessing. The objective is to wire any tabular CSV dataset into the generic training pipeline by editing only the dataset folder, the config, and the schema definition.

### Required end state

After setup, the project must satisfy all of the following:

1. a dataset folder exists under [data](data)
2. train and validation/test CSV files exist in that folder
3. [config/config.json](config/config.json) points to those files
4. the target column name is known and matches the CSV header
5. the schema in [src/data_prep.cpp](src/data_prep.cpp) lists the correct feature groups
6. generated outputs are written under [local](local)
7. the program runs with the command shown in the Build and Run sections

---

### LLM-safe operating contract

If an LLM is asked to set up a new dataset, it should follow this exact order:

1. Inspect the CSV headers and identify the target column.
2. Create a new dataset directory under [data](data), such as:

```text
data/
└── my_new_dataset/
    ├── train.csv
    ├── test.csv
    └── metadata.csv
```

3. Copy or create the CSV files with consistent column names across train and test data.
4. Update [config/config.json](config/config.json) with:
   - mode
   - data_dir
   - dataset_name
   - train_csv
   - test_csv
   - target_column
   - epochs
   - batch_size
   - learning_rate
   - hidden_width
   - hidden_layers
   - prediction_output
   - model_output
5. Define the schema in [src/data_prep.cpp](src/data_prep.cpp) by populating:
   - binary_columns
   - cyclical_columns and cyclical_periods
   - continuous_columns
   - categorical_columns
   - ignore_columns
6. Run the program with:

```powershell
.\build\neural_net.exe --config config\config.json
```

7. Keep all generated files in [runs](runs) rather than writing them to the repo root.

Do not invent column names that are not present in the CSV. Do not change the training code unless the dataset format is fundamentally different.

---

### Dataset contract

The project expects the following from any CSV dataset:

1. a header row exists
2. the target column is explicitly named
3. feature names are consistent between train and test files
4. each feature belongs to one logical group: binary, cyclical, continuous, or categorical
5. special ID or metadata fields are listed in ignore_columns

The schema is the contract. If the dataset does not match that contract, the agent should fix the dataset mapping or schema before running training.

---

### Example config for a new dataset

```json
{
  "mode": "trainval",
  "data_dir": "data",
  "dataset_name": "my_new_dataset",
  "train_csv": "data/my_new_dataset/train.csv",
  "test_csv": "data/my_new_dataset/test.csv",
  "target_column": "target_label",
  "epochs": 30,
  "batch_size": 32,
  "learning_rate": 0.05,
  "hidden_width": 16,
  "hidden_layers": 1,
  "prediction_output": "local/predictions.csv",
  "model_output": "local/model_export.json"
}
```

---

### Example schema mapping

Use the schema in [src/data_prep.cpp](src/data_prep.cpp) as the template. For a new dataset, define the feature groups like this:

- binary_columns: yes/no indicators, flags, toggles
- cyclical_columns: day-of-week, month, hour, or any repeating time field
- cyclical_periods: corresponding periods such as 7.0, 12.0, 24.0
- continuous_columns: measurement columns such as distance, score, duration, amount
- categorical_columns: string categories such as region, train_type, station_class
- ignore_columns: IDs, timestamps, row numbers, and non-features

The model pipeline will then encode, normalize, and split the rows without changing the training logic.

---

### Validation checklist before running

An LLM or user should confirm all of these before training begins:

- target column exists in both CSV files
- train/test columns are aligned
- all used feature names are present in the schema
- no duplicate or missing values break parsing
- batch_size is valid and not zero
- output paths are under [local](local)
- the project is built successfully with CMake

---

### Copy-paste prompt for an LLM

```text
Create a new dataset for this C++ neural network project.

Requirements:
1. Put the dataset in data/<dataset_name>/.
2. Make sure train.csv and test.csv exist with matching headers.
3. Set config values in config/config.json to the new dataset paths and target column.
4. Define schema groups in src/data_prep.cpp: binary_columns, cyclical_columns, continuous_columns, categorical_columns, ignore_columns.
5. Keep generated outputs under local/.
6. Run the executable with .\build\neural_net.exe --config config\config.json.
7. Do not hardcode dataset names into the project. Keep the solution generic.
```

---

## Output files

The project can produce:

- model export JSON with topology, metadata, and feature order
- CSV predictions for unlabeled data
- training logs during the batch loop

These outputs are treated as local project artifacts and are not meant to be committed to Git.

---

## Validation strategy

The default behavior uses:

- 80% for training
- 20% for validation

This keeps the evaluation meaningful and avoids scoring on the training split itself.

---

## Typical workflow

```powershell
# 1. configure the dataset and hyperparameters
# edit config\config.json

# 2. build the project
cmake -S . -B build
cmake --build build --config Release

# 3. run the training pipeline
.\build\neural_net.exe --config config\config.json

# 4. inspect the output and artifact files
Get-Content .\local\model_export.json
```

---

## Git hygiene

This repo intentionally keeps actual CSV data and generated outputs out of Git. That is why the project uses:

- [data](data) as a placeholder location
- [local](local) for local run artifacts
- [.gitignore](.gitignore) to exclude generated files

Keep only source, config, and repo metadata in version control.

---

## Notes

- keep all paths relative so the project remains portable
- do not hardcode local file paths into the code
- preserve the schema and target column explicitly when changing datasets
- use the local folder for run-specific artifacts and experiment outputs

---

## Summary

This repository is a generic template for tabular binary classification in C++. The architecture separates data preparation, training, export, and evaluation so it can be reused on different CSV datasets without rewriting the pipeline.
