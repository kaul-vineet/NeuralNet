# Indian Railways Delay Classifier

A compact C++ neural-network binary classifier for predicting train delay using the Indian Railways dataset.

## Project goal

- predict the binary outcome `is_delayed`
- prepare data in a reproducible way
- keep a clear validation split for model selection
- run a hyperparameter sweep over epochs, learning rate, and hidden width
- preserve portable project structure across machines and sessions

---

## Recommended Git repository layout

This is the recommended working layout for portability and reproducibility:

```text
neural/
├── README.md
├── .gitignore
├── CMakeLists.txt
├── data_prep.cpp
├── data_prep.h
├── neural_net.cpp
├── omnibus_lrt.cpp
├── railway_delay_neural_study.md
├── build/
│   ├── neural_net.exe
│   └── omnibus_lrt.exe
├── indian-railways-predict-train-delay/
│   ├── ir_train.csv
│   ├── ir_test.csv
│   └── ...
└── .git/
```

### Notes

- `build/` contains generated binaries only
- the raw dataset stays in the project root under `indian-railways-predict-train-delay/`
- source files are kept under version control
- absolute Windows paths such as `C:\self\neural\...` should not be hardcoded in code or scripts

---

## Git setup

Initialize the repo and commit the project in a standard way:

```powershell
git init

git checkout -b main
git add .
git commit -m "Initial project setup"
```

To connect it to a remote repository:

```powershell
git remote add origin <your-repo-url>
git push -u origin main
```

This ensures the source, parameters, and data-prep logic stay available across machines and sessions.

---

## Prerequisites

- Windows 10/11
- CMake 3.14+
- a modern C++17 compiler (MSVC or MinGW/CLang)
- Git
- PowerShell or Command Prompt

---

## Build instructions

From the project root:

```powershell
cmake -S . -B build
cmake --build build
```

This will generate the executables in `build/`:

- `build\neural_net.exe`
- `build\omnibus_lrt.exe`

---

## Run the classifier

Use the encoded dataset and pass the arguments in this order:

```powershell
.\build\neural_net.exe .\indian-railways-predict-train-delay\ir_train.csv 500 50 0.05 16
```

Arguments:

1. data path
2. validation rows or sample count
3. epochs
4. learning rate
5. hidden width

Example sweep:

```powershell
$epochs = @(50, 100, 200, 400, 800, 1000)
$lrs = @(0.1, 0.05, 0.01, 0.005, 0.001)
$hidden = @(16, 32, 64, 128)

foreach ($h in $hidden) {
    foreach ($lr in $lrs) {
        foreach ($epoch in $epochs) {
            .\build\neural_net.exe .\indian-railways-predict-train-delay\ir_train.csv 500 $epoch $lr $h
        }
    }
}
```

---

## Data files

Expected files in the dataset directory:

```text
indian-railways-predict-train-delay/
├── ir_train.csv
├── ir_test.csv
├── ...
```

The model uses:

- `ir_train.csv` for training and validation
- `ir_test.csv` reserved for final evaluation when needed

---

## Validation strategy

The project uses an internal split:

- 80% training
- 20% validation

This is used to select hyperparameters without mixing validation results into the training process.

---

## Cross-machine reproducibility rules

To keep the project portable:

1. keep code in Git
2. do not hardcode absolute Windows paths in source files
3. store the dataset in the repo or a reproducible shared location
4. use relative paths in all run commands
5. keep build output in `build/`
6. record the exact command used for every experiment

---

## Current status

The study includes:

- binary classification on `is_delayed`
- preprocessing with feature encoding and scaling
- validation-based model selection
- grouped LRT work for model comparison
- hyperparameter sweep for epochs, learning rate, and hidden width

The best observed configuration in the recorded study was:

- epochs: 50
- learning rate: 0.05
- hidden width: 16
- validation accuracy: 85.00%

---

## Useful commands

```powershell
# configure
cmake -S . -B build

# build
cmake --build build

# run single model
.\build\neural_net.exe .\indian-railways-predict-train-delay\ir_train.csv 500 50 0.05 16

# run grouped LRT
.\build\omnibus_lrt.exe .\indian-railways-predict-train-delay\ir_train.csv 500
```

---

## Notes for future work

- keep all experiments in a reproducible script or log file
- prefer relative dataset paths
- record results with exact hyperparameters
- use a consistent repo layout to avoid local machine drift

---

## Summary

This project is designed to be simple, portable, and repeatable across machines:

- source is version-controlled in Git
- data is kept in the project tree
- build artifacts are separated into `build/`
- commands are documented and repeatable
- training and validation are controlled via explicit settings
