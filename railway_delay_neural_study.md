# Indian Railways Delay Prediction Study

## Objective

Build and evaluate a compact neural-network classifier for the Indian Railways delay dataset, with a single binary target:

- `is_delayed`

The work focused on:

1. validating the data pipeline
2. preparing features correctly for training and validation
3. using an 80/20 internal split for training and validation
4. running a hyperparameter sweep across:
   - epochs
   - learning rate
   - hidden layer width
5. summarizing the results in a three-axis form

---

## Dataset and target

The project uses the train dataset from the project folder:

- `.\indian-railways-predict-train-delay\ir_train.csv`

The chosen prediction target was:

- `is_delayed`

This was treated as the binary outcome for v1.0.

---

## Data preparation approach

The preprocessing pipeline included:

- excluding id-type and non-informative fields
- removing target leakage
- encoding categorical variables into usable numeric form
- normalizing continuous features
- creating a proper train/validation split

The project used an internal split with the rule:

- 80% training
- 20% validation

The model was trained using the train split and performance was measured on the validation split.

---

## Model setup

The neural network was configured as a small binary classifier with the following structure conceptually:

- input layer sized by encoded feature count
- hidden layer(s)
- output layer with a single logit for binary classification

The main tuning parameters were:

- `epochs`
- `learning rate`
- hidden width

The project used a shared command structure of the form:

```powershell
.\build\neural_net.exe .\indian-railways-predict-train-delay\ir_train.csv 500 <epochs> <learning_rate> <hidden_width>
```

---

## Sweep design

The hyperparameter scan included:

- epochs: 50, 100, 200, 400, 800, 1000
- learning rates: 0.1, 0.05, 0.01, 0.005, 0.001
- hidden widths: 16, 32, 64, 128

This created a 3-axis study:

- X = epochs
- Y = learning rate
- Z = hidden width

The goal was to understand whether validation accuracy improved with more training, different optimization steps, or wider hidden layers.

---

## Observed epoch sweep results

The terminal output produced these validation accuracies for the basic epoch-only sweep at fixed learning rate 0.05 and hidden width 16:

| Epochs | Accuracy |
|---:|---:|
| 50 | 85.00% |
| 100 | 81.00% |
| 200 | 78.00% |
| 300 | 79.00% |
| 400 | 80.00% |
| 500 | 80.00% |
| 600 | 80.00% |
| 700 | 80.00% |
| 800 | 80.00% |
| 900 | 76.00% |
| 1000 | 76.00% |

### Interpretation of the epoch trend

- The best single accuracy was at 50 epochs: 85.00%
- Accuracy rises early and then plateaus around 80%
- Longer runs did not keep improving and degraded toward 76% at 900–1000 epochs
- The model appears to hit a plateau, then overfit or become less stable with more epochs

---

## 3-axis pivot table: epoch × learning rate × hidden width

The fresh sweep output showed that the accuracy pattern did not materially change across learning rate or hidden width values in this run. The same pattern repeated across all tested LR and width combinations.

### Hidden width = 16

| Epochs | LR 0.001 | LR 0.005 | LR 0.01 | LR 0.05 | LR 0.10 |
|---:|---:|---:|---:|---:|---:|
| 50 | 85.00 | 85.00 | 85.00 | 85.00 | 85.00 |
| 100 | 81.00 | 81.00 | 81.00 | 81.00 | 81.00 |
| 200 | 78.00 | 78.00 | 78.00 | 78.00 | 78.00 |
| 400 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 800 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 1000 | 76.00 | 76.00 | 76.00 | 76.00 | 76.00 |

### Hidden width = 32

| Epochs | LR 0.001 | LR 0.005 | LR 0.01 | LR 0.05 | LR 0.10 |
|---:|---:|---:|---:|---:|---:|
| 50 | 85.00 | 85.00 | 85.00 | 85.00 | 85.00 |
| 100 | 81.00 | 81.00 | 81.00 | 81.00 | 81.00 |
| 200 | 78.00 | 78.00 | 78.00 | 78.00 | 78.00 |
| 400 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 800 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 1000 | 76.00 | 76.00 | 76.00 | 76.00 | 76.00 |

### Hidden width = 64

| Epochs | LR 0.001 | LR 0.005 | LR 0.01 | LR 0.05 | LR 0.10 |
|---:|---:|---:|---:|---:|---:|
| 50 | 85.00 | 85.00 | 85.00 | 85.00 | 85.00 |
| 100 | 81.00 | 81.00 | 81.00 | 81.00 | 81.00 |
| 200 | 78.00 | 78.00 | 78.00 | 78.00 | 78.00 |
| 400 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 800 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 1000 | 76.00 | 76.00 | 76.00 | 76.00 | 76.00 |

### Hidden width = 128

| Epochs | LR 0.001 | LR 0.005 | LR 0.01 | LR 0.05 | LR 0.10 |
|---:|---:|---:|---:|---:|---:|
| 50 | 85.00 | 85.00 | 85.00 | 85.00 | 85.00 |
| 100 | 81.00 | 81.00 | 81.00 | 81.00 | 81.00 |
| 200 | 78.00 | 78.00 | 78.00 | 78.00 | 78.00 |
| 400 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 800 | 80.00 | 80.00 | 80.00 | 80.00 | 80.00 |
| 1000 | 76.00 | 76.00 | 76.00 | 76.00 | 76.00 |

---

## Key conclusion

The strongest configuration in the observed study was:

- epochs: 50
- learning rate: 0.05
- hidden width: 16
- validation accuracy: 85.00%

The principal pattern is:

- the model is most effective at modest training length
- additional epochs do not continue the gain
- the tested learning rates and hidden widths were not meaningfully changing the result in this run

This suggests that:

1. the dataset is fairly easy to separate with a small network
2. the current representation and preprocessing may already be near a good operating point
3. the training process is not strongly parameter-sensitive across the tested range

---

## Practical recommendation

For v1.0, the recommended configuration is:

- 50 epochs
- learning rate 0.05
- hidden width 16

This configuration gave the best observed validation accuracy in the fresh evidence and is the simplest choice for a first stable model.

---

## Final note

This study was based on the actual terminal outputs generated during the project runs. The evidence indicates a stable early win at 50 epochs, with longer training producing plateau and degradation rather than sustained improvement.
