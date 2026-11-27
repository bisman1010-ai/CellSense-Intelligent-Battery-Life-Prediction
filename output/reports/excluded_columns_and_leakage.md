# Predictor exclusions and leakage control

- `remaining_useful_cycles` is the label and is never a predictor.
- `remaining_useful_efc` is excluded: it is a direct remaining-life quantity and missing exactly with the target.
- `eol_reached` is excluded: it directly signals end-of-life/future target availability.
- `battery_id` and `timestamp` are excluded from fitted predictors to prevent identity memorization and raw timestamp leakage.
- `dataset_split` is an administrative split label; `degradation_status` is excluded because its prospective availability/derivation is not documented.

The model-ready CSV retains only `battery_id` for audit and split verification; training code must drop it. Train and test batteries are disjoint by construction: 140 Train versus 30 Test battery IDs, intersection 0. The supplied 30 Validation batteries are retained in the model-ready audit dataset but not used in `train.csv` or `test.csv`.
