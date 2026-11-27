# Initial Data Quality Report

## Provenance

Downloaded from `https://github.com/NumiKun/Battery-Remaining-Useful-Life` (main branch archive) on workflow execution. The repository README describes this as **simulated** telemetry for 200 lithium-ion battery packs; this is not independently validated real-world measurement data.

## Raw observations

- Rows / columns: **172,779 / 31**
- Metadata rows / columns: **200 / 7**
- Unique battery IDs: **200**; observations per battery: 95–1,497 (median 886).
- Each row is a battery-cycle telemetry observation: `battery_id` plus `cycle_index` is unique (0 duplicate keys).
- Target: `remaining_useful_cycles`, a cycle-count RUL label. Valid labels: **129,523**; missing/censored labels: **43,256**.
- Exact duplicate rows: **0**. Numeric infinities: **0**.
- Missing values: `pack_temp_c` 1,727 (1.00%); target 43,256 (25.04%); `remaining_useful_efc` 43,256. All other observation fields have zero missing values.

## Types and categories

The full column dictionary is in `dataset_dictionary.csv`. Categorical frequencies: `{'battery_id': {'BAT-00019': 1497, 'BAT-00017': 1496, 'BAT-00094': 1496, 'BAT-00105': 1495, 'BAT-00059': 1495, 'BAT-00142': 1495, 'BAT-00197': 1494, 'BAT-00187': 1494}, 'timestamp': {'2022-06-12 16:54:51.958902008': 1, '2024-07-29 12:39:45.602861008': 1, '2024-07-12 09:32:28.857319208': 1, '2024-07-14 01:44:10.539581264': 1, '2024-07-14 17:00:50.394927880': 1, '2024-07-16 08:43:54.616769520': 1, '2024-07-18 15:51:38.662155392': 1, '2024-07-20 04:52:23.644533072': 1}, 'eol_reached': {True: 129523, False: 43256}, 'degradation_status': {'Normal': 60569, 'Moderate': 60434, 'Severe': 51606, 'Critical': 170}}`. The source metadata declares {'Train': 140, 'Validation': 30, 'Test': 30} batteries in its supplied splits.

## Range checks

Target range is 0–1469 cycles. `state_of_health_pct` range: 69.636–99.999; pack voltage mean range: 372.45–463.65 V. No infinities were found. Statistical extremes are retained unless they violate an explicit physical/data rule; source documentation does not establish validated instrument limits.
