# Exploratory Data Analysis

Raw EDA covers **172,779** cycle observations across **200** batteries. Memory usage is 74.76 MB. The target has 446.1 mean, 391.0 median, and 310.1 standard deviation cycles (range 0–1469).

Only `pack_temp_c` is missing among predictors (1,727 records). RUL and `remaining_useful_efc` are both absent in 43,256 censored records. There are no exact duplicate rows or duplicate battery-cycle records.

The figures show expected operational variation in SOC, current, temperature, voltage, and energy. State-of-health generally declines with cycle index in the selected trajectories. The IQR screen labels statistical extremes per numeric field (recorded in the preprocessing comparison), but these are not automatically errors: the repository's simulated-data documentation provides no measured instrument limits. RUL relates strongly to degradation state, while `remaining_useful_efc` and `eol_reached` are excluded as direct/future target information.

EDA is descriptive only. This dataset is simulated according to the source repository README, so figures demonstrate internal patterns rather than externally validated fleet behavior.
