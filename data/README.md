# Input data

Put the election-result CSVs in this folder. The scripts expect these columns:

**Andhra Pradesh 2019 (`andhra_pradesh/data_prep.py`)**
`Winner party`, `Winner votes`, `Winner vote share %`, `Runner-up party`, `Runner-up votes`

**Andhra Pradesh retrospective / 2029 bootstraps**
- `df14`, `df19`: per-constituency vote shares `TDP`, `YSRCP`, `JSP` (175 rows, same constituency order)
- `df24`: `YSRCP`, `Alliance`, `base_Y`, `base_A`

**UK 2019 (`uk/tactical_transfer_2019_2024.py`)**
`Country name`, `Con`, `Lab`, `LD`

**UK 2024 Great Britain (`uk/forecast_2029.py`)**
`Lab`, `Con`, `RUK`
