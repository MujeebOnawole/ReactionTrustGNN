# Data

## `raw/`

Four reaction-class files from HiTEA (King-Smith et al., 2024), copied unchanged from
https://github.com/emmaking-smith/HiTEA (`data/cleaned_datasets/`, commit `ccc8cce`).
They are redistributed under the HiTEA MIT licence, included here as `raw/HiTEA_LICENSE.txt`.
`python download_hitea.py` fetches the same files from the source.

| File | Chemistry | Rows |
| --- | --- | --- |
| `buchwald.csv` | Buchwald-Hartwig coupling | 3,083 |
| `ullmann.csv` | Ullmann coupling | 1,574 |
| `hetero_hydrogenation.csv` | Heterogeneous hydrogenation | 2,907 |
| `homo_hydrogenation.csv` | Homogeneous hydrogenation | 2,566 |

Of these 10,130 rows, 10,094 give a usable reaction record. The target is
`Product_Yield_PCT_Area_UV` (0 to 100), which is not an isolated yield.

### Excluded rows

The 36 rows that are not used are all Buchwald-Hartwig (3,083 rows in the file, 3,047 used). They are
`buchwald.csv` source rows 2943 to 3080, listed in `split/excluded_rows.csv`. All have the same
product and a recorded yield of 0. The catalyst and ligand fields are empty for these rows, and the
only catalyst information is a 3G OMs precatalyst name in `Catalyst_2_Short_Hand` (RockPhos,
tBuBrettPhos or XanthPhos, 12 rows each) that is not in the lookup tables.

Data preparation rule (`build_data.py`, `build_reaction_record`): every reaction in these data is
metal-catalysed, so a row with no catalyst or ligand entry cannot be encoded and is removed. A row
whose catalyst name is present but cannot be converted to a structure is kept, and its
catalyst/ligand slot is masked (see `split/parse_errors.csv`). The other three classes lose no rows.

## `splits/`

`evaluation_1.csv` to `evaluation_4.csv` give the role of every usable reaction
(`train`, `validation`, `calibration` or `test`) in each grouped evaluation.
`row_id` is `<class>:<zero-based row in the raw file>`. `group_id` identifies the
combination of precursor components and product. All rows of a group share one role.
Temperature, time, solvent and yield are not part of the group identity.
