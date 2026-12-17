# Data

The empirical parts of the paper (Sections 2.4 and 5) use the **November 2026 vintage of FRED-MD**
(McCracken and Ng, 2016, *Journal of Business & Economic Statistics* 34(4), 574–589), published by the
Federal Reserve Bank of St. Louis at
<https://www.stlouisfed.org/research/economists/mccracken/fred-databases>.

The file is not redistributed here. To rerun the FRED-MD analyses:

1. Download the monthly vintage `2026-11.csv` from that page (the "FRED-MD: Monthly Data" list, or the
   archive of historical vintages once it moves there).
2. Save it as `data/2026-11-MD.csv`.
3. Run `make data-check`. It compares the file's SHA-256 checksum with that of the file used for the paper:

       78456359a2be3cf62ccfeb3a9283063fd0865c415a4d8f1b71ab7d70d617f947

The sample ends in 2025:09 because October 2025 is missing for 21 series in this vintage (the US federal
government shutdown). Transformations follow the vintage's own transformation codes (`load_fredmd` in
`code/fredmd_illustration.py`).

The tables can be rebuilt without the data: `make tables` uses the saved results in `results/`.
