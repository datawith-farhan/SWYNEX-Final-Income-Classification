# Data provenance and notes

`cleaned_adult.csv` is the Task 1 cleaned version of the UCI Adult Census Income dataset, unchanged from Tasks 2 and 3. Source: [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult), DOI `10.24432/C5XW20`. Refer to UCI for the original dataset terms and attributes. The original raw files and imputation parameters were not supplied in the previous project archives. Do not treat the supplied CSV as raw or claim that its cleaning was repeated from raw here.

The notebook normalizes income labels in memory and retains all observations during EDA; it removes exact duplicate rows before model training. `fnlwgt` is a census survey weight; results are unweighted. Recorded sex and race are not model predictors. The historical data and analysis are for education only.
