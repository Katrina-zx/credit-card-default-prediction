# Dataset

I-Cheng Yeh (2009), **Default of Credit Card Clients**, UCI Machine Learning Repository.

- DOI: https://doi.org/10.24432/C55S3H
- Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Original XLS SHA-256: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`

The main script downloads the public dataset into this folder and verifies its checksum.
Downloaded data and CSV conversions are excluded from Git. A local original XLS or CSV can
also be supplied with `--data /path/to/file`.

The XLS uses its second row for column names; an ordinary CSV uses its first row. The loader
recognizes both layouts. Analysis changes comprise field selection, renaming the target,
grouping education codes and constructing a count of monthly records with payment delays.

The original table contains 23 features, one client identifier and one target (25 columns).
The baseline uses six numeric predictors, including the derived delay count, and education.
