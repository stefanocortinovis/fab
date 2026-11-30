# Breast-cancer data dictionary

The breast cancer dataset analyzed by Shimomura et al. [1] is available online as [GEO GSE73002](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE73002). The dataset is used by the real-data study in `examples/ols_breast_cancer.ipynb`, which loads the original dataset from `examples/data/GSE73002_family.soft.gz`. This is a gzip-compressed SOFT file containing study metadata, sample tables and embedded platform annotations (GPL18941). If `GSE73002_family.soft.gz` is absent when running the notebook, it is downloaded automatically. The file will be explicitly included in the paper's online supplementary material.

### Further details

For 4,113 human subjects tested for breast cancer, it contains normalized microarray expression values for 2,540 microRNAs as covariates and a binary label for breast cancer status as the response.

SHA-256: `44926df9a860c4f9a9c6f6535880e5dba08f180bd009173d55eeb1577838d28d`.

| Field | Description | Used in analysis? |
|---|---|---|
| Sample accession (`GSM…`) | GEO identifier for one serum sample. | No; sample label only. |
| Sample `ID_REF` | Identifier of the measured microRNA (`MIMAT…`), matching platform `ID`. | No; microRNA label only. |
| Sample `VALUE` | Normalized microarray expression value (quantile-normalized); `null` denotes a missing value. Embedded `data_processing` metadata describe the original processing on the log2 scale. | **Yes: covariates.** |
| Sample `characteristics_ch1`, first entry | Diagnosis; `diagnosis: breast cancer` gives response 1, all other diagnoses give 0. | **Yes: binary label for breast cancer status.** |
| Sample `characteristics_ch1`, second entry | Tissue (`tissue: serum`). | No. |
| Platform `ID` | Microarray feature identifier, matching sample `ID_REF`. | No; annotation only. |
| Platform `miRNA_ID` | MicroRNA sequence identifier in miRBase, a microRNA database (e.g. `MIMAT0000062`); identical to `ID` in this file. | No; annotation only. |
| Platform `miRNA_ID_LIST` | MicroRNA name(s), e.g. `hsa-let-7a-5p`. | No; annotation only. |

### Preprocessing

The response is 1 when the diagnosis entry is exactly `diagnosis: breast cancer`, and 0 otherwise. Missing values are imputed by the median for each microRNA before standardizing each column to have mean zero and unit variance (`ddof=0`). A column of ones is prepended for the intercept.

### References

Please cite GSE73002 and Shimomura et al. [1] when using these data. The [GEO terms](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html) place no NCBI restrictions on use or distribution, while noting possible submitter rights. This third-party dataset is not covered by the repository's MIT code license.

[1] Shimomura, A., et al. (2016). “Novel combination of serum microRNA for detecting breast cancer in the early stage.” *Cancer Science*, 107(3), 326–334. [doi:10.1111/cas.12880](https://doi.org/10.1111/cas.12880).
