# Cached local mosaic

`local-mosaic --config config/local_mosaic_r83.json --out NEW_DIRECTORY` rebuilds the R66 gauge graph and conservative selection from existing physical tile files and native archives. It does not read RSLC or apply proposed integer corrections. Sites remain independent. The output includes `postprocess.json` for `local-postprocess`. Existing directories are protected. Native archive fallback paths are explicit in config. The two-site example is a regression fixture, not a universal project configuration.

Regression: compare dates, radar identities, selected validity, gauge labels, selected LOS and source indices against the original R66 HDF5 files before promoting. Native tile generation, R68 grading and resume are not included in this patch.
