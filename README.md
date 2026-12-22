# Selective cellular recognition
Code only. Tested environment: Linux, CPython 3.12.16. Install in an isolated environment with pip install -r requirements.txt. The pins record the local environment. Use a writable extracted directory.

Run python run.py for the synthetic benchmark (seed 20261207, Table 3 and Figure 6, formerly Table 2 and Figure 13). No data download is needed. Outputs in results/ are replaced on rerun. Run without -O to keep consistency checks enabled.

For the exploratory lineage benchmark, obtain GSE243002 from https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243002 and extract the original gzipped RNA matrix, feature and barcode triplets and matching BCR/TCR filtered contig annotations for seven specimens into raw_data/. Run python run.py --raw. Preserve original filenames. For GSM7798532, the loader checks for a unique one-character deletion in the annotation tag when exact matching fails. Confirm the mapping against GEO. The raw route requires separate verification.

car_baseline.py evaluates discrimination and shift policies. h3.py uses 100 repeated splits per specimen. shift.py runs the distinct cross-fitted sensitivity analysis. Seven specimens are the biological units. These analyses evaluate receptor-defined lineage classification.

## Additional reproducibility scripts

Run from the repository root in the environment above. Use a fresh working copy to avoid overwriting outputs.

* `python historical.py` independently generates the earlier synthetic benchmark (seed 2607) in historical/. The portable version omits unrelated prior-report metadata and JSON reads. It uses a shared development sample for fitting and calibration. This is distinct from the locked benchmark.
* After both run.py commands above, run `python checks.py` with assertions enabled. The checks/ directory contains the calibration quantile sweep, leave-one-specimen-out summaries of fixed versus tolerance differences, and pairwise shift bounds. Omission summaries average existing estimates over six retained specimens.
* Run `python figures.py` for previews of Figures 1–6 or `python figures.py full` for additional PDF and 600 dpi TIFF output in art/. Install Liberation Sans and Liberation Serif for consistent rendering. Figure 2 includes illustrative synthetic densities. File names in the original pipeline retain earlier numbering.

Only code and documentation are distributed. Obtain the public inputs from GEO as described above.
