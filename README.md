# Selective cellular recognition | CAR v5
Code only. Tested environment: Linux, CPython 3.12.16. Install in an isolated environment with pip install -r requirements.txt. The pins record the local environment. Use a writable extracted directory.

Run python run.py for the synthetic benchmark (seed 20261207, Table 2 and Figure 13). No data download is needed. Outputs in results/ are replaced on rerun. Run without -O to keep consistency checks enabled.

For the exploratory lineage benchmark, obtain GSE243002 from https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243002 and extract the original gzipped RNA matrix, feature and barcode triplets and matching BCR/TCR filtered contig annotations for seven specimens into raw_data/. Run python run.py --raw. Preserve original filenames. For GSM7798532, the loader checks for a unique one-character deletion in the annotation tag when exact matching fails. Confirm the mapping against GEO. The raw route requires separate verification.

car_baseline.py evaluates discrimination and shift policies. h3.py uses 100 repeated splits per specimen. shift.py runs the distinct cross-fitted sensitivity analysis. Seven specimens are the biological units. These analyses evaluate receptor-defined lineage classification. The historic benchmark in Supplementary Note 1 is excluded. This distribution contains no input data, reference results, figures or manuscript.
