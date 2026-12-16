# PUMATAC Tutorial
Tutorial for [PUMATAC (Pipeline for Universal Mapping of ATAC-seq)](https://github.com/aertslab/PUMATAC).  
Start each notebook in the tutorial root. Use a Bash kernel for notebooks 0, 2 and 4. Notebook 0 registers the archived Python kernel for notebooks 1, 3 and 5.

- For the FASTQ examples, run notebooks 0–4. Use the HyDrop extractor from single_cell_toolkit. The resource archive omits the s3-ATAC whitelist. Supply `PUMATAC_dependencies/whitelists/s3_atac_1.txt.gz` to include that sample.
- For QC on your own results, set `PUMATAC_OUTPUT_DIR` before starting Jupyter. The default Nextflow output is `PUMATAC_tutorial_preprocessing_out`. Use a separate working directory for each QC dataset.
- Without that variable, notebook 5 runs the standalone mouse Cell Ranger example. The full mouse example exceeded 32 GiB during QC in our local run.

In notebook `5_qc_diagnosis.ipynb`, you can find a detailed and ready-to-run notebook that will reproduce the main quality plots in our manuscript, but for your data. The tool works out of the box with 10x Genomics Cell Ranger output. The plots include cell filtering based on # fragments and TSS, violin plots for #fragments, TSS enrichment and FRIP, the stacked bar plot for the fraction of reads lost at each stage, and saturation plots. The resulting graphs will look like so:

![image](https://github.com/aertslab/PUMATAC_tutorial/assets/55103921/deb9e44d-cde5-47ef-af40-84fdb1cb6187)

If you use this tool, please cite [our 2023 Nature Biotechnology article](https://www.nature.com/articles/s41587-023-01881-x).  
De Rop, F.V., Hulselmans, G., Flerin, C. et al. Systematic benchmarking of single-cell ATAC-sequencing protocols. Nat Biotechnol (2023).
