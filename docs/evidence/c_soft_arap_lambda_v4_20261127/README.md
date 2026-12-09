# Exact scripts and registration for C's completed lambda audit

These files are byte-preserved copies of the independent audit and display-only delivery scripts used for the completed revision-4 selection. The execution source is `e7f2bbe6ef2991765a9066c547e6e921e60968a2`; the numerical source files are also copied in the result page's `source_snapshot/` directory.

The arithmetic audit registration was fixed before the completed results were read. The two scripts check existing records; neither runs a solver or network. Audit receipts are linked from `../../results/c-soft-arap-lambda-v4-20261127/README.md`. They bind the complete original plan and all 55 output JSON files by hash. The full saved records are distributed separately in the result Release, rather than Git.

The original plan records absolute local artifact paths for provenance. An identical replay of its input-identity audit requires those original paths and bytes; this is not a claim of automatic relocation to another machine. The frozen weights can be consumed anywhere through the public C comparator API and the byte-identical `FREEZE.json`. Do not rewrite the frozen plan or rerun selection to relocate a copy.

`build_delivery.py` only extracts tables and copies existing evidence after both audits pass. It makes no new candidate choice, confidence interval or experiment. `SCRIPT_SHA256.json` records these script copies. The original 155-object test and tag are not changed.
