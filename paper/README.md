# Paper draft (LaTeX, for Overleaf)

- `main.tex`: scaffold for the paper. Section headings, blue **Notes** (what each section should cover, as fragments
  pointing to `FACTS.md`), finished tables and figures, and red `[TODO: ...]` markers for open items. Write the prose
  yourself and delete each Notes block as you go. To hide notes in a build, redefine `\notes` and `\todo` as empty.
- `FACTS.md`: every number, its source and how strongly it can be stated. Write from this, not from memory.
- `references.bib`: bibliography. Entries with `VERIFY` in their note need checking against the source.
- `figures/`: copies of `docs/figures/leakage/` (regenerate there with `scripts/plot_leakage_figures.py`, then copy).

**Overleaf:** upload a zip of this folder (New Project → Upload Project), or `main.tex`, `references.bib` and
`figures/` individually. Compiler: pdfLaTeX (default). Local build: `tectonic -X compile main.tex`.

Every number in the draft comes from `docs/RESEARCH_LOG.md`, `docs/REPRODUCTION_RESULTS.md` or
`android_baseline/README.md`; update the paper when those change.
