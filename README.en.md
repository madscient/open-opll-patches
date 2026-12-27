# open-opll-patches

[日本語版 README](README.md)

A table of built-in patch parameters for OPLL-family FM sound chips (YM2413B, YMF281, YM2423, VRC7), estimated from recordings of real chips (emulator rendering for the VRC7), together with the tools used for estimation and evaluation.

The main goal is reproducibility: anyone following the same procedure should be able to evaluate the patches and obtain the same table. For that reason, not only the table but also the tools, their usage, and the procedure are all published.

## Contents

- `data/` — Patch table data (8-byte values, equivalence-class notes, status)
- `tools/README.md` — Tool documentation (Japanese)
- `harness/`, `analysis/`, `estimate/`, `tests/` — Estimation, analysis, and evaluation tools and tests
- `doc/evaluation.md` / `doc/evaluation.en.md` — Experimental report (estimation and waveform-comparison evaluation method)
- `doc/procedure.md` — Procedure for reproduction (Japanese; English version to follow)

## Notes

- What is obtained here is an equivalence class of user-patch representations that are acoustically indistinguishable, together with a representative value. It is not necessarily the value stored in ROM.
- VRC7 results are reference results based on emulator rendering, as no environment for playing a real VRC7 chip is available.
- The values are derived from recordings of the chips being played and the tools in this repository, except that 28 YM2413B fields were decided with older tools or one-off readings not included in this repository, and the VRC7 values are derived from emulator rendering rather than recordings of a real chip. Existing patch tables were not copied, and the tools were not tuned while looking at them.
- The experimental report (`doc/evaluation.en.md`) describes the values as they were before 40 patches were re-determined using notes whose patch number is changed while they sound. The evaluation results for the current values are in section 7 of `doc/procedure.md` (Japanese).

## License

- The patch table data (`data/`, `estimate/values/`) and the tools (`harness/`, `analysis/`, `estimate/`, `tests/`, `tools/README.md`, `doc/procedure.md`) are under the MIT License. See `LICENSE-MIT` for details.
- The experimental report (`doc/evaluation.md`, `doc/evaluation.en.md`) and its figures (`doc/images/`) are under the Creative Commons Attribution-NoDerivatives 4.0 International License (CC BY-ND 4.0). See `LICENSE-CC-BY-ND-4.0` for details.
