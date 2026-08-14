# Vendored FinVADER lexicon resources - third-party, not student work

**Everything in this directory is third-party material. None of it is my own work.**
It is redistributed here under the Apache License 2.0. My contribution is limited to
the extraction step described below and to `src/finvader_compat.py`, which loads these
files; the lexicon terms and their sentiment values are entirely the work of the
FinVADER authors and the authors of the two underlying word lists.

## Source

| Field | Value |
|---|---|
| Package | `finvader` |
| Version | **1.0.4** |
| Source URL | <https://github.com/PetrKorab/FinVADER> |
| Distribution downloaded | `finvader-1.0.4.tar.gz` (sdist, 45,852 bytes) |
| Download URL | <https://files.pythonhosted.org/packages/94/27/b5f343f3f1b3f09166577d8b99a8fe8d26e50862ae9d26ee82e84dd070ce/finvader-1.0.4.tar.gz> |
| Archive SHA-256 | `4d1037dd4efbd4f7af47bcc1eb8d7f76d0a19c14d2991a4b067996ebfc146cbc` |
| Declared licence | Apache Software License (Apache-2.0) |
| Declared `requires_python` | `>=3.8, <3.12` |
| Retrieved | 2 August 2026 |

The archive SHA-256 above was verified against the digest published by PyPI for
`finvader` 1.0.4 before anything was extracted.

## Why the lexicons are vendored instead of the package being installed

This repository runs Python 3.13.5. `finvader` 1.0.4 declares `requires_python >=3.8, <3.12`,
so it cannot be installed here without overriding that constraint, and adding it to
`requirements-dev.txt` would produce a requirements file that fails to install on the
repository interpreter. Installing it with `--ignore-requires-python` would make the
documented reproduction path depend on a flag that suppresses a compatibility check the
package author set deliberately.

The two lexicons are plain Python dictionaries of `term -> value` with no dependencies
and no version-specific code. Extracting those dictionaries and loading them from JSON
reproduces the published model on Python 3.13 without installing an incompatible package
and without altering a single term or value.

## Files

| File | What it is |
|---|---|
| `sentibignomics.json` | The 7,295 terms returned by `finvader.SentiBignomics.lexicon1()`, values **unmodified** |
| `henry.json` | The 189 terms returned by `finvader.Henry.lexicon2()`, values **unmodified** |
| `LICENSE-Apache-2.0.txt` | Canonical Apache License 2.0 text from <https://www.apache.org/licenses/LICENSE-2.0.txt> |
| `LICENSE.upstream-verbatim.txt` | The `LICENSE` file exactly as shipped inside the sdist |

**A note on the upstream LICENSE file.** The `LICENSE` file inside `finvader-1.0.4.tar.gz`
is 39 bytes and contains only the classifier string `OSI Approved :: Apache Software License`;
it does not contain the licence text. It is preserved verbatim as
`LICENSE.upstream-verbatim.txt` so the distributed contents are not misrepresented, and the
canonical Apache-2.0 text is supplied alongside it as `LICENSE-Apache-2.0.txt` so this
redistribution carries an actual copy of the licence, as Apache-2.0 section 4 requires.

## The extraction step, in full

`SentiBignomics.py` and `Henry.py` were executed in isolation with `runpy.run_path`, their
`lexicon1()` and `lexicon2()` functions were called, and the returned dictionaries were
serialised to JSON with `sort_keys=True` for a stable, reviewable file. The serialisation
was then read back and compared for equality against the in-memory dictionaries, so the
JSON is byte-for-byte equivalent in content to what the package would have returned.

No term was added, removed, renamed, rescaled, or re-weighted. The 0.1 SentiBigNomics
scaling constant is **not** baked into `sentibignomics.json`: the values here are the raw
upstream values, and the scaling is applied at analyser build time in
`src/finvader_compat.py`, exactly where `finvader.finvader()` applies it.

## Sources of the two word lists

Cited as the FinVADER package and the Week 9 teaching material describe them. These are the
lists' own provenance, one level below the FinVADER package:

- **SentiBigNomics** - a domain sentiment lexicon of economics and finance terms
  (about 7,300 entries), values in [-1, 1].
- **Henry's word list** - 189 terms from Henry, Elaine, "Are Investors Influenced By How
  Earnings Press Releases Are Written?", *The Journal of Business Communication* 45, no. 4
  (2008). The attribution above is reproduced from the header comment of the vendored
  `Henry.py`; the underlying article was not independently retrieved for this project.
