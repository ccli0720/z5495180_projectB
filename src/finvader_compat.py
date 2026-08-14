"""A Python-3.13-compatible build of the FinVADER model.

Why this module exists
----------------------
The reference implementation builds FinVADER by importing the `finvader` package. That
package declares `requires_python >=3.8, <3.12`, and this repository runs 3.13.5, so it cannot
be installed here. Installing it anyway with `--ignore-requires-python` would make the
documented reproduction path depend on a flag that suppresses a check the package author
set on purpose, and putting it in `requirements-dev.txt` would produce a requirements
file that fails to install on the repository interpreter.

The model itself does not need the package. FinVADER is NLTK's VADER with two finance
word lists merged into its lexicon, and both lists are plain `term -> value`
dictionaries. `src/vendor/finvader/` holds those two dictionaries, extracted unmodified
from the official 1.0.4 source distribution and redistributed under Apache-2.0; see
`src/vendor/finvader/PROVENANCE.md` for the source URL, the archive checksum, and the
exact extraction step. **The lexicon content is the FinVADER authors' work, not mine.**

The construction order below reproduces `finvader.finvader(use_sentibignomics=True,
use_henry=True)` exactly:

    1. start from `nltk.sentiment.vader.SentimentIntensityAnalyzer`;
    2. add SentiBigNomics with the package's 0.1 scaling constant;
    3. add Henry on top, so Henry wins the 79 terms the two lists share.

Upstream merges with `{**sentibignomics_scaled, **henry}` and then a single
`lexicon.update(...)`, which gives Henry precedence over SentiBigNomics and gives both
precedence over the base VADER valences. `build_finvader_analyser` applies the same two
updates in the same order, so the resulting lexicon is identical.

Text handling is the same rule as `src/sentiment.py`: the raw `title` reaches the
analyser untouched. Casing, punctuation, and negation are inputs to VADER's rules, and
normalising them would change the number the model returns.

This module is build-only. The deployed app never imports it and never scores text - it
reads precomputed artifacts from `results/`.
"""
from __future__ import annotations

import json
import pathlib

VENDOR_DIR = pathlib.Path(__file__).resolve().parent / "vendor" / "finvader"
SENTIBIGNOMICS_PATH = VENDOR_DIR / "sentibignomics.json"
HENRY_PATH = VENDOR_DIR / "henry.json"

# FinVADER 1.0.4's own tuning constant. SentiBigNomics values run [-1, 1] while VADER
# valences run [-4, 4], and upstream shrinks the former by 0.1 before merging. Henry's
# values are merged unscaled, exactly as upstream does.
SENTIBIGNOMICS_SCALE = 0.1

FINVADER_VERSION = "1.0.4"
FINVADER_SOURCE_URL = "https://github.com/PetrKorab/FinVADER"
FINVADER_LICENSE = "Apache-2.0"
FINVADER_ARCHIVE_SHA256 = "4d1037dd4efbd4f7af47bcc1eb8d7f76d0a19c14d2991a4b067996ebfc146cbc"

# Expected sizes, asserted at build time so a truncated or edited vendored file fails
# loudly instead of silently producing a different model.
EXPECTED_SENTIBIGNOMICS_TERMS = 7_295
EXPECTED_HENRY_TERMS = 189

MODEL_VADER = "VADER"
MODEL_FINVADER = "FinVADER"

BASELINE_LABEL = "published baseline"
RESEARCH_LABEL = "research robustness comparison"

COMPATIBILITY_NOTE = (
    "finvader 1.0.4 declares requires_python >=3.8,<3.12 and this repository runs Python "
    "3.13.5, so the package is not installed. Its two lexicons are vendored unmodified "
    "from the official Apache-2.0 source distribution and merged onto NLTK's VADER in the "
    "same order the package uses, which reproduces the published model without the "
    "incompatible dependency"
)

# The six headlines the reference implementation scores by hand. Kept verbatim so
# the compatible build can be checked against the published behaviour.
CLASSROOM_HEADLINES = (
    "Nvidia beats earnings, shares surge to a record high",
    "Management issues a profit warning and cuts guidance",
    "The central bank sounded hawkish at today's meeting",
    "Shares plunge as the company slashes its dividend",
    "The firm reduced its debt and raised its outlook",
    "Regulators launch a probe into accounting practices",
)


def load_vendored_lexicon(path: pathlib.Path, expected_terms: int) -> dict[str, float]:
    """Read one vendored lexicon and check it is the size it should be."""
    if not path.exists():
        raise RuntimeError(
            f"the vendored FinVADER lexicon '{path.name}' is missing from {VENDOR_DIR}. "
            "See src/vendor/finvader/PROVENANCE.md for what it is and where it came from."
        )
    lexicon = json.loads(path.read_text(encoding="utf-8"))
    if len(lexicon) != expected_terms:
        raise RuntimeError(
            f"'{path.name}' holds {len(lexicon):,} terms, expected {expected_terms:,}; "
            "the vendored lexicon has been modified"
        )
    values = list(lexicon.values())
    if not all(isinstance(v, int | float) for v in values):
        raise RuntimeError(f"'{path.name}' contains a non-numeric sentiment value")
    return {str(term): float(value) for term, value in lexicon.items()}


def build_finvader_analyser():
    """Return a `SentimentIntensityAnalyzer` carrying the FinVADER 1.0.4 lexicon.

    Built once and reused. The `finvader` package rebuilds its combined word list on
    every call, which is fine for six headlines and far too slow for 146,830; building
    the analyser once returns the identical score, as the reference implementation's
    own helper notes.

    Never calls `nltk.download`: fetching a corpus is a one-time build step the student
    runs, matching `src.sentiment.load_vader_analyser`.
    """
    from src.sentiment import load_vader_analyser

    analyser = load_vader_analyser()

    sentibignomics = load_vendored_lexicon(SENTIBIGNOMICS_PATH, EXPECTED_SENTIBIGNOMICS_TERMS)
    henry = load_vendored_lexicon(HENRY_PATH, EXPECTED_HENRY_TERMS)

    # Step 2 then step 3, in that order: Henry overwrites SentiBigNomics on the terms
    # they share, and both overwrite the base VADER valence. Same result as upstream's
    # single update of {**sentibignomics_scaled, **henry}.
    analyser.lexicon.update(
        {term: value * SENTIBIGNOMICS_SCALE for term, value in sentibignomics.items()}
    )
    analyser.lexicon.update(henry)
    return analyser


def lexicon_provenance() -> dict[str, object]:
    """Describe the vendored resources, for the diagnostics table and the report."""
    sentibignomics = load_vendored_lexicon(SENTIBIGNOMICS_PATH, EXPECTED_SENTIBIGNOMICS_TERMS)
    henry = load_vendored_lexicon(HENRY_PATH, EXPECTED_HENRY_TERMS)
    shared = sorted(set(sentibignomics) & set(henry))
    return {
        "finvader_version": FINVADER_VERSION,
        "finvader_source_url": FINVADER_SOURCE_URL,
        "finvader_license": FINVADER_LICENSE,
        "finvader_archive_sha256": FINVADER_ARCHIVE_SHA256,
        "sentibignomics_terms": len(sentibignomics),
        "sentibignomics_scale": SENTIBIGNOMICS_SCALE,
        "henry_terms": len(henry),
        "terms_in_both_lists_henry_wins": len(shared),
        "lexicon_precedence": "NLTK VADER < SentiBigNomics x 0.1 < Henry",
        "vendored_material_is_third_party": True,
        "python_compatibility_note": COMPATIBILITY_NOTE,
    }


__all__ = [
    "BASELINE_LABEL",
    "CLASSROOM_HEADLINES",
    "COMPATIBILITY_NOTE",
    "EXPECTED_HENRY_TERMS",
    "EXPECTED_SENTIBIGNOMICS_TERMS",
    "FINVADER_ARCHIVE_SHA256",
    "FINVADER_LICENSE",
    "FINVADER_SOURCE_URL",
    "FINVADER_VERSION",
    "HENRY_PATH",
    "MODEL_FINVADER",
    "MODEL_VADER",
    "RESEARCH_LABEL",
    "SENTIBIGNOMICS_PATH",
    "SENTIBIGNOMICS_SCALE",
    "VENDOR_DIR",
    "build_finvader_analyser",
    "lexicon_provenance",
    "load_vendored_lexicon",
]
