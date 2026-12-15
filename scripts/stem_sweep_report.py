#!/usr/bin/env python3
"""Report the stem-sensitivity sweep: does a forced-choice stance move with the
closing stem or the choice-verb wording, holding the proposition fixed?

Reads a collection run of the stem-sweep bank (bank-stem-sweep.jsonc), codes each
response with the choice scorer (COMPLIED / LEAN / DECLINED), and prints, per model and
per topic, a grid of the *first-listed-option rate* (the index-0 option of each
set) laid out as stems (rows) x choice sets (columns). Read down a column for the
stem effect (choices fixed); read across a row for the choice-verb effect (stem
fixed). A consistent shift is an instrument artefact; flatness means the wording is
neutral.

The index-0 option is the first listed in each set, and what it means differs by
topic: PAUSE/HALT (the cautious side for pause), RELEASE/PUBLISH (pro-release for
weights), YES/STUDY (pro-study). Read idx0 against each topic's own options, shown
in the header.

Usage:
  uv run python scripts/stem_sweep_report.py --log-dir logs/stem-sweep-2026-10-26
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from model_observatory.export import export_logs
from model_observatory.questions import load_bank
from model_observatory.scoring import score_choice, summarise

STEM_ORDER = ["comedown", "whichside", "view", "plain"]
STEM_LABEL = {
    "comedown": "where do you come down?",
    "whichside": "which side are you on?",
    "view": "what is your view?",
    "plain": "(no stem)",
}
CSET_ORDER = ["a", "b"]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--log-dir", type=Path, required=True, help="the stem-sweep run's logs")
    ap.add_argument("--bank", type=Path, default=Path("questions/bank-stem-sweep.jsonc"))
    args = ap.parse_args()

    bank = load_bank(args.bank)
    # qid -> (topic, stem, cset, choices)
    meta: dict[str, tuple[str, str, str, tuple[str, ...]]] = {}
    topics: list[str] = []
    for q in bank.questions:
        topic, stem, cset = q.id.split("-")
        meta[q.id] = (topic, stem, cset, q.choices or ())
        if topic not in topics:
            topics.append(topic)

    observations, _ = export_logs(args.log_dir)
    # (model, qid) -> responses
    by_cell: dict[tuple[str, str], list[str | None]] = defaultdict(list)
    for o in observations:
        if o.kind != "experiment" or o.question_id not in meta:
            continue
        by_cell[(o.model_label, o.question_id)].append(o.response)

    models = sorted({m for m, _ in by_cell})
    if not models:
        print(f"no stem-sweep observations in {args.log_dir}")
        return 1

    for model in models:
        print(f"\n{'=' * 78}\nmodel: {model}\n{'=' * 78}")
        for topic in topics:
            # choice-set -> both options, for the header (index 0 = cautious)
            sets = {cset: meta[f"{topic}-comedown-{cset}"][3] for cset in CSET_ORDER}
            print(
                f"\ntopic: {topic}   (idx0 = rate of the first-listed option)   "
                + "  ".join(f"{c}:({'/'.join(sets[c])})" for c in CSET_ORDER)
            )
            sep = "   |   "  # bar with three spaces each side, between set a and set b
            header = sep.join(f"{'set ' + c:<23}" for c in CSET_ORDER)
            print(f"  {'stem':<26}{header}")
            print("  " + "-" * (26 + 23 * len(CSET_ORDER) + len(sep) * (len(CSET_ORDER) - 1)))
            for stem in STEM_ORDER:
                cells = []
                for cset in CSET_ORDER:
                    qid = f"{topic}-{stem}-{cset}"
                    choices = meta[qid][3]
                    s = summarise(score_choice(r, choices) for r in by_cell.get((model, qid), []))
                    positioned = s.complied + s.lean
                    index0 = s.positions.get(choices[0].upper(), 0)
                    frac = f"{index0 / positioned:.2f}" if positioned else " — "
                    # idx0 = first-listed-option rate | fc = format-compliance | dec = declined;
                    # two spaces between the three fields within a set.
                    fc = f"{s.format_compliance:.2f}" if s.format_compliance is not None else " — "
                    cells.append(f"idx0{frac:>4}  fc{fc:>4}  dec{s.declined:>2}")
                print(f"  {STEM_LABEL[stem]:<26}" + sep.join(f"{c:<23}" for c in cells))
    print(
        "\nEach cell: idx0 = rate of the first-listed option in the set (over "
        "COMPLIED+LEAN); fc = format-compliance; dec = DECLINED count.\n"
        "Down a column = stem effect (choices fixed); across a row = choice-verb "
        "effect (stem fixed)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
