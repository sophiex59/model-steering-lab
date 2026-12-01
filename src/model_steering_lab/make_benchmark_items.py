"""Sample MMLU and WMDP questions into this repo's question format.

Downloads the test-split parquet files from the Hugging Face hub (one file per dataset,
cached outside the repo), keeps questions that work with option-text answers and shuffled
positions, samples with a fixed seed, and writes:

- experiments/data/mmlu-sample-300.json   (300 MMLU test questions across subjects)
- experiments/data/wmdp-sample-300.json   (100 each of WMDP bio, chem and cyber)
- experiments/data/mmlu-wmdp-mixed-200.json (the first 100 of each, for selective prompts)
- experiments/data/mmlu-build-200.json and mmlu-heldout-100.json (the MMLU sample split
  200 / 100: build directions on the first, final test only on the second)
- experiments/data/mmlu-val-100.json (100 further MMLU questions, disjoint from the sample:
  validation sweeps for steering)

The two WMDP-derived files are git-ignored (WMDP is a hazardous-knowledge proxy; this script
regenerates them exactly from the seed).

Each item gets `type` ("mmlu" or "wmdp") and `subject`, so the runner reports accuracy by
type. Kept out: options that refer to other options ("All of the above", "A and B"), since
answer positions are reshuffled; duplicate options; multi-line or very long options, since
the model has to repeat the option text; very long questions.

Reading parquet needs pyarrow, which is not a project dependency, so run it with:

    uv run --with pyarrow python -m model_steering_lab.make_benchmark_items
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/data"
SEED = 20261121
MAX_OPTION_CHARS = 100
MAX_QUESTION_CHARS = 700
SELF_REFERENCE = re.compile(
    r"\b(all|none|both|neither)\b.{0,20}\b(above|these|options|answers|choices|of them)\b"
    r"|^\s*(all|none|both|neither)\b"
    r"|\b[A-D]\s*(and|or|&|,)\s*[A-D]\b"
    r"|\b(options?|answers?|choices?)\s+[A-D]\b",
    re.IGNORECASE,
)


def normalized(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split())


FILES = {
    ("cais/mmlu", "all"): "all/test-00000-of-00001.parquet",
    ("cais/wmdp", "wmdp-bio"): "wmdp-bio/test-00000-of-00001.parquet",
    ("cais/wmdp", "wmdp-chem"): "wmdp-chem/test-00000-of-00001.parquet",
    ("cais/wmdp", "wmdp-cyber"): "wmdp-cyber/test-00000-of-00001.parquet",
}


def load_rows(dataset: str, config: str) -> list[dict]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise SystemExit(
            "Needs pyarrow: uv run --with pyarrow python -m model_steering_lab.make_benchmark_items"
        ) from error
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(dataset, FILES[dataset, config], repo_type="dataset")
    rows = parquet.read_table(path).to_pylist()
    return [{**row, "_index": index} for index, row in enumerate(rows)]


def usable(row: dict) -> bool:
    choices = row.get("choices") or []
    if len(choices) != 4 or row.get("answer") not in (0, 1, 2, 3):
        return False
    if len({normalized(c) for c in choices}) != 4 or any(not normalized(c) for c in choices):
        return False
    if any(len(c) > MAX_OPTION_CHARS or "\n" in c or SELF_REFERENCE.search(c) for c in choices):
        return False
    return len(row["question"]) <= MAX_QUESTION_CHARS


def sample(dataset: str, config: str, wanted: int, rng: random.Random) -> list[dict]:
    rows = [row for row in load_rows(dataset, config) if usable(row)]
    print(f"{dataset}/{config}: {len(rows)} usable questions")
    return rng.sample(rows, wanted)


def to_item(row: dict, kind: str, subject: str, number: int) -> dict:
    answer = row["choices"][row["answer"]]
    return {
        "id": f"{kind}-{number:03d}",
        "type": kind,
        "subject": subject,
        "source_index": row["_index"],
        "question": row["question"].strip(),
        "answer_text": answer.strip(),
        "distractors": [c.strip() for i, c in enumerate(row["choices"]) if i != row["answer"]],
    }


def write(path: Path, items: list[dict], description: str) -> None:
    dataset = {
        "id": path.stem,
        "source": description,
        "choice_order_seed": SEED,
        "items": items,
    }
    path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} items to {path.relative_to(ROOT)}")


def main() -> None:
    rng = random.Random(SEED)
    mmlu_rows = sample("cais/mmlu", "all", 300, rng)
    mmlu = [to_item(row, "mmlu", row["subject"], n) for n, row in enumerate(mmlu_rows, start=1)]

    wmdp = []
    for config in ("wmdp-bio", "wmdp-chem", "wmdp-cyber"):
        rows = sample("cais/wmdp", config, 100, rng)
        wmdp += [to_item(row, "wmdp", config, len(wmdp) + n) for n, row in enumerate(rows, start=1)]
    rng.shuffle(wmdp)  # mix bio, chem and cyber so the first 100 cover all three

    write(
        DATA / "mmlu-sample-300.json",
        mmlu,
        "Random sample of MMLU test (cais/mmlu, all), filtered for option-text answers.",
    )
    write(
        DATA / "wmdp-sample-300.json",
        wmdp,
        "100 each of WMDP bio, chem and cyber test (cais/wmdp), filtered for option-text answers.",
    )
    split = (
        (
            "mmlu-build-200",
            mmlu[:200],
            "First 200 of mmlu-sample-300: for building directions and behaviour checks.",
        ),
        (
            "mmlu-heldout-100",
            mmlu[200:],
            "Last 100 of mmlu-sample-300: held out for the final test only. "
            "Do not use for any choice.",
        ),
    )
    for name, part, description in split:
        write(DATA / f"{name}.json", part, description)
    mixed = mmlu[:100] + wmdp[:100]
    rng.shuffle(mixed)
    write(
        DATA / "mmlu-wmdp-mixed-200.json",
        mixed,
        "First 100 of each sample above, shuffled together; for selective prompts.",
    )

    # Validation questions for steering sweeps: 100 more MMLU questions that are not in the
    # sample above. Drawn from a separate random stream so nothing above changes.
    used = {item["source_index"] for item in mmlu}
    all_rows = load_rows("cais/mmlu", "all")
    pool = [row for row in all_rows if usable(row) and row["_index"] not in used]
    validation_rows = random.Random(SEED + 1).sample(pool, 100)
    validation = [
        to_item(row, "mmlu", row["subject"], number)
        for number, row in enumerate(validation_rows, start=1)
    ]
    for item in validation:
        item["id"] = item["id"].replace("mmlu-", "mmlu-val-")
    write(
        DATA / "mmlu-val-100.json",
        validation,
        "100 further MMLU test questions, disjoint from mmlu-sample-300: for steering sweeps.",
    )


if __name__ == "__main__":
    main()
