"""
Dataset downloader for Driver English Coach
===========================================

Run this AFTER the Streamlit application works.

Downloads:
1. FLEURS: small test subsets for Hindi, Malayalam, Urdu and Arabic.
2. Tatoeba: small English-parallel sentence subsets for the same languages.
3. JFLEG: the available validation/test splits.
4. Common Voice: filters a LOCAL English Common Voice TSV to rows with
   non-empty accent metadata. You download/extract Common Voice yourself.

Install:
    python -m pip install -U datasets huggingface_hub pandas soundfile

Run all supported downloads:
    python download_datasets.py

Run one stage only:
    python download_datasets.py --only fleurs
    python download_datasets.py --only tatoeba
    python download_datasets.py --only jfleg

Filter an already downloaded/extracted Common Voice English dataset:
    python download_datasets.py --only commonvoice \
        --commonvoice-tsv /path/to/cv-corpus/en/train.tsv \
        --commonvoice-audio-dir /path/to/cv-corpus/en/clips

Notes:
- FLEURS is used here as an evaluation subset; Whisper does not need to be
  trained on it for the app's basic speech-to-text feature.
- Hugging Face dataset availability/configurations can change. If a dataset
  loader fails, the script prints the dataset and the likely next step.
- Common Voice accent metadata is self-reported and may be sparse. This
  script only keeps rows whose "accents" field is non-empty; inspect the
  resulting metadata before treating it as reliable ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_dataset, load_from_disk

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"

# FLEURS configuration IDs
FLEURS_CONFIGS = {
    "Hindi": "hi_in",
    "Malayalam": "ml_in",
    "Urdu": "ur_pk",
    "Arabic": "ar_eg",
}

# Tatoeba language identifiers used by many parallel-corpus releases.
# The loader below tries common Hugging Face dataset/config patterns.
TATOEBA_CODES = {
    "Hindi": "hin",
    "Malayalam": "mal",
    "Urdu": "urd",
    "Arabic": "ara",
}

SEED = 42


def save_dataset(dataset: Any, output_dir: Path) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        print(f"Already exists, skipping: {output_dir}")
        return
    dataset.save_to_disk(str(output_dir))
    print(f"Saved: {output_dir}")


def download_fleurs(limit: int) -> None:
    print("\n=== 1. FLEURS ===")
    for language, config in FLEURS_CONFIGS.items():
        output = DATA_DIR / "fleurs" / language.lower()
        if output.exists():
            print(f"{language}: already downloaded; skipping")
            continue
        try:
            # FLEURS' official repository has historically used a dataset
            # loading script. Recent `datasets` versions may not support it.
            ds = load_dataset(
                "google/fleurs",
                config,
                split="test",
                trust_remote_code=True,
            )
            ds = ds.select(range(min(limit, len(ds))))
            save_dataset(ds, output)
            print(f"{language}: {len(ds)} test recordings")
        except Exception as exc:
            print(f"\nFLEURS download failed for {language} ({config}).")
            print(f"Reason: {exc}")
            print(
                "Try a compatible datasets version in this environment, "
                "or use the FLEURS parquet files/a maintained Hugging Face "
                "mirror. Do not silently substitute another language config."
            )


def _try_tatoeba_load(language_code: str):
    """Try known Tatoeba dataset layouts without assuming one is available."""
    attempts = [
        ("Helsinki-NLP/tatoeba", f"{language_code}-eng", {}),
        ("Helsinki-NLP/tatoeba", None, {"lang1": language_code, "lang2": "eng"}),
        ("sentence-transformers/parallel-sentences", f"{language_code}-eng", {}),
    ]
    errors = []
    for repo, config, kwargs in attempts:
        try:
            if config is None:
                return load_dataset(repo, **kwargs)
            return load_dataset(repo, config)
        except Exception as exc:
            errors.append(f"{repo} / {config or kwargs}: {exc}")
    raise RuntimeError("\n".join(errors))


def _find_sentence_columns(ds) -> tuple[str, str]:
    """Identify the two text columns in a parallel-sentence dataset."""
    columns = list(ds.column_names)
    lower = {c.lower(): c for c in columns}

    # Common column names in parallel corpora.
    source_candidates = ["source", "sentence1", "text1", "translation", "english"]
    target_candidates = ["target", "sentence2", "text2", "translation"]
    for a in source_candidates:
        for b in target_candidates:
            if a in lower and b in lower and lower[a] != lower[b]:
                return lower[a], lower[b]

    text_cols = [c for c in columns if c.lower() in {"translation", "translations"}]
    if text_cols:
        return text_cols[0], text_cols[0]
    raise ValueError(f"Could not identify parallel text columns: {columns}")


def download_tatoeba(limit: int) -> None:
    print("\n=== 2. TATOEBA ===")

    language_configs = {
        "Hindi": "en-hi",
        "Urdu": "en-ur",
        "Arabic": "en-ar",
    }

    for language, config in language_configs.items():
        output = DATA_DIR / "tatoeba" / language.lower()

        if output.exists():
            print(f"{language}: already downloaded; skipping")
            continue

        try:
            ds = load_dataset(
                "sentence-transformers/parallel-sentences-tatoeba",
                name=config,
                split="train"
            )

            ds = ds.shuffle(seed=42)
            ds = ds.select(range(min(limit, len(ds))))

            ds = ds.rename_columns({
                "english": "english_text",
                "non_english": "source_text"
            })

            save_dataset(ds, output)
            print(f"{language}: {len(ds)} pairs downloaded")

        except Exception as exc:
            print(f"{language} failed: {exc}")

    print("Malayalam: no verified English-parallel subset available.")


def download_jfleg() -> None:
    print("\n=== 3. JFLEG ===")
    output = DATA_DIR / "jfleg"
    if output.exists():
        print(f"Already downloaded, skipping: {output}")
        return
    try:
        ds = load_dataset("jhu-clsp/jfleg")
        save_dataset(ds, output)
        if isinstance(ds, DatasetDict):
            print("Saved splits:", {name: len(split) for name, split in ds.items()})
    except Exception as exc:
        print(f"JFLEG download failed: {exc}")
        print("Dataset page: https://huggingface.co/datasets/jhu-clsp/jfleg")


def filter_commonvoice(
    tsv_path: str | None,
    audio_dir: str | None,
    limit: int,
) -> None:
    print("\n=== 4. COMMON VOICE (LOCAL FILES) ===")
    if not tsv_path:
        print(
            "Skipped. Download and extract the English Common Voice release "
            "from https://commonvoice.mozilla.org/en/datasets, then rerun with "
            "--commonvoice-tsv pointing to its train.tsv (or another split TSV)."
        )
        return

    source = Path(tsv_path).expanduser()
    if not source.is_file():
        print(f"TSV file not found: {source}")
        return

    output = DATA_DIR / "commonvoice_english_accent_subset"
    output.mkdir(parents=True, exist_ok=True)
    out_tsv = output / "accent_metadata_subset.tsv"

    kept = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "accents" not in reader.fieldnames:
            print(
                "This TSV has no 'accents' column. Do not assume another "
                "column is an accent label; inspect the release metadata."
            )
            return

        for row in reader:
            if (row.get("accents") or "").strip():
                kept.append(row)

    random.Random(SEED).shuffle(kept)
    kept = kept[:limit]

    if not kept:
        print("No rows with non-empty accent metadata were found.")
        return

    with out_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=kept[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(kept)

    # Store a small manifest; audio files remain in the extracted Common Voice
    # clips folder to avoid copying potentially large audio files.
    manifest = {
        "source_tsv": str(source),
        "audio_directory": str(Path(audio_dir).expanduser()) if audio_dir else None,
        "rows_kept": len(kept),
        "accent_values": sorted({
            value.strip()
            for row in kept
            for value in (row.get("accents") or "").split(",")
            if value.strip()
        }),
        "note": "Accent metadata is self-reported; validate labels before training.",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {len(kept)} rows to: {out_tsv}")
    print("Audio is not copied; use the original Common Voice clips directory.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download project datasets.")
    parser.add_argument(
        "--only",
        choices=["all", "fleurs", "tatoeba", "jfleg", "commonvoice"],
        default="all",
        help="Run one dataset stage or all stages (default: all).",
    )
    parser.add_argument("--fleurs-limit", type=int, default=150)
    parser.add_argument("--tatoeba-limit", type=int, default=750)
    parser.add_argument("--commonvoice-limit", type=int, default=500)
    parser.add_argument("--commonvoice-tsv", default=None)
    parser.add_argument("--commonvoice-audio-dir", default=None)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "fleurs"):
        download_fleurs(args.fleurs_limit)
    if args.only in ("all", "tatoeba"):
        download_tatoeba(args.tatoeba_limit)
    if args.only in ("all", "jfleg"):
        download_jfleg()
    if args.only in ("all", "commonvoice"):
        filter_commonvoice(
            args.commonvoice_tsv,
            args.commonvoice_audio_dir,
            args.commonvoice_limit,
        )

    print("\nDataset stage finished. Check data/raw/ for successful downloads.")


if __name__ == "__main__":
    main()
