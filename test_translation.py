
import os
import torch
import pandas as pd

from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sacrebleu import corpus_bleu, corpus_chrf

# -----------------------------
# CONFIGURATION
# -----------------------------

MODEL_NAME = "facebook/nllb-200-distilled-600M"

LANGUAGES = {
    "Hindi": ("hin_Deva", "hindi"),
    "Urdu": ("urd_Arab", "urdu"),
    "Arabic": ("arb_Arab", "arabic"),
}

SAMPLES_PER_LANGUAGE = 50
BATCH_SIZE = 4

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = "mps" if torch.backends.mps.is_available() else "cpu"

print("Using device:", device)
print("Loading NLLB model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

english_id = tokenizer.convert_tokens_to_ids("eng_Latn")

all_results = []

# -----------------------------
# TRANSLATION TEST
# -----------------------------

for language, (source_code, folder) in LANGUAGES.items():

    print(f"\nTesting {language}...")

    path = f"data/raw/tatoeba/{folder}"

    if not os.path.exists(path):
        print("Dataset not found:", path)
        continue

    dataset = load_from_disk(path)
    dataset = dataset.select(
        range(min(SAMPLES_PER_LANGUAGE, len(dataset)))
    )

    tokenizer.src_lang = source_code

    references = []
    predictions = []

    for start in range(0, len(dataset), BATCH_SIZE):

        batch = dataset[start:start + BATCH_SIZE]

        source_texts = batch["source_text"]
        reference_texts = batch["english_text"]

        inputs = tokenizer(
            source_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=english_id,
                max_length=128,
                num_beams=2
            )

        translated = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True
        )

        for source, reference, prediction in zip(
            source_texts, reference_texts, translated
        ):
            references.append(reference)
            predictions.append(prediction)

            all_results.append({
                "Language": language,
                "Source": source,
                "Reference English": reference,
                "Predicted English": prediction
            })

        print(
            f"Processed {min(start + BATCH_SIZE, len(dataset))}"
            f"/{len(dataset)}"
        )

    bleu = corpus_bleu(predictions, [references]).score
    chrf = corpus_chrf(predictions, [references]).score

    print(f"{language} BLEU: {bleu:.2f}")
    print(f"{language} chrF: {chrf:.2f}")

    # Save language metrics
    pd.DataFrame([{
        "Language": language,
        "Samples": len(predictions),
        "BLEU": bleu,
        "chrF": chrf
    }]).to_csv(
        f"{OUTPUT_DIR}/translation_{folder}_summary.csv",
        index=False
    )

# -----------------------------
# SAVE ALL TRANSLATIONS
# -----------------------------

if all_results:

    pd.DataFrame(all_results).to_csv(
        f"{OUTPUT_DIR}/nllb_translation_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nTranslation evaluation complete!")
    print("Results saved in:", OUTPUT_DIR)

else:
    print("No translations were evaluated.")
