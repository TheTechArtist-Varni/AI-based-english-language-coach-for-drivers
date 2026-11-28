
import os
import re
import whisper
import pandas as pd
import numpy as np

from datasets import load_from_disk, Audio
from jiwer import wer, cer

# --------------------------------
# CONFIGURATION
# --------------------------------

DATASET_PATH = "data/raw/fleurs"

LANGUAGES = {
    "Hindi": "hi",
    "Malayalam": "ml",
    "Urdu": "ur",
    "Arabic": "ar"
}

MODEL_NAME = "base"

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------
# LOAD WHISPER
# --------------------------------

print("Loading Whisper model:", MODEL_NAME)

model = whisper.load_model(MODEL_NAME)

print("Whisper model loaded!")

# --------------------------------
# TEXT NORMALIZATION
# --------------------------------

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# --------------------------------
# TEST EACH LANGUAGE
# --------------------------------

all_results = []

for language, whisper_code in LANGUAGES.items():

    print("\n" + "=" * 50)
    print("Testing:", language)
    print("=" * 50)

    folder = os.path.join(
        DATASET_PATH,
        language.lower()
    )

    if not os.path.exists(folder):
        print("Dataset folder not found:", folder)
        continue

    dataset = load_from_disk(folder)

    # Ensure audio is decoded at 16 kHz
    dataset = dataset.cast_column(
        "audio",
        Audio(sampling_rate=16000)
    )

    language_results = []

    for index, sample in enumerate(dataset):

        try:
            audio_data = sample["audio"]

            audio_array = np.asarray(
                audio_data["array"],
                dtype=np.float32
            )

            reference = sample["transcription"]

            # Whisper transcription
            prediction = model.transcribe(
                audio_array,
                language=whisper_code,
                fp16=False,
                verbose=False
            )

            predicted_text = prediction["text"]

            # Normalize both texts
            reference_clean = normalize_text(reference)
            predicted_clean = normalize_text(predicted_text)

            # Calculate metrics
            sample_wer = wer(
                reference_clean,
                predicted_clean
            )

            sample_cer = cer(
                reference_clean,
                predicted_clean
            )

            result = {
                "Language": language,
                "Sample": index + 1,
                "Reference": reference,
                "Prediction": predicted_text,
                "WER": sample_wer,
                "CER": sample_cer
            }

            language_results.append(result)
            all_results.append(result)

            print(
                f"{language} | "
                f"{index + 1}/{len(dataset)} | "
                f"WER: {sample_wer:.4f} | "
                f"CER: {sample_cer:.4f}"
            )

        except Exception as error:
            print(
                f"Error processing {language} "
                f"sample {index + 1}: {error}"
            )

    # Language summary
    if language_results:

        df_language = pd.DataFrame(language_results)

        print("\n", language, "SUMMARY")
        print("Successful samples:", len(df_language))
        print("Average WER:", df_language["WER"].mean())
        print("Average CER:", df_language["CER"].mean())

# --------------------------------
# SAVE RESULTS
# --------------------------------

if all_results:

    df = pd.DataFrame(all_results)

    output_file = os.path.join(
        OUTPUT_DIR,
        "whisper_fleurs_results.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    summary = (
        df.groupby("Language")
        .agg(
            Samples=("Sample", "count"),
            Average_WER=("WER", "mean"),
            Average_CER=("CER", "mean")
        )
        .reset_index()
    )

    summary_file = os.path.join(
        OUTPUT_DIR,
        "whisper_fleurs_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    print("\n" + "=" * 50)
    print("FINAL WHISPER RESULTS")
    print("=" * 50)

    print(summary.to_string(index=False))

    print("\nResults saved in:", OUTPUT_DIR)

else:
    print("No successful transcriptions. Check the dataset files.")
