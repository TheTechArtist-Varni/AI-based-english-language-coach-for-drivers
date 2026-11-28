# Multilingual GenAI Driver English Coach

Starter implementation for macOS / Apple Silicon.
URL: https://ai-based-english-language-coach-for-drivers-hoi5kcmqqcsu2tmqja.streamlit.app/


## What works in this MVP
- Record voice in Hindi, Malayalam, Urdu or Arabic.
- Transcribe with Whisper.
- Translate the transcript to English with NLLB-200.
- Generate practical English coaching with Llama 3.2 through Ollama.
- Run text-based driver/passenger roleplay.
- Save session history in SQLite and view it in Streamlit.

## Important research notes
- This is an MVP, not a validated language assessment tool.
- JFLEG, FLEURS and Tatoeba are for model evaluation / research experiments; this app does not automatically fine-tune models on them.
- The CVAE file is a model scaffold, not a trained accent classifier. Verify accent labels in the exact Common Voice release before training.
- NLLB-200 distilled 600M is licensed CC-BY-NC 4.0; check whether that non-commercial license fits your intended use.
- Do not interpret accent as language proficiency or use accent predictions to rank drivers.

## 1. Create environment
Use Python 3.11 or 3.12 for the first setup rather than Python 3.13, because audio / ML package compatibility can vary.

```bash
cd driver_english_coach
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `python3.11` is not installed, install it or use Python 3.12.

## 2. Install FFmpeg
```bash
brew install ffmpeg
```

## 3. Install and start Ollama
Install Ollama from https://ollama.com/download, open the app, then run:
```bash
ollama pull llama3.2:1b
ollama run llama3.2:1b
```
Wait for the model prompt, type `hello`, then exit with `/bye`.
Keep Ollama running in the background when using the app.

## 4. Test the imports and Ollama
```bash
python -c "import whisper, torch, transformers, streamlit, ollama; print('Python imports OK')"
ollama list
```

## 5. Launch the application
From the project root, with the virtual environment active:
```bash
streamlit run app.py
```
Open the local URL Streamlit prints.

## 6. First test order
1. Test one short Hindi recording.
2. Test Malayalam, Urdu and Arabic recordings.
3. Compare translated English against a human-checked reference.
4. Test coaching with a short typed example in the Practice tab.
5. Complete multiple practice sessions and inspect Progress.

## 7. Download datasets only after the MVP works
Keep the datasets separate and download only selected language subsets:
- FLEURS: https://huggingface.co/datasets/google/fleurs
- Common Voice: https://commonvoice.mozilla.org/en/datasets
- Tatoeba: https://tatoeba.org/en/downloads
- JFLEG: https://huggingface.co/datasets/jhu-clsp/jfleg

Do not put full datasets in Git. Store them under `data/raw/` and keep that folder out of version control.

## 8. Research implementation order
A. Evaluate Whisper on a small FLEURS test subset (WER/CER).
B. Evaluate NLLB translations on Tatoeba (sacreBLEU / chrF; human review too).
C. Evaluate grammar correction on JFLEG (GLEU; human review).
D. Inspect Common Voice metadata for accent labels. If reliable labels exist, extract log-Mel features and train the CVAE. Otherwise choose a dataset with documented accent labels before claiming accent classification.
E. Add a dedicated pronunciation assessment model only after collecting suitable reference speech and defining a fair metric.

## Troubleshooting
- If Whisper cannot find FFmpeg: `brew install ffmpeg`.
- If Ollama connection fails: open the Ollama app and check `ollama list`.
- First model downloads may take time and require internet.
- NLLB-200 downloads several GB of model files; run it only after the basic Ollama test.
- If installation fails on Python 3.13, create a clean Python 3.11/3.12 environment.
