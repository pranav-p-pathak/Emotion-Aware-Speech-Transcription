# 🎙️ Emotion-Aware Speech Transcription

A dual-model system combining **Automatic Speech Recognition (ASR)** and **Speech Emotion Recognition (SER)** for generating emotion-aware speech transcriptions, highly optimized for **Indian accents**.

[Image of a flow diagram showing the steps: Audio Input -> Split into two paths (Path 1: ASR Model -> Transcription Text; Path 2: Emotion Model -> Emotion Label & Confidence) -> Final Merged Output (Text + Emotion + Confidence)]

---

## ⭐ Overview

This project provides an end-to-end solution for transcribing spoken audio while simultaneously identifying the speaker's emotional state. Its key strength is the use of models specifically tuned for the nuances of **Indian English and accents**.

### Integration Highlights

✅ **ASR Model:** `ai4bharat/indic-seamless` (Indian-accent optimized ASR)
✅ **Emotion Model:** Fine-tuned `Dpngtm/wav2vec2-emotion-recognition` on an Indian-accent speech-emotion dataset.

### Generated Output

* **Accurate Transcription** of the spoken text.
* **Emotion Labels** (e.g., *anger, happy, sad, neutral*) with confidence scores per audio segment.

### Deployment & Integration

* **Ready-to-deploy API** built with **FastAPI**.
* Designed for seamless integration with a **React web application** (front-end not included).

---

## 📦 Features

* 🇮🇳 **Indian-Accent Optimized** speech recognition.
* 🧠 **Emotion Classification** (e.g., anger, happy, sad, neutral, fear, disgust, surprise).
* ➡️ **End-to-end inference pipeline** for real-time results.
* ⚙️ **Full training pipeline** for fine-tuning the Emotion Model.
* 🧹 **Dataset preprocessing scripts** included.
* 🗂 **Clean project structure** and **GPU-friendly training**.

---

## 📂 Project Structure

```bash
Emotion-Aware-Speech-Transcription/
│
├── app.py                # FastAPI application entry point
├── inference.py          # Script for command-line inference
├── ravdess_preprocess.py # Script for initial dataset processing
├── split_dataset.py      # Script to split the dataset into train/val/test
│
├── data/
│   └── processed/
│       └── indian_16khz_split/  # Place your processed audio and CSV files here
│            ├── train/
│            ├── val/
│            └── test/
│
├── wav2vec2_emotion_model/      ← **PLACE EMOTION MODEL FILES HERE**
│
├── asr_model/                   ← **PLACE ASR MODEL FILES HERE**
│
├── results/                     ← Training outputs
├── logs/                        ← Training logs
│
└── README.md

🗂 Dataset Format
To train the Emotion Model, your dataset must be organized under the data/processed/ directory.

Directory Structure
data/
└── processed/
    └── indian_16khz_split/
        ├── train/
        │    ├── indian_train_clean.csv
        │    └── audio.wav (your audio files)
        ├── val/
        │    ├── indian_val_clean.csv
        │    └── audio.wav (your audio files)
        └── test/
             ├── indian_test_clean.csv
             └── audio.wav (your audio files)
wav2vec2_emotion_model/
│
├── config.json
├── preprocessor_config.json
├── tokenizer_config.json
├── vocab.json
├── special_tokens_map.json
└── model.safetensors


---

# ✅ 2. ASR Model (Speech-to-Text)

| Detail        | Value |
|---------------|-------|
| **Model** | `ai4bharat/indic-seamless` |
| **Optimization** | Optimized for Indian languages & Indian accents |
| **Download Link** | https://huggingface.co/ai4bharat/indic-seamless |

### 📌 Place files here:


asr_model/
│
├── config.json
├── preprocessor_config.json
├── tokenizer.json
├── model.safetensors
└── vocab.json (if included)


---

# 🗂 Dataset Format

To train the Emotion Model, your dataset must be organized under the `data/processed/` directory as follows:

data/
└── processed/
└── indian_16khz_split/
├── train/
│ ├── indian_train_clean.csv
│ └── *.wav
├── val/
│ ├── indian_val_clean.csv
│ └── *.wav
└── test/
├── indian_test_clean.csv
└── *.wav


### Required CSV Columns

| Column     | Description |
|------------|-------------|
| **file_path** | Path to the WAV audio file |
| **emotion**   | Emotion label for classification |

---

