🎙️ Emotion-Aware Speech Transcription

A dual-model system combining Automatic Speech Recognition (ASR) and Emotion Detection for emotion-aware speech transcription optimized for Indian accents.

⭐ Overview

This project integrates:

✅ ASR Model: ai4bharat/indic-seamless (Indian-accent optimized ASR)
✅ Emotion Model: Fine-tuned Dpngtm/wav2vec2-emotion-recognition on an Indian-accent speech-emotion dataset

Together, they generate:

✅ Accurate transcription

✅ Emotion labels & confidence per audio segment

✅ Ready to deploy API (FastAPI)

✅ Ready for React web app integration

📦 Features

✅ Indian-accent optimized speech recognition
✅ Emotion classification (anger, happy, sad, neutral, etc.)
✅ End-to-end inference pipeline
✅ Full training pipeline for emotion model
✅ Dataset preprocessing scripts included
✅ Clean project structure & GPU-friendly training

📂 Project Structure
Emotion-Aware-Speech-Transcription/
│
├── app.py
├── inference.py
├── ravdess_preprocess.py
├── split_dataset.py
│
├── data/
│   └── processed/
│       └── indian_16khz_split/
│            ├── train/
│            ├── val/
│            └── test/
│
├── wav2vec2_emotion_model/      ← PLACE EMOTION MODEL HERE
│
├── asr_model/                   ← PLACE ASR MODEL HERE
│
├── results/                     ← Training outputs (ignored in Git)
├── logs/                        ← Training logs
│
└── README.md

📥 Required Models

This project uses two models:

✅ 1. Emotion Recognition Model

Base Model: Dpngtm/wav2vec2-emotion-recognition
Fine-tuned further on an Indian accent emotional dataset.

🔗 Download:

https://huggingface.co/Dpngtm/wav2vec2-emotion-recognition

📌 Place files here:
wav2vec2_emotion_model/
│
├── config.json
├── preprocessor_config.json
├── tokenizer_config.json
├── vocab.json
├── special_tokens_map.json
└── model.safetensors

✅ 2. ASR Model (Speech-to-Text)

Model: ai4bharat/indic-seamless
Optimized for Indian languages & Indian accents.

🔗 Download:

https://huggingface.co/ai4bharat/indic-seamless

📌 Place files here:
asr_model/
│
├── config.json
├── preprocessor_config.json
├── tokenizer.json
├── model.safetensors
└── vocab.json (if included)

🗂 Dataset Format

Dataset must follow:

data/
└── processed/
    └── indian_16khz_split/
        ├── train/
        │    ├── indian_train_clean.csv
        │    └── audio.wav
        ├── val/
        │    ├── indian_val_clean.csv
        │    └── audio.wav
        └── test/
             ├── indian_test_clean.csv
             └── audio.wav


Each CSV must contain:

column	description
file_path	path to audio file
emotion	emotion label
🔧 Installation
Clone the repo
git clone https://github.com/pranav-p-pathak/Emotion-Aware-Speech-Transcription.git
cd Emotion-Aware-Speech-Transcription

Create environment
python -m venv .venv
./.venv/Scripts/activate     # Windows
source .venv/bin/activate    # Linux/Mac

Install dependencies
pip install -r requirements.txt


If missing, install manually:

pip install torch datasets transformers soundfile pandas numpy scikit-learn fastapi uvicorn

🏋️ Training the Emotion Model

Your training script loads:

Wav2Vec2Processor

Fine-tuned Indian accent emotion dataset

Trainer + accuracy metric

To start training:

python train_emotion_model.py


After training, the model will be saved to:

./wav2vec2_emotion_model/

🎧 Inference (Transcription + Emotion)

Run:

python inference.py --file path/to/audio.wav


Example output:

{
  "transcription": "I am not feeling good about this.",
  "emotion": "Sad",
  "emotion_confidence": 0.91
}

🚀 API Usage (FastAPI)

Start the server:

uvicorn app:app --reload


Send an audio file to:

POST /predict


Response example:

{
  "text": "Hello, how are you?",
  "emotion": "Happy",
  "confidence": 0.87
}

🔧 Internals
✅ ASR

Uses:

ai4bharat/indic-seamless


This handles Indian-accent transcription.

✅ Emotion Model

Wav2Vec2 model:

Dpngtm/wav2vec2-emotion-recognition


Fine-tuned further on Indian-accent emotion dataset.

⚠️ Important: Git Ignore

These folders should never be pushed to GitHub:

data/
results/
models/
wav2vec2_emotion_model/
asr_model/
*.wav
*.pt
*.bin
*.onnx
*.safetensors

🧪 Example Workflow

1️⃣ User uploads audio
2️⃣ ASR transcribes speech via IndicSeamless
3️⃣ Wav2Vec2 emotion model classifies emotion
4️⃣ Output merged:

Text + Emotion + Confidence


✅ Useful for chat apps, call analysis, sentiment trackers, and more.

🤝 Contributing

Pull requests are welcome!

📄 License

MIT License (or specify another if you prefer)

If you want, I can also make you:

✅ A project banner
✅ A diagram explaining pipeline flow
✅ Usage examples in the README
✅ A requirements.txt for your repo
