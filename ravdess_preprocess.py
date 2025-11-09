import os
import librosa
import soundfile as sf
import pandas as pd

# RAVDESS emotion code map
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

def parse_emotion_from_filename(filename: str) -> str:
    try:
        emotion_code = filename.split('-')[2]
        return EMOTION_MAP.get(emotion_code, 'unknown')
    except Exception:
        return 'unknown'

def preprocess_ravdess(input_root: str, output_root: str, metadata_path: str, target_sr=16000):
    os.makedirs(output_root, exist_ok=True)
    metadata = []

    # Traverse all Actor folders
    for actor_folder in os.listdir(input_root):
        actor_path = os.path.join(input_root, actor_folder)
        if not os.path.isdir(actor_path):
            continue

        for filename in os.listdir(actor_path):
            if not filename.endswith('.wav'):
                continue

            input_file = os.path.join(actor_path, filename)
            emotion = parse_emotion_from_filename(filename)
            output_file = os.path.join(output_root, filename)

            try:
                # Load and convert audio
                y, sr = librosa.load(input_file, sr=None, mono=True)
                y_resampled = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
                sf.write(output_file, y_resampled, target_sr)

                # Add to metadata
                metadata.append({
                    'file_path': output_file,
                    'emotion': emotion
                })
            except Exception as e:
                print(f"Failed to process {filename}: {e}")

    # Save metadata CSV
    df = pd.DataFrame(metadata)
    df.to_csv(metadata_path, index=False)
    print(f"Metadata saved to {metadata_path}")
    print(f"Processed {len(df)} audio files.")

# Main entry point
if __name__ == "__main__":
    preprocess_ravdess(
        input_root="data/raw/ravdess",
        output_root="data/processed/ravdess",
        metadata_path="data/metadata/ravdess_metadata.csv"
    )
