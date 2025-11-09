import os
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
import soundfile as sf
import numpy as np
from sklearn.metrics import accuracy_score

# Base path to your processed data
base_path = r"E:\emo transcirbe\data\processed\indian_16khz_split"

# Load CSV metadata for a split
def load_split(split):
    metadata_filename = f"indian_{split}_clean.csv"
    metadata_path = os.path.join(base_path, split, metadata_filename)
    df = pd.read_csv(metadata_path)
    df["split"] = split
    return df

# Load all splits
splits = ["train", "val", "test"]
dataset_dict = {split: load_split(split) for split in splits}

# Detect all emotions
all_emotions = sorted(list(set().union(*[set(dataset_dict[split]["emotion"].unique()) for split in splits])))
label2id = {label: i for i, label in enumerate(all_emotions)}
id2label = {i: label for i, label in enumerate(all_emotions)}
print("Detected emotions:", all_emotions)

# Load processor
processor = Wav2Vec2Processor.from_pretrained("Dpngtm/wav2vec2-emotion-recognition")

# Updated processing function
def speech_file_to_array_fn(batch):
    speech, sr = sf.read(batch["file_path"])
    
    # Process audio with return_attention_mask=True
    inputs = processor(
        speech,
        sampling_rate=sr,
        padding="max_length",
        max_length=16000 * 6,  # 6 seconds
        truncation=True,
        return_tensors="pt",
        return_attention_mask=True  # Explicitly request attention mask
    )
    
    batch["input_values"] = inputs["input_values"][0]
    batch["attention_mask"] = inputs["attention_mask"][0]
    batch["label"] = label2id[batch["emotion"]]
    return batch

# Create datasets
hf_datasets = {}
for split in splits:
    hf_datasets[split] = Dataset.from_pandas(dataset_dict[split])
    hf_datasets[split] = hf_datasets[split].map(speech_file_to_array_fn)

# Model loading
model = Wav2Vec2ForSequenceClassification.from_pretrained(
    "Dpngtm/wav2vec2-emotion-recognition",
    num_labels=len(all_emotions),
    label2id=label2id,
    id2label=id2label
)

# Data collator
# Data collator with correct parameter name
data_collator = DataCollatorWithPadding(
    tokenizer=processor,  # Key change: using 'tokenizer' parameter
    padding="longest",
    max_length=16000 * 6,
    pad_to_multiple_of=None
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    save_strategy="epoch",
    eval_strategy="epoch",
    logging_dir="./logs",
    logging_steps=10,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    gradient_accumulation_steps=2
)

# Metrics
def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=hf_datasets["train"],
    eval_dataset=hf_datasets["val"],
    compute_metrics=compute_metrics,
    data_collator=data_collator
)

# Verify batch shapes
try:
    sample = next(iter(trainer.get_train_dataloader()))
    print(f"Sample batch shapes - Input: {sample['input_values'].shape}, Mask: {sample['attention_mask'].shape}")
except Exception as e:
    print(f"Error during sample verification: {str(e)}")
    exit()

# Start training
try:
    trainer.train()
except Exception as e:
    print(f"Training error: {str(e)}")
    exit()

# Save model
save_directory = "./wav2vec2_emotion_model"
model.save_pretrained(save_directory)
processor.save_pretrained(save_directory)
print(f"Model saved to {save_directory}")