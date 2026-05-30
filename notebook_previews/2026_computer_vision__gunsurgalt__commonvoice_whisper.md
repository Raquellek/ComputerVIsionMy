# 2026_computer_vision/gunsurgalt/commonvoice_whisper.ipynb

Source notebook: [`2026_computer_vision/gunsurgalt/commonvoice_whisper.ipynb`](../2026_computer_vision/gunsurgalt/commonvoice_whisper.ipynb)

# Fine-tune Whisper Medium on Mongolian Common Voice (Local Dataset)
Based on the original Wav2Vec2 lab notebook, adapted for **openai/whisper-medium** using your local CV corpus.

## 1. Check GPU

## Cell 3

```python
gpu_info = !nvidia-smi
gpu_info = '\n'.join(gpu_info)
if gpu_info.find('failed') >= 0:
    print('Not connected to a GPU')
else:
    print(gpu_info)
```

## Cell 4

```python
%%capture
!pip install datasets transformers[torch] accelerate jiwer librosa soundfile evaluate
```

## Cell 5

```python
import os
os.environ["HF_DATASETS_AUDIO_BACKEND"] = "soundfile"
```

## Cell 6

```python
from datasets import load_dataset

ds = load_dataset(
    "Ganaa0614/mongolian-commonvoice-stt-translated-full",
    
)
```

## Cell 7

```python
from datasets import Audio

ds = ds.cast_column("audio", Audio(sampling_rate=16000, decode=True))
```

## Cell 8

```python
print(ds["train"][0]["audio"])
```

## Cell 9

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration

model_name = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(model_name, language="mongolian", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_name)
```

## Cell 10

```python
ds["train"][0]
```

## Cell 11

```python
def prepare_dataset(batch):
    audio = batch["audio"]

    batch["input_features"] = processor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt"
    ).input_features[0]

    batch["labels"] = processor(text=batch["sentence"]).input_ids

    return batch

ds = ds.map(
    prepare_dataset,
    remove_columns=ds.column_names["train"]
)
```

## Cell 12

```python
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
```

## Cell 13

```python
import evaluate

metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}
```

## Cell 14

```python
model = WhisperForConditionalGeneration.from_pretrained(model_name)
model.proj_out.weight = model.model.decoder.embed_tokens.weight
```

## Cell 15

```python
checkpoint_path = "./whisper-small-mongolian/checkpoint-1500"

model = WhisperForConditionalGeneration.from_pretrained(checkpoint_path)
model.tie_weights()  # fixes the proj_out issue cleanly
```

## Cell 16

```python
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer

training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-mongolian",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    warmup_steps=500,
    max_steps=4000,
    gradient_checkpointing=True,
    fp16=True,
    eval_strategy="steps",
    eval_steps=1000,
    save_steps=1000,
    logging_steps=25,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    predict_with_generate=True,
    generation_max_length=225,
    push_to_hub=False,
    remove_unused_columns=False
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],  # or "test" if no validation split
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor
)

trainer.train(resume_from_checkpoint="whisper-small-mongolian\checkpoint-1500")
```

## Cell 17

```python
Step	Train Loss	Val Loss	WER
500	    2.05	    0.50	    55.9
1000	1.04	    0.30	    37.8
```

## Cell 18

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch

model_path = "whisper-small-mongolian\checkpoint-4000"

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained(model_path)

model.config.language = "mn"
model.config.task = "transcribe"

model.eval()
```

## Cell 19

```python
from datasets import load_dataset

ds = load_dataset("Ganaa0614/mongolian-commonvoice-stt-translated-full")

sample = ds["test"][100]

audio = sample["audio"]["array"]
sr = sample["audio"]["sampling_rate"]
ground_truth = sample["sentence"]

inputs = processor(audio, sampling_rate=sr, return_tensors="pt")

with torch.no_grad():
    pred_ids = model.generate(inputs["input_features"])

prediction = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]

print("GT:", ground_truth)
print("PR:", prediction)
```

## Cell 20

```python
from huggingface_hub import login

login("<HF_TOKEN>")
```

## Cell 21

```python
from huggingface_hub import upload_folder

upload_folder(
    folder_path="C:/Users/Dell/OneDrive/Desktop/deep_learning/whisper-small-mongolian",
    repo_id="tugsuuxzx/whisper-small",
    repo_type="model"
)
```

