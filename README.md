# Fine-Tune Whisper Small for Hindi (Fleurs)

## Overview
This project fine-tunes the multilingual `openai/whisper-small` checkpoint on the Hindi (`hi_in`) split of the Google Fleurs speech corpus. The goal is to build a robust automatic speech recognition (ASR) model for Hindi with a lightweight training pipeline that can run on a single modern GPU.

## Dataset
- **Source:** `google/fleurs`, config `hi_in`
- **Splits:** `train+validation` for training, `test` for evaluation
- **Audio:** Resampled to 16 kHz on the fly via `datasets.Audio`
- **Fields used:** `audio`, `sentence` (all other metadata dropped)

## Model and Processing
- **Base model:** `openai/whisper-small` (encoder-decoder Transformer)
- **Feature extraction:** `WhisperFeatureExtractor` → 30s log-Mel spectrograms
- **Tokenization:** `WhisperTokenizer` with `language="Hindi"`, `task="transcribe"`
- **Processor:** `WhisperProcessor` wraps extractor + tokenizer
- **Generation config:** `language="hindi"`, `task="transcribe"`, `forced_decoder_ids=None`

## Training Setup
- **Script/Notebook:** `Copy_of_fine_tune_whisper.ipynb`
- **Trainer:** Hugging Face `Seq2SeqTrainer`
- **Key args:**  
  - `per_device_train_batch_size=16` (adjust down if GPU RAM < 16 GB)  
  - `per_device_eval_batch_size=8`  
  - `learning_rate=1e-5`, `warmup_steps=500`, `max_steps=4000`  
  - `gradient_checkpointing=True` (with `use_reentrant=False`), `fp16=True`  
  - `predict_with_generate=True`, `generation_max_length=225`  
  - `save_steps=1000`, `eval_steps=1000`, `logging_steps=25`  
  - `metric_for_best_model="wer"`, `greater_is_better=False`  
- **Data collator:** Custom padding for spectrograms and labels, masks padding with `-100`
- **Metric:** Word Error Rate (WER) from `evaluate`
- **Checkpoints/Hub:** Configured to push to the Hugging Face Hub (replace any tokens with env vars)

## Expected Results (indicative)
- On similar low-resource Hindi setups with `whisper-small`, WER in the low-30% range is typical after ~4k steps on a single 16–24 GB GPU. Actual results depend on compute, batch size, and audio quality. Please update this section with your measured WER after running evaluation.

## Repo Structure
- `ASR.ipynb` — end-to-end notebook: data loading, preprocessing, model setup, training, evaluation, and Gradio demo.

## Quickstart
1) Install dependencies (Python 3.10+ recommended):
```
pip install --upgrade pip
pip install transformers accelerate evaluate jiwer tensorboard gradio datasets==3.6.0 soundfile
```
2) Authenticate to Hugging Face (if pushing to Hub):
```
huggingface-cli login
```
3) Open and run the notebook:
   - Confirm GPU availability (`nvidia-smi`).
   - Execute cells to load Fleurs Hindi, preprocess, and map features.
   - Launch training: `trainer.train()`.
4) Evaluate:
```
trainer.evaluate()
```
5) (Optional) Push artifacts:
```
trainer.push_to_hub(**kwargs)
processor.push_to_hub(repo_id, commit_message="Add processor")
```

## Inference Demo
After training (and pushing to Hub or saving locally), create a Gradio demo:
```
from transformers import pipeline
import gradio as gr

asr = pipeline(model="your-username/whisper-small-hindi")  # or local path

def transcribe(audio_path):
    return asr(audio_path)["text"]

gr.Interface(
    fn=transcribe,
    inputs=gr.Audio(source="microphone", type="filepath"),
    outputs="text",
    title="Whisper Small Hindi",
    description="Realtime Hindi ASR using fine-tuned whisper-small."
).launch()
```

## Practical Notes
- Reduce `per_device_train_batch_size` and increase `gradient_accumulation_steps` if you hit GPU OOM.
- Keep `model.config.use_cache=False` during training when using gradient checkpointing.
- Use environment variables for secrets (HF tokens); remove any hard-coded tokens before sharing.
- Monitor training with TensorBoard (`tensorboard --logdir runs` or the specified output dir).

## References
- Whisper paper and model card: https://huggingface.co/openai/whisper-small
- Fleurs dataset: https://huggingface.co/datasets/google/fleurs
- Transformers speech examples: https://github.com/huggingface/transformers/tree/main/examples/pytorch/speech-recognition

