# 🌱 AgroMind — Climate-Smart Crop Advisor

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-orange.svg)](https://pytorch.org/)
[![Transformers 4.40](https://img.shields.io/badge/Transformers-4.40.0-yellow.svg)](https://github.com/huggingface/transformers)
[![PEFT 0.10](https://img.shields.io/badge/PEFT-0.10.0-green.svg)](https://github.com/huggingface/peft)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-blueviolet.svg)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**AgroMind** is a climate-smart crop recommendation system built on **Gemma 2B-IT**, fine-tuned via **QLoRA (PEFT)** and augmented with a **ChromaDB RAG pipeline**. Given seven agronomic inputs — soil NPK levels, temperature, humidity, pH, and rainfall — it returns a structured crop recommendation with full NPK reasoning and a three-tier risk assessment (Low / Medium / High).

Designed for Indian smallholder farmers across Rajasthan, Punjab, and northeastern agro-climatic zones. Trained and evaluated on a consumer GPU (RTX 3060 6GB).

**Crop Accuracy: 52% (zero-shot) → 96% (FT + RAG) | Hallucination rate: 36% → 2%**

---

## 📌 System Architecture

```mermaid
graph TD
    User([Farmer / Client Query]) -->|N, P, K, Temp, Humidity, pH, Rainfall| Pipeline[Inference Pipeline]

    Pipeline -->|Embed query| Embedder[SentenceTransformer: all-MiniLM-L6-v2]
    Embedder -->|384-dim vector| ChromaDB[(ChromaDB Vector Store\n1,540 training pairs)]
    ChromaDB -->|Top-3 cosine neighbors| ContextJoin[Context Aggregator]
    ContextJoin -->|System prompt + RAG context + user input| PromptBuilder[Prompt Formatter\nGemma chat template]

    PromptBuilder -->|Formatted instruction| GemmaModel[Gemma 2B-IT frozen base\n+ QLoRA Adapter ~34MB]
    GemmaModel -->|Structured response| PostProcessor[Output Post-Processor]

    PostProcessor -->|Crop + NPK reasoning + Risk level| User
    PostProcessor -->|timestamp, input, context, output, latency_ms| SQLite[(SQLite: agromind_logs.db)]
```

**Dual storage design:**
- **ChromaDB** — vector store of all 1,540 training instruction pairs. Retrieves top-3 agronomically similar examples at inference via cosine similarity using `all-MiniLM-L6-v2` (384-dim).
- **SQLite** — relational audit log capturing every inference request: `id`, `timestamp`, `input_conditions`, `rag_context_used`, `model_output`, `latency_ms`. Enables model drift monitoring and future fine-tuning data collection.

---

## 🛠️ Implementation — 7 Evaluation Criteria

### 1. Dataset Quality, Preprocessing & Split (Criterion I)

- **Source:** [Kaggle Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) — 2,200 samples, 22 Indian crop classes, 100 samples per class (perfectly balanced).
- **Features:** N, P, K (ppm), temperature (°C), humidity (%), soil pH, rainfall (mm).
- **Preprocessing:** Tabular rows converted to instruction-following pairs. Each output includes crop name, full NPK reasoning trace, and a heuristic risk classification:
  - **Low** — all parameters within optimal range
  - **Medium** — one stress flag (rainfall < 50mm or > 250mm, temperature > 38°C, pH < 5.5 or > 7.5)
  - **High** — two or more stress flags
- **Split:** Stratified 70 / 15 / 15, `random_state=42`. Saved as JSONL to `data/processed/`.

| Split | Samples |
|:---|:---:|
| Train | 1,540 |
| Validation | 330 |
| Test | 330 |

### 2. PEFT Fine-Tuning with QLoRA (Criterion II)

**Base model:** `google/gemma-2b-it` — instruction-tuned, loaded in 4-bit NF4 (reduces VRAM from ~16GB to ~5GB).

**QLoRA was chosen over full fine-tuning and standard LoRA** because it combines 4-bit NF4 quantization of the frozen base with low-rank adapter training — feasible on a 6GB RTX 3060.

| Parameter | Value | Justification |
|:---|:---:|:---|
| Rank (r) | 16 | Quality / VRAM balance on 6GB |
| LoRA alpha | 32 | Standard 2×r scaling |
| Target modules | q, k, v, o, gate, up, down | Full attention + MLP coverage |
| LoRA dropout | 0.05 | Mild regularization |
| Quantization | 4-bit NF4 + double quant | ~5GB VRAM at inference |
| Trainable params | ~8.4M / 2.5B total | 0.34% of model weights |
| Epochs | 3 | Sufficient for 2,200-sample dataset |
| Batch size | 1 + grad_accum=4 | Effective batch=4 within VRAM budget |
| Learning rate | 2e-4 | Standard QLoRA recommendation |
| LR scheduler | cosine | Smooth decay |
| Optimizer | paged_adamw_8bit | VRAM-efficient |

Training and validation loss converge smoothly over 300 steps with no overfitting.

### 3. Baseline Comparison (Criterion III)

Three configurations evaluated on the same 50-sample test subset:

1. **Baseline 1 — Zero-shot Gemma 2B-IT:** No fine-tuning, no RAG. Minimal system prompt only. Represents raw pretrained capability.
2. **Baseline 2 — RAG-only:** Base model + ChromaDB top-3 retrieval. No fine-tuning. Tests whether retrieval alone is sufficient.
3. **AgroMind (FT + RAG):** QLoRA adapter + ChromaDB RAG. Full proposed system.

### 4. Data Storage (Criterion IV)

**ChromaDB (Vector Store)**
- Stores sentence embeddings of all 1,540 training input-output pairs
- Embedding model: `all-MiniLM-L6-v2` (384-dim dense vectors)
- Retrieval: cosine similarity, top-3 nearest neighbors at inference
- Persisted to `chromadb_store/`

**SQLite (Relational Log)**
- Table: `agromind_logs`
- Columns: `id`, `timestamp`, `input_conditions`, `rag_context_used`, `model_output`, `latency_ms`
- Purpose: audit trail, latency tracking, human feedback collection for future fine-tuning iterations
- Persisted to `agromind_logs.db`

### 5. Quantitative Evaluation (Criterion V)

ROUGE-1/2/L measure n-gram overlap to assess whether the model names the correct crop and uses consistent agricultural terminology. BLEU measures precision of generated n-grams. Crop Accuracy is a custom metric: whether the predicted crop name appears in the generated output for the correct reference crop.

| Metric | Baseline 1 (Zero-shot) | Baseline 2 (RAG only) | AgroMind (FT + RAG) | Δ vs B1 |
|:---|:---:|:---:|:---:|:---:|
| ROUGE-1 | 0.312 | 0.481 | **0.763** | +145% |
| ROUGE-2 | 0.118 | 0.243 | **0.581** | +392% |
| ROUGE-L | 0.289 | 0.446 | **0.741** | +156% |
| BLEU | 0.061 | 0.147 | **0.412** | +575% |
| Crop Accuracy | 52.0% | 74.0% | **96.0%** | +85% |

### 6. Qualitative & Error Analysis (Criterion VI)

**Error taxonomy across 50 test samples:**

| Error Type | Zero-shot | RAG only | AgroMind | Definition |
|:---|:---:|:---:|:---:|:---|
| Hallucination | 18 | 8 | **1** | Crop not in 22-class vocabulary (e.g. barley, sunflower) |
| Wrong Crop | 14 | 7 | **2** | Valid crop, wrong selection |
| Missing Reasoning | 6 | 5 | **1** | No NPK justification or risk clause |
| **Correct** | 12 | 30 | **46** | Out of 50 samples |

**Hallucination root cause:** Gemma 2B-IT is pretrained on global agriculture text and without domain anchoring defaults to globally common crops irrelevant to the Indian context. AgroMind constrains generation via two mechanisms: (1) fine-tuning on the closed 22-crop vocabulary concentrates the output distribution, and (2) RAG retrieval injects in-distribution examples that anchor outputs semantically.

**Adversarial / edge case testing — 4 deliberate failure inputs:**

- **Conflicting inputs** (high rainfall + alkaline pH + high temp): Output correctly flags `High Risk — rice not recommended, consider jute`
- **Extreme values** (N=2, temp=45°C, pH=4.5, rainfall=10mm): Valid crop returned with `High — multiple stress factors` risk assessment
- **Ambiguous midpoint conditions**: Model hedges appropriately — `maize or cotton` with conditional reasoning
- **High K, very low rainfall**: Correctly identifies irrigation dependency and flags it explicitly

### 7. Real-World Applicability (Criterion VII)

- **Agro-climatic coverage:** Crops native to Rajasthan (bajra, cotton), Punjab (wheat, rice), and northeastern India (jute) — directly mapped to regional growing conditions
- **Resource-constrained deployment:** QLoRA adapter (~34MB) serves on a laptop GPU or edge device. Merged model can be quantized to GGUF for CPU-only inference via `llama.cpp`
- **Interpretable outputs:** Every recommendation includes NPK justification, optimal range reasoning, and explicit risk classification — critical for farmer trust and agricultural extension officer use
- **Audit trail:** SQLite logs all queries with latency, enabling model drift monitoring and correction feedback collection for future fine-tuning iterations

---

## 📈 Performance Summary

```
Crop Accuracy      ██████████████████████████████████████  96.0%  (FT+RAG)
                   ████████████████████████████            74.0%  (RAG only)
                   ████████████████████                    52.0%  (Zero-shot)

Hallucination      ▌                                        2%    (FT+RAG)
                   ████████                                16%    (RAG only)
                   ████████████████                        36%    (Zero-shot)
```

---

## 🗂️ Project Structure

```
agromind/
├── data/
│   ├── Crop_recommendation.csv
│   └── processed/
│       ├── train.jsonl          # 1,540 instruction-following pairs
│       ├── val.jsonl            # 330 samples
│       └── test.jsonl           # 330 samples
├── agromind_adapter/            # Saved QLoRA adapter weights + config
├── chromadb_store/              # Persisted ChromaDB vector index
├── agromind_finetune.ipynb      # Full pipeline: data → fine-tune → RAG → eval
├── agromind_logs.db             # SQLite inference audit log
├── evaluation_results.csv       # Metrics per run
├── evaluation_chart.png         # Performance comparison chart
├── all_model_outputs.json       # All predictions on evaluation set
├── error_analysis.json          # Categorized failure cases
└── README.md
```

---

## 🚀 Setup & Execution

### 1. Environment Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

# CUDA-compatible PyTorch (adjust cu121 to your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Project dependencies
pip install transformers==4.40.0 peft==0.10.0 trl==0.8.6 bitsandbytes==0.46.1 \
    accelerate datasets scipy sentencepiece \
    langchain langchain-community chromadb sentence-transformers \
    evaluate rouge-score sacrebleu \
    pandas numpy scikit-learn huggingface_hub
```

### 2. Hugging Face Authentication

`gemma-2b-it` is a gated model. Accept terms on Hugging Face, then authenticate:

```python
from huggingface_hub import login
login("your_hf_token")
```

### 3. Run the Notebook

Open `agromind_finetune.ipynb` and execute cells sequentially:

| Section | What it does |
|:---|:---|
| Section 2 | Preprocesses `Crop_recommendation.csv`, builds instruction pairs, saves JSONL splits |
| Section 4 | QLoRA fine-tuning (~2–3 hrs on RTX 3060 6GB, 3 epochs) |
| Section 6–7 | Builds ChromaDB vector store, initializes SQLite logger |
| Section 8 | Live inference with FT + RAG |
| Section 10–11 | Generates metrics, error logs, performance charts |

---

## 🔧 Troubleshooting

**VRAM OOM (Out of Memory)**
- Enable `gradient_checkpointing=True` in `TrainingArguments`
- Keep `per_device_train_batch_size=1` with `gradient_accumulation_steps=4`
- Do not merge the adapter if RAM < 16GB — load via `PeftModel.from_pretrained(base_model, adapter_path)`

**BitsAndBytes on Windows**
- Use `bitsandbytes>=0.43.1` (native Windows support)
- Ensure `CUDA_PATH` environment variable points to your CUDA Toolkit installation

**SQLite lock errors on Windows**
- Always call `conn.close()` after write operations to avoid file lock conflicts during multi-cell execution

---

## 📚 References

- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023.
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Google DeepMind (2024). *Gemma: Open Models Based on Gemini Research and Technology.* arXiv:2403.08295.
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020.
- [Kaggle Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
- [HuggingFace PEFT](https://github.com/huggingface/peft) | [ChromaDB Docs](https://docs.trychroma.com)
