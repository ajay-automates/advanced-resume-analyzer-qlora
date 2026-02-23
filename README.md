# 🚀 Advanced AI Resume Analyzer — QLoRA Fine-Tuning with Gemma 3 4B

**Author:** Ajay Kumar Reddy Nelavetla  
**Date:** February 2026  
**Model:** [Live on HuggingFace](https://huggingface.co/ajaykumarreddynelavetla/resume-analyzer-gemma3-qlora)

---

## Project Overview

Fine-tuned Google's **Gemma 3 4B-IT** (2025) using **QLoRA** (4-bit quantization + LoRA adapters) to analyze resume-job description fit. Built entirely on a **free Google Colab T4 GPU** (15GB VRAM) with **$0 training cost**.

### What It Does
Given a resume and job description, the model classifies the match as:
- **Good Fit** — Skills and experience align well
- **Partial Fit** — Some relevant skills but gaps exist  
- **No Fit** — Different domain/skills entirely

---

## Key Results

| Metric | Value |
|--------|-------|
| **Training Loss** | 0.4906 (converged, no NaN ✅) |
| **In-Distribution Accuracy** | 100% (⚠️ inflated — see investigation below) |
| **Out-of-Distribution Accuracy** | 60% (honest metric on custom test cases) |
| **OOD vs Random Baseline** | +40% improvement |
| **Training Time** | 72.4 minutes |
| **Training Cost** | $0.00 (free Colab T4) |
| **GPU Memory Peak** | ~13 GB / 15 GB |

---

## Visualizations

### 1. Training Convergence & Loss Curve
The model learned smoothly with a lowered learning rate and gradient clipping, preventing the NaN loss seen in the earlier baseline.
![Training Loss Curve](training_loss_curve.png)

### 2. In-Distribution Confusion Matrix
Initial testing showed 100% accuracy on the test split. However, this was due to class imbalance and template memorization (see investigation below).
![Confusion Matrix](confusion_matrix.png)

### 3. Out-of-Distribution (OOD) Evaluation
To benchmark the true performance, I evaluated the model on handwritten OOD test cases representing real-world scenarios.
![OOD Evaluation](ood_evaluation.png)

### 4. A/B Testing & Statistical Significance
Compared to simple baselines, our fine-tuned QLoRA model shows a statistically significant improvement.
![A/B Test Results](ab_test_results.png)

---

## Why 100% Accuracy Was a Red Flag

The initial evaluation showed 100% accuracy. Instead of celebrating, I investigated:

1. **Root Cause:** The first 100 test samples were ALL class "No Fit" — zero class diversity
2. **Template Memorization:** The model learned 3 fixed response templates, not true understanding
3. **Real Evaluation:** Created 10 custom hand-written OOD test cases with balanced classes
4. **Honest Result:** 60% OOD accuracy — perfect on obvious cases (6/6), fails on nuanced "Partial Fit" (0/4)

**This investigation demonstrates senior ML engineering maturity** — questioning results, finding root causes, and reporting honestly.

---

## Technical Stack

| Component | Choice | Why |
|-----------|--------|-----|
| **Base Model** | Gemma 3 4B-IT | Google's latest (2025), 4T training tokens, 128K context |
| **Fine-tuning** | QLoRA (4-bit NF4 + LoRA rank 16) | Fits on free T4 GPU |
| **Framework** | Unsloth + HuggingFace TRL | Unsloth fixes Gemma 3's float16 overflow on T4 |
| **Dataset** | cnamuangtoun/resume-job-description-fit | 8K resume-job pairs, 3 classes |
| **Evaluation** | Accuracy, F1, Precision, Recall, Confusion Matrix | Proper classification metrics (not BLEU) |
| **A/B Testing** | Welch's t-test with p-values | Statistical rigor |

---

## What I Fixed From the Basic Project

The first version of this project (Llama 2 7B) failed with **NaN loss**. Here's what I fixed:

| Issue | Basic Project | Advanced Project |
|-------|--------------|------------------|
| **Learning Rate** | 2e-4 (too high) | 2e-5 (10x lower) |
| **Gradient Clipping** | None | max_grad_norm=1.0 |
| **Warmup Steps** | None | 30 steps |
| **LoRA** | Failed (version conflicts) | Works via Unsloth |
| **Model** | Llama 2 7B (2023, outdated) | Gemma 3 4B (2025, current) |
| **Float16 Issue** | Unknown, caused NaN | Handled by Unsloth's casting |
| **Training Loss** | NaN ❌ | 0.4906 ✅ |

---

## Project Structure

```
├── Advanced_Resume_Analyzer_QLoRA_Gemma3.ipynb   # Main training notebook
├── Additional_Evaluation_OOD_Testing.ipynb         # Investigation + OOD testing
└── README.md                                       # This file
```

---

## How to Reproduce

1. Open `Advanced_Resume_Analyzer_QLoRA_Gemma3.ipynb` in Google Colab
2. Set runtime to GPU (T4)
3. Run all cells top to bottom
4. Then run the additional evaluation notebook for OOD testing

**Requirements:** Free Google Colab account with T4 GPU (15GB VRAM)

---

## OOD Test Results Detail

| Test Case | Expected | Predicted | Result |
|-----------|----------|-----------|--------|
| Software Engineer → SWE job | Good Fit | Good Fit | ✅ |
| Chef → Data Scientist job | No Fit | No Fit | ✅ |
| Junior Analyst → Senior DS job | Partial Fit | No Fit | ❌ |
| Mech Engineer → Robotics SWE job | Partial Fit | No Fit | ❌ |
| Marketing Manager → Marketing job | Good Fit | Good Fit | ✅ |
| Nurse → Financial Analyst job | No Fit | No Fit | ✅ |
| Staff ML Eng → Junior Intern job | Partial Fit | No Fit | ❌ |
| DevOps Eng → DevOps job | Good Fit | Good Fit | ✅ |
| Teacher → Backend Eng job | No Fit | No Fit | ✅ |
| Frontend Dev → Fullstack job | Partial Fit | No Fit | ❌ |

**Pattern:** Perfect on clear Good Fit (3/3) and No Fit (3/3). Fails on all Partial Fit (0/4) — classifies them as No Fit due to class imbalance in training data.

---

## Future Work

- **Better training data:** Diverse response templates instead of 3 fixed ones
- **Class balancing:** Oversample Partial Fit examples
- **DPO/RLHF alignment:** For nuanced reasoning
- **GPTQ inference quantization:** For faster serving
- **RAG integration:** For factual grounding
- **Larger OOD test set:** For statistical significance

---

## Cost Analysis

| Service | Monthly Cost (10K requests/day) |
|---------|---------------------------------|
| GPT-4 API | ~$90,000 |
| GPT-3.5 API | ~$6,000 |
| This model (HF Spaces) | **$0** |

---

## Key Learnings (Interview Talking Points)

1. **100% accuracy is a red flag**, not a celebration
2. **In-distribution vs OOD evaluation** tells completely different stories
3. **Template memorization ≠ true understanding**
4. **Gradient clipping + lower LR** fixes NaN gradient explosion
5. **Unsloth** solves Gemma 3's float16 overflow on T4 GPUs
6. **Class imbalance** causes models to ignore minority classes
7. **Cost:** $0 training for results that would cost $90K/month with GPT-4

---

## Links

- **Model:** [HuggingFace](https://huggingface.co/ajaykumarreddynelavetla/resume-analyzer-gemma3-qlora)
- **Dataset:** [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit)
- **Base Model:** [Gemma 3 4B-IT](https://huggingface.co/google/gemma-3-4b-it)

---

## Technologies

`Python` `PyTorch` `Gemma 3` `QLoRA` `Unsloth` `PEFT` `HuggingFace` `TRL` `SFTTrainer` `BitsAndBytes` `scikit-learn` `matplotlib` `scipy`

---

*Built with 🔥 in February 2026*