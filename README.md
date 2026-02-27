<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=4,8,15&height=170&section=header&text=Resume%20Analyzer&fontSize=48&fontAlignY=35&animation=twinkling&fontColor=ffffff&desc=QLoRA%20Fine-Tuned%20Gemma%203%204B%20%7C%20%240%20Training%20Cost&descAlignY=55&descSize=18" width="100%" />

[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-Live%20Model-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/ajaykumarreddynelavetla/resume-analyzer-gemma3-qlora)
[![QLoRA](https://img.shields.io/badge/QLoRA-4bit%20NF4-FF6B6B?style=for-the-badge)](.)
[![Gemma 3](https://img.shields.io/badge/Gemma_3-4B--IT-4285F4?style=for-the-badge&logo=google&logoColor=white)](.)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](.)
[![Unsloth](https://img.shields.io/badge/Unsloth-Optimized-000000?style=for-the-badge)](.)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**Fine-tuned Google's Gemma 3 4B on a free Colab T4 GPU. Honest evaluation — 60% OOD accuracy, not the inflated 100%.**

[Live Model](https://huggingface.co/ajaykumarreddynelavetla/resume-analyzer-gemma3-qlora) · [Results](#key-results) · [Why 100% Was a Red Flag](#why-100-accuracy-was-a-red-flag) · [Reproduce](#how-to-reproduce)

</div>

---

## Project Overview

Fine-tuned Google's **Gemma 3 4B-IT** (2025) using **QLoRA** (4-bit quantization + LoRA adapters) to analyze resume-job description fit. Built entirely on a **free Google Colab T4 GPU** (15GB VRAM) with **$0 training cost**.

Given a resume and job description, the model classifies the match as **Good Fit**, **Partial Fit**, or **No Fit**.

---

## Key Results

| Metric | Value |
|--------|-------|
| **Training Loss** | 0.4906 (converged, no NaN) |
| **In-Distribution Accuracy** | 100% (inflated — see investigation) |
| **Out-of-Distribution Accuracy** | 60% (honest metric on custom test cases) |
| **OOD vs Random Baseline** | +40% improvement |
| **Training Time** | 72.4 minutes |
| **Training Cost** | $0.00 (free Colab T4) |
| **GPU Memory Peak** | ~13 GB / 15 GB |

---

## Why 100% Accuracy Was a Red Flag

The initial evaluation showed 100% accuracy. Instead of celebrating, I investigated:

1. **Root Cause:** The first 100 test samples were ALL class "No Fit" — zero class diversity
2. **Template Memorization:** The model learned 3 fixed response templates, not true understanding
3. **Real Evaluation:** Created 10 custom hand-written OOD test cases with balanced classes
4. **Honest Result:** 60% OOD accuracy — perfect on obvious cases (6/6), fails on nuanced "Partial Fit" (0/4)

**This investigation demonstrates senior ML engineering maturity** — questioning results, finding root causes, and reporting honestly.

---

## OOD Test Results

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

**Pattern:** Perfect on clear Good Fit (3/3) and No Fit (3/3). Fails on all Partial Fit (0/4) — class imbalance in training data.

---

## Technical Stack

| Component | Choice | Why |
|-----------|--------|-----|
| **Base Model** | Gemma 3 4B-IT | Google's latest (2025), 4T training tokens, 128K context |
| **Fine-tuning** | QLoRA (4-bit NF4 + LoRA rank 16) | Fits on free T4 GPU |
| **Framework** | Unsloth + HuggingFace TRL | Unsloth fixes Gemma 3's float16 overflow on T4 |
| **Dataset** | cnamuangtoun/resume-job-description-fit | 8K resume-job pairs, 3 classes |
| **Evaluation** | Accuracy, F1, Precision, Recall, Confusion Matrix | Proper classification metrics |
| **A/B Testing** | Welch's t-test with p-values | Statistical rigor |

---

## What I Fixed From the Basic Project

| Issue | Basic Project (Llama 2 7B) | This Project (Gemma 3 4B) |
|-------|---------------------------|--------------------------|
| **Learning Rate** | 2e-4 (too high) | 2e-5 (10x lower) |
| **Gradient Clipping** | None | max_grad_norm=1.0 |
| **Warmup Steps** | None | 30 steps |
| **LoRA** | Failed (version conflicts) | Works via Unsloth |
| **Float16 Issue** | Unknown, caused NaN | Handled by Unsloth's casting |
| **Training Loss** | NaN ❌ | 0.4906 ✅ |

---

## How to Reproduce

1. Open `Advanced_Resume_Analyzer_QLoRA_Gemma3.ipynb` in Google Colab
2. Set runtime to GPU (T4)
3. Run all cells top to bottom
4. Run the additional evaluation notebook for OOD testing

**Requirements:** Free Google Colab account with T4 GPU (15GB VRAM)

---

## Cost Comparison

| Service | Monthly Cost (10K requests/day) |
|---------|---------------------------------|
| GPT-4 API | ~$90,000 |
| GPT-3.5 API | ~$6,000 |
| **This model (HF Spaces)** | **$0** |

---

## Project Structure

```
├── Advanced_Resume_Analyzer_QLoRA_Gemma3.ipynb     # Main training notebook
├── Additional_Evaluation_OOD_Testing.ipynb           # Investigation + OOD testing
└── README.md
```

---

## Key Learnings (Interview Talking Points)

| # | Insight |
|---|---------|
| 1 | 100% accuracy is a red flag, not a celebration |
| 2 | In-distribution vs OOD evaluation tells completely different stories |
| 3 | Template memorization ≠ true understanding |
| 4 | Gradient clipping + lower LR fixes NaN gradient explosion |
| 5 | Unsloth solves Gemma 3's float16 overflow on T4 GPUs |
| 6 | Class imbalance causes models to ignore minority classes |
| 7 | $0 training for results that would cost $90K/month with GPT-4 |

---

## Links

| Resource | URL |
|----------|-----|
| **Live Model** | [HuggingFace](https://huggingface.co/ajaykumarreddynelavetla/resume-analyzer-gemma3-qlora) |
| **Dataset** | [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) |
| **Base Model** | [Gemma 3 4B-IT](https://huggingface.co/google/gemma-3-4b-it) |

---

## Tech Stack

`Python` `PyTorch` `Gemma 3` `QLoRA` `Unsloth` `PEFT` `HuggingFace` `TRL` `SFTTrainer` `BitsAndBytes` `scikit-learn` `matplotlib` `scipy`

---

## Related Projects

| Project | Description |
|---------|-------------|
| [AI Code Review Bot](https://github.com/ajay-automates/ai-code-review-bot) | Automated PR reviews via Claude + GitHub Actions |
| [AI Support Agent](https://github.com/ajay-automates/ai-support-agent) | RAG chatbot with LangSmith observability |
| [AI Image Classifier API](https://github.com/ajay-automates/ai-image-classifier-api) | Self-hosted CLIP inference — $0/request |

---

<div align="center">

**Built by [Ajay Kumar Reddy Nelavetla](https://github.com/ajay-automates)** · February 2026

*Honest ML engineering — question your results, report what's real.*

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=4,8,15&height=100&section=footer" width="100%" />

</div>
