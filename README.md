# Surprise-Gated Memory System

A neuroscience-inspired AI project developed through Harvard OpenBio SRI. The system explores how surprise detection and amygdala-like valence routing can be used to prioritize emotionally salient information in machine learning pipelines.

## Project Overview

This repository contains a cleaned and GitHub-ready version of the original Google Colab research code. The project combines natural language embeddings, binary surprise detection, valence classification, and brain-inspired evaluation metrics to model how unexpected or emotionally salient stimuli can be routed through a memory-inspired AI system.

The larger research motivation is the stability-plasticity dilemma in continual learning: how an intelligent system can learn from new information without forgetting prior knowledge.

## Core Components

- **Surprise Detection Network**: A DistilBERT embedding pipeline with a neural classifier for distinguishing surprising vs. non-surprising text.
- **Traditional ML Baselines**: Logistic regression and random forest comparisons against the neural model.
- **Amygdala-Inspired Valence Module**: A rule-based valence classifier that routes surprising stimuli into positive, neutral, negative, or mixed emotional categories.
- **Neuro-Valence Connector**: A chained pipeline where stimuli predicted as surprising are passed into the valence-processing system.
- **Brain-Inspired Metrics**: Evaluation utilities for arousal, valence, ambiguity, uncertainty, and confidence calibration.
- **Enhanced Emotion Classifier Experiments**: Extended experiments with curriculum learning, uncertainty-aware classification, ambiguous example analysis, and domain adaptation.

## Repository Structure

```text
.
├── notebooks/
│   ├── harvard_sri_surprise_memory_pipeline.ipynb
│   └── harvard_sri_original_colab_export.py
├── src/sri_memory/
│   ├── data/
│   ├── models/
│   ├── pipeline/
│   └── evaluation/
├── scripts/
│   └── run_original_pipeline.py
├── data/
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/YOUR-USERNAME/surprise-gated-memory-system.git
cd surprise-gated-memory-system
python -m venv .venv
source .venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
```

On Windows, activate the environment with:

```bash
.venv\Scripts\activate
```

## Running the Original Pipeline

```bash
python scripts/run_original_pipeline.py
```

Or open the cleaned notebook:

```bash
jupyter notebook notebooks/harvard_sri_surprise_memory_pipeline.ipynb
```

## Notes on Reproducibility

The original notebook was developed in Google Colab and depends on external downloads from Hugging Face. Runtime may vary depending on CPU/GPU availability. Generated model checkpoints, large datasets, and prediction outputs are excluded from GitHub by default.

## Current Limitations

This is a research prototype, not a production model. The original code notes that early versions of the dataset were small and imbalanced, causing some models to overpredict the majority class. Later sections attempt to improve this through expanded data loading, balancing, uncertainty-aware evaluation, and additional emotion-classification experiments.

## Future Work

- Add a replay buffer to test resilience against catastrophic forgetting.
- Separate all training, evaluation, and inference code into command-line scripts.
- Add configuration files for experiment reproducibility.
- Replace rule-based valence classification with a learned valence/arousal model.
- Add benchmark experiments across continual learning tasks.

## Research Context

This work is part of a broader interest in biologically inspired AI, especially memory consolidation, emotional salience, surprise-gated learning, and hippocampal-amygdala interactions.
