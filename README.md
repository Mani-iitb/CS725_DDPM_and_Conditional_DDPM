# Denoising Diffusion Probabilistic Models (DDPM) and Extensions

This repository contains our implementation for **CS726: Programming Assignment 2** involving:

- **Unconditional DDPM**
- **Conditional DDPM** with Classifier-Free Guidance (CFG)
- **Reward-Guided Sampling** using Soft Value-Based Decoding (SVDD)

---

## Overview

We explore diffusion-based generative models by:

1. Implementing an **unconditional DDPM** to generate data without class labels.
2. Extending it to a **conditional DDPM** for label-conditioned generation using **Classifier-Free Guidance**.
3. Implementing **Reward Guidance** via **SVDD-PM**, enabling sampling with arbitrary reward functions from an unconditional model.

We conduct experiments on multiple datasets, studying:

- Effect of **diffusion steps (T)**.
- Influence of **noise schedules** (linear, cosine, sigmoid).
- Impact of **guidance scales** on sample quality.
- Comparison of **classifier-based evaluation** and **training-free classification**.

---

## Features Implemented

### 1. **Unconditional DDPM**

- Supports adjustable **diffusion steps** (`T`).
- Multiple **noise schedules** (`linear`, `cosine`, `sigmoid`).
- Metrics: **Earth Mover Distance (EMD)**, **Negative Log-Likelihood (NLL)**.
- Deterministic sampling using `albatross_prior_samples.npy`.

### 2. **Conditional DDPM (Classifier-Free Guidance)**

- Conditional generation using label embeddings.
- Guided vs. conditional sampling comparison.
- Effect of guidance scale on output quality.
- Custom **training-free classification** method for generated samples.

### 3. **Reward Guidance (SVDD-PM)**

- Implementation of **Soft Value-Based Decoding**.
- Support for **arbitrary reward functions**.
- Comparison with CFG-based objectives.

---

## Experiments & Findings

- **Diffusion Steps (T)**: Increasing T improves quality up to a point; gains become marginal beyond a threshold.
- **Noise Schedules**: Cosine schedule often yields better perceptual quality over linear.
- **Guidance Scale**: Moderate scales balance diversity and fidelity; very high scales overfit to class features.
- **Reward Guidance**: SVDD can achieve class-conditional-like results without training a conditional model.
