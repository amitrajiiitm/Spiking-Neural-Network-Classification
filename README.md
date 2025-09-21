# Spiking Neural Networks: Iris & Free Spoken Digits Dataset

This repository contains implementations of **Spiking Neural Networks (SNNs)** for:

1. **Iris Dataset** - Latency-encoded SNN using Leaky Integrate-and-Fire (LIF) neurons.
2. **Free Spoken Digits Dataset (FSDD)** - SNN for audio classification using population threshold encoding and eligibility-trace learning.

---

## Features

### Iris Dataset SNN
- Latency-encoded inputs with population coding.
- Eligibility-trace-based learning with three-factor modulation.
- Achieved **98.7% best validation accuracy** and **95.5% test accuracy**.
- Includes per-epoch training, validation, and test accuracy tracking with plots.

### FSDD Audio Classification SNN
- Population threshold encoding for Mel-spectrogram features.
- Eligibility-trace learning with modulatory signals.
- Achieved **98.7% best validation accuracy** and **96.4% test accuracy**.
- Includes smoothed accuracy/loss plots, boxplots, and combined visualization.

---
