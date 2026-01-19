# Denoising Diffusion Probabilistic Model (DDPM)

A PyTorch implementation of a Denoising Diffusion Probabilistic Model (DDPM) capable of both unconditional and conditional image generation. This system uses a UNet architecture with attention mechanisms and supports Classifier-Free Guidance (CFG).

## Model Architecture

- **Base Model**: UNet (with Multi-Head Self-Attention & Residual Blocks)
- **Scheduler**: Linear Beta Schedule (`steps=1000`, `β_start=1e-4`, `β_end=0.02`)
- **Task**: Image Generation (Unconditional & Conditional)
- **Dataset**: Landscape dataset and Cifar-10 dataset
- **Supports**: 
  - Classifier-Free Guidance (CFG)
  - Exponential Moving Average (EMA) for weights
 

## System Overview

### Input: Random Gaussian Noise ($x_T \sim \mathcal{N}(0, I)$)
  ↓
### Reverse Diffusion Process (Iterative Denoising)
  - **Timestep Embedding**: Sinusoidal position encoding for $t$
  - **Noise Prediction**: UNet Predicts Noise $\epsilon_\theta(x_t, t, c)$
    - *If Conditional (CFG)*:
      $\hat{\epsilon} = \epsilon_\theta(x_t, t, \emptyset) + s \cdot (\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \emptyset))$
  - **Update Step**:
    $x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}} \hat{\epsilon} \right) + \sigma_t z$
  ↓
### Post-processing
  - Clamping values to $[-1, 1]$
  - Rescaling to $[0, 255]$ & Discrete quantization
  ↓
### Output: Generated Image ($x_0$)
