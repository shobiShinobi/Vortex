# Vortex evaluation results

Images: 368 (grayscale, full size)

## 1. Capacity and distortion (random-order LSB)

| rate (bpp) | bytes hidden | PSNR (dB) | SSIM |
|---|---|---|---|
| 0.01 | 5 | 71.2 | 0.99995 |
| 0.05 | 25 | 64.15 | 0.99975 |
| 0.1 | 51 | 61.15 | 0.9995 |
| 0.2 | 102 | 58.14 | 0.99899 |
| 0.4 | 204 | 55.12 | 0.99794 |
| 0.6 | 307 | 53.36 | 0.99683 |
| 0.8 | 409 | 52.11 | 0.99569 |
| 1.0 | 512 | 51.14 | 0.99451 |

![distortion](distortion.png)

## 2. Detection vs embedding rate

acc = accuracy on a balanced clean/stego set, auc = ROC area (0.5 = guessing).

| rate_bpp | chi_seq_acc | chi_seq_auc | chi_rand_acc | chi_rand_auc | rs_acc | rs_auc | ml_acc | ml_auc |
|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.519 | 0.529 | 0.501 | 0.502 | 0.516 | 0.542 | 0.501 | 0.568 |
| 0.05 | 0.66 | 0.653 | 0.514 | 0.511 | 0.671 | 0.703 | 0.596 | 0.762 |
| 0.1 | 0.668 | 0.651 | 0.512 | 0.521 | 0.792 | 0.799 | 0.75 | 0.865 |
| 0.2 | 0.666 | 0.66 | 0.56 | 0.556 | 0.837 | 0.878 | 0.841 | 0.925 |
| 0.4 | 0.674 | 0.672 | 0.59 | 0.608 | 0.853 | 0.962 | 0.912 | 0.973 |
| 0.6 | 0.693 | 0.702 | 0.658 | 0.682 | 0.86 | 0.982 | 0.946 | 0.987 |
| 0.8 | 0.719 | 0.744 | 0.727 | 0.763 | 0.857 | 0.986 | 0.958 | 0.988 |
| 1.0 | 0.75 | 0.81 | 0.75 | 0.813 | 0.86 | 0.991 | 0.966 | 0.989 |

![detection](detection_vs_rate.png)

![roc](ml_roc.png)

## 3. Robustness to JPEG compression (message at ~10% capacity)

| format | recovered % | LSB bit errors % |
|---|---|---|
| PNG (lossless) | 100.0 | 0.0 |
| JPEG q=100 | 0.0 | 9.04 |
| JPEG q=95 | 0.0 | 45.47 |
| JPEG q=90 | 0.0 | 47.06 |
| JPEG q=75 | 0.0 | 48.09 |
| JPEG q=50 | 0.0 | 48.59 |

![jpeg](jpeg_robustness.png)
