### Robustness Under Visual Perturbations (AUC)
| Model / Method      | Clean | Jpeg Q90 | Jpeg Q50 | Jpeg Q30 | Gaussian Blur Sigma1 | Gaussian Blur Sigma2 | Gaussian Noise Std0.02 | Gaussian Noise Std0.05 | Downscale X2 |
| ------------------- | ----- | -------- | -------- | -------- | -------------------- | -------------------- | ---------------------- | ---------------------- | ------------ |
| legacy_xception     | 0.507 | 0.505    | 0.504    | 0.501    | 0.504                | 0.504                | 0.507                  | 0.508                  | 0.503        |
| efficientnet_b4     | 0.483 | 0.485    | 0.485    | 0.486    | 0.479                | 0.487                | 0.482                  | 0.488                  | 0.479        |
| Probability Average | 0.483 | 0.486    | 0.485    | 0.487    | 0.480                | 0.488                | 0.483                  | 0.488                  | 0.481        |
| Logistic Regression | 0.483 | 0.485    | 0.485    | 0.486    | 0.482                | 0.489                | 0.483                  | 0.487                  | 0.483        |
