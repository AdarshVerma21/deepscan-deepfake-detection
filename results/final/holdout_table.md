### Cross-Manipulation Hold-Out Evaluation
| Fold (Held-Out) | Model / Method      | Held-Out AUC (95% CI) | Seen AUC (95% CI)    | Overall AUC (95% CI) |
| --------------- | ------------------- | --------------------- | -------------------- | -------------------- |
| NeuralTextures  | legacy_xception     | 0.645 (0.579, 0.711)  | 0.993 (0.988, 0.998) | 0.906 (0.884, 0.926) |
| NeuralTextures  | efficientnet_b4     | 0.734 (0.672, 0.797)  | 0.993 (0.988, 0.998) | 0.928 (0.908, 0.946) |
| NeuralTextures  | Probability Average | 0.738 (0.676, 0.799)  | 0.995 (0.990, 0.999) | 0.930 (0.911, 0.948) |
| NeuralTextures  | Logistic Regression | 0.692 (0.628, 0.758)  | 0.995 (0.990, 0.999) | 0.919 (0.899, 0.937) |
| Deepfakes       | legacy_xception     | 0.916 (0.882, 0.947)  | 0.981 (0.971, 0.990) | 0.965 (0.951, 0.977) |
| Deepfakes       | efficientnet_b4     | 0.921 (0.889, 0.949)  | 0.978 (0.968, 0.988) | 0.964 (0.952, 0.975) |
| Deepfakes       | Probability Average | 0.938 (0.911, 0.961)  | 0.984 (0.975, 0.992) | 0.973 (0.961, 0.982) |
| Deepfakes       | Logistic Regression | 0.934 (0.904, 0.959)  | 0.984 (0.974, 0.992) | 0.971 (0.960, 0.981) |
| FaceSwap        | legacy_xception     | 0.414 (0.346, 0.480)  | 0.984 (0.974, 0.991) | 0.842 (0.813, 0.868) |
| FaceSwap        | efficientnet_b4     | 0.477 (0.408, 0.545)  | 0.984 (0.975, 0.991) | 0.858 (0.830, 0.883) |
| FaceSwap        | Probability Average | 0.456 (0.390, 0.525)  | 0.986 (0.977, 0.993) | 0.854 (0.826, 0.879) |
| FaceSwap        | Logistic Regression | 0.420 (0.354, 0.489)  | 0.985 (0.976, 0.993) | 0.845 (0.816, 0.871) |
| Face2Face       | legacy_xception     | 0.768 (0.712, 0.821)  | 0.977 (0.965, 0.988) | 0.925 (0.904, 0.943) |
| Face2Face       | efficientnet_b4     | 0.803 (0.750, 0.853)  | 0.978 (0.967, 0.987) | 0.934 (0.914, 0.951) |
| Face2Face       | Probability Average | 0.805 (0.753, 0.856)  | 0.983 (0.974, 0.992) | 0.939 (0.920, 0.955) |
| Face2Face       | Logistic Regression | 0.803 (0.752, 0.852)  | 0.982 (0.972, 0.991) | 0.937 (0.919, 0.954) |
| Mean over Folds | legacy_xception     | 0.686                 | 0.984                | 0.909                |
| Mean over Folds | efficientnet_b4     | 0.733                 | 0.983                | 0.921                |
| Mean over Folds | Probability Average | 0.734                 | 0.987                | 0.924                |
| Mean over Folds | Logistic Regression | 0.712                 | 0.987                | 0.918                |
