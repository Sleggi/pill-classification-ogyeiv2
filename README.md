# Pill Classification (OgyeiV2)

This project implements a **pill classification model** using the [OgyeiV2 dataset](https://www.kaggle.com/datasets/richardradli/ogyeiv2).  
The model is based on **ResNet18**, where all convolutional layers are frozen and only the fully connected layers are trained.  

---

## Dataset  

The dataset is available on Kaggle:  
[OgyeiV2 Dataset](https://www.kaggle.com/datasets/richardradli/ogyeiv2)  

---

## Project structure

```
data/                # test, train
models/              # saved best weights
src/                 # Python scripts
solution.ipynb       # Jupyter notebook with learning and evaluation
```

---

## Training results  

| Epoch | Train Loss | Val Loss |
|-------|------------|----------|
| 1     | 3.9948     | 3.1989   |
| 2     | 2.7457     | 2.3571   |
| 3     | 2.0152     | 1.8975   |
| 4     | 1.6012     | 1.5956   |
| 5     | 1.2978     | 1.3523   |
| 6     | 1.0712     | 1.1839   |
| 7     | 0.9102     | 1.0520   |
| 8     | 0.7973     | 0.9719   |
| 9     | 0.6808     | 0.8969   |
| 10    | 0.6151     | 0.8462   |
| 11    | 0.5527     | 0.7850   |
| 12    | 0.4724     | 0.7286   |
| 13    | 0.4356     | 0.6988   |
| 14    | 0.4073     | 0.6755   |
| 15    | 0.3676     | 0.6267   |

---

## Final evaluation  

| Metric        | Score   |
|---------------|---------|
| Accuracy      | 0.8512  |
| Macro Avg F1  | 0.8479  |
| Weighted Avg F1 | 0.8479 |

Evaluation performed on **504 test samples** after **15** training epochs.  

---

## Resume   

Despite using a relatively lightweight architecture (**ResNet18**) with frozen convolutional layers and training only the fully connected part, the model achieved a strong performance of **~85% accuracy** on the OgyeiV2 pill classification task.  

This result demonstrates that:  
- Even with limited training and a frozen backbone, transfer learning on ResNet18 provides robust feature extraction.  
- The approach is efficient in terms of training time and computational cost.  
- The achieved accuracy is competitive and shows that classical backbones like ResNet18 remain relevant baselines in computer vision tasks for the ML community. 

