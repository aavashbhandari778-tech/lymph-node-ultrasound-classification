# Benign versus Malignant Lymph Node Classification in Ultrasound Images Using Convolutional Neural Networks

A small convolutional neural network (CNN) classifies cervical lymph node ultrasound images from the LymphUs database as benign or malignant.

![Python](https://img.shields.io/badge/python-3.13-blue)

## Abstract

Ultrasound is widely used to assess cervical lymph nodes in patients with papillary thyroid carcinoma, where distinguishing metastatic from benign nodes affects treatment planning [2]. This project uses 180 B-mode images from Center 1 of the LymphUs database (99 benign, 81 malignant). A three-block CNN was trained from scratch for 10 epochs on 144 images and evaluated on a stratified validation set of 36 images. The model reached a final-epoch validation accuracy of 86.11 %, with recall 0.75 for benign and 1.00 for malignant nodes. The sample is very small, there is no separate test set, and validation accuracy varied between 80.56 % and 94.44 % over the last six epochs, so the estimate is highly uncertain.

## Problem statement

Binary image classification: given an ultrasound image of a lymph node, predict whether it is benign (label 0) or malignant (label 1). Automated support could help radiologists triage nodes, but any such model must be validated on data from other hospitals before it is trusted.

## Dataset

- **Name:** LymphUs: A Multicenter Cervical Lymph Node Ultrasound Image Database. https://qamebi.com/cervical-lymph-node
- **Used here:** Center 1 only, image files `* Image.bmp` (lesion crops and masks in the archive were not used). 180 images: 99 benign, 81 malignant (notebook 01, cell 7).
- **Licence:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Images and masks are **not** redistributed in this repository, and output cells that displayed patient images have been cleared.
- **Citation:** see References 1 and 2. The dataset authors ask that both papers be cited.

## Methodology

Table 1. Baseline CNN configuration (notebook 01).

| Setting | Value |
|---|---|
| Input | RGB, resized to 128 × 128, ImageNet normalisation |
| Augmentation (training only) | random horizontal flip, random rotation up to 15° |
| Feature extractor | 3 × [Conv 3 × 3 → BatchNorm → ReLU → MaxPool 2 × 2], 16, 32, 64 channels |
| Classifier | Flatten → Dense 128 (ReLU) → Dropout 0.5 → Dense 2 |
| Loss / optimiser | cross-entropy, Adam, learning rate 0.001 |
| Epochs | 10, no early stopping |

## Evaluation protocol

- Stratified 80/20 split with `random_state=42`: 144 training and 36 validation images.
- No separate test set; the reported figure is the validation accuracy at the last epoch, not a held-out test result.
- Metrics: accuracy and per-class precision, recall and F1 (classification report).

## Results

Cell numbers count from 1.

Table 2. Validation results after epoch 10 (n = 36; notebook 01, cell 13).

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Benign | 1.00 | 0.75 | 0.86 | 20 |
| Malignant | 0.76 | 1.00 | 0.86 | 16 |
| Accuracy | | | 0.86 | 36 |

![Training curves](figures/training_validation_curves.png)

Figure 1. Training and validation loss and accuracy over 10 epochs (notebook 01, cell 17). The plotted values were typed in from the printed training log.

## Discussion and limitations

- With 36 validation images, one image changes accuracy by 2.8 percentage points; the result is an early estimate only.
- Validation accuracy fluctuated (80.56 % to 94.44 % over epochs 5 to 10), and the validation set was also used to judge training, so the figure is likely optimistic.
- All errors were benign nodes predicted as malignant; no malignant node was missed in this sample.
- Training and validation images come from a single centre. Performance on images from other hospitals or scanners is unknown.
- This is a student project and not a diagnostic tool.

## How to reproduce

1. Clone the repository and create an environment with Python 3.13.
2. `pip install -r requirements.txt`
3. Download the LymphUs archives from the database page and place `Center-1.zip` as described in [`data/README.md`](data/README.md).
4. Run `notebooks/01_cnn_baseline_center1.ipynb`. The notebook was written for Google Colab and reads from `/content/`; adjust the paths in the first cells when running locally.

## Project structure

```
lymph-node-ultrasound-classification/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── notebooks/
│   └── 01_cnn_baseline_center1.ipynb
├── data/
│   └── README.md
├── figures/
│   └── training_validation_curves.png
└── results/
    └── metrics.md
```

## References

1. Mohammadi, A., Mohebbi, A., Mirza-Aghazadeh-Attari, M., Mohammadzadeh, S., Acharya, U. R., Tan, R.-S., Salvi, M., Hatamikia, S., & Abbasian Ardakani, A. (2026). LymphUs: A multicenter open-access database of lymph node ultrasound images in patients with papillary thyroid carcinoma for clinical and artificial intelligence research. *Data in Brief, 66*, 112694. https://doi.org/10.1016/j.dib.2026.112694
2. Abbasian Ardakani, A., Mohammadi, A., Mirza-Aghazadeh-Attari, M., Faeghi, F., Vogl, T. J., & Acharya, U. R. (2023). Diagnosis of metastatic lymph nodes in patients with papillary thyroid cancer: A comparative multi-center study of semantic features and deep learning-based models. *Journal of Ultrasound in Medicine, 42*(6), 1211–1221. https://doi.org/10.1002/jum.16131
3. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32*.

## Author and acknowledgements

Aavash Bhandari, AI & Big Data, College of Global AI Convergence, Seoul Christian University.

## Licence

The code is released under the [MIT License](LICENSE). The LymphUs data is licensed CC BY-NC 4.0 by its authors and is not included here.
