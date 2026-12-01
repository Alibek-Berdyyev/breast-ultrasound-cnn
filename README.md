# Breast Ultrasound Classification with a Convolutional Neural Network

A learning project on computer-aided diagnosis: classifying breast ultrasound images as **malignant** or **benign/normal** with transfer learning, and checking honestly where the model works and where it does not.

Author: Alibek Berdyyev

This is the second project in my series on early cancer diagnosis. The first one used tabular measurements of cell nuclei: [breast-cancer-classification](https://github.com/Alibek-Berdyyev/breast-cancer-classification).

## Goal

To move from tables to medical images, and to learn what makes image-based diagnosis harder: small datasets, overfitting, and the risk that a network looks at the wrong thing.

## Data

[BreastMNIST](https://medmnist.com/) from the MedMNIST collection, based on the Breast Ultrasound Images dataset (BUSI). Please see the MedMNIST page for licence terms and citation details.

- Images: 224 x 224 grayscale breast ultrasound images
- Labels: malignant (0) versus normal or benign (1)
- Split: 546 training, 78 validation, 156 test images
- Class balance: about 27% malignant in the training set (147 of 546); 42 malignant images in the test set

![Examples of malignant and benign/normal images](fig1_examples.png)

## Methods

- Model: ResNet18 pretrained on ImageNet (transfer learning)
- Stage 1: only the new final layer is trained (6 epochs)
- Stage 2: the last residual block is fine-tuned with a small learning rate (6 epochs)
- Weighted cross-entropy loss, because malignant images are fewer
- Data augmentation: random horizontal flips and small rotations
- The best epoch is chosen by validation AUC; the test set is used only once at the end
- Metrics: recall for the malignant class (how many cancers were found), precision, AUC, confusion matrix
- Interpretation: Grad-CAM heat maps

## Results on the test set (156 images, 42 malignant)

| Metric | Value |
|---|---|
| Accuracy | 0.814 |
| Malignant recall | 0.762 (32 of 42 found, 10 missed) |
| Malignant precision | 0.627 (19 false alarms) |
| AUC | 0.896 |

![Confusion matrix](fig2_confusion_cnn.png)

**Validation versus test.** On the validation set (78 images, 21 malignant) the model reached an AUC of about 0.97 and a malignant recall of up to 0.95. On the test set the recall dropped to 0.76. The validation set is small, and the best epoch was selected on it, so its numbers are optimistic. The test result is the honest one.

## What does the network look at? (Grad-CAM)

![Grad-CAM examples](fig3_gradcam.png)

Top row: original images. Bottom row: Grad-CAM maps for the class "malignant" (red = strongest influence).

- For several malignant cases the strongest region lies on the dark, irregular lesion, which is what a clinician would look at.
- In some cases, including one malignant image, the strongest regions are at the edges or corners rather than on the lesion. Many images contain measurement markers and borders, so the network may partly use shortcuts. This is a hypothesis, not a proven finding.
- Each map is normalized separately, so even a weak signal appears red; the maps show relative, not absolute, importance.

## Limitations

- The images are small, the dataset is small, and it comes from a single source, so results may not carry over to other scanners or hospitals.
- Validation and test sets are small: one image changes recall by several percent.
- Measurement markers and borders in the images may act as shortcuts.
- No clinical validation. This is a learning project and must not be used for diagnosis.

## Next steps

- Choose the decision threshold on the validation set to trade false alarms against missed cancers, and report both operating points
- Repeat training with several random seeds or cross-validation to see how stable the results are
- Use the full BUSI dataset and check for shortcuts by cropping or masking the borders
- Compare with a model trained from scratch and with a larger pretrained network

## How to run

Open `breast_ultrasound_cnn.ipynb` in [Google Colab](https://colab.research.google.com) (File, Upload notebook), choose a GPU runtime (Runtime, Change runtime type, T4 GPU) and run the cells in order. The notebook installs the `medmnist` library and downloads the data automatically.
