# CNN Image Classification: Medicinal Leaf Classification

## 1. Project Overview

This project explores deep learning techniques for multiclass image
classification using Convolutional Neural Networks (CNNs).

The primary objective is to classify medicinal leaf images into six
categories using two approaches:

1.  **CNN from Scratch:** Design, train, evaluate, and optimize a custom
    CNN architecture using PyTorch.
2.  **Transfer Learning:** Use a ResNet50 model pretrained on ImageNet1K
    and adapt it to the medicinal leaf classification problem.

The project focuses not only on achieving high classification accuracy
but also on understanding the underlying concepts, evaluating model
performance, conducting controlled experiments, and comparing different
deep learning approaches.

### Project Objectives

-   Understand the fundamentals of CNN architecture and image
    classification.
-   Build a custom CNN using PyTorch.
-   Understand forward propagation, backpropagation, loss functions, and
    optimization.
-   Experiment with hyperparameters and CNN architectures.
-   Evaluate multiclass classification performance using appropriate
    metrics.
-   Understand overfitting, generalization, and data augmentation.
-   Implement transfer learning using pretrained ResNet50.
-   Compare a CNN trained from scratch against a pretrained deep
    learning model.
-   Learn to develop locally and execute GPU-intensive experiments using
    Google Colab.

## 2. Dataset Information

**Dataset:** Medicinal Leaf Species Classification\
**Source:** [Hugging Face --
Project-AgML/medicinal_leaf_species_classification](https://huggingface.co/datasets/Project-AgML/medicinal_leaf_species_classification)

The original (`raw`) dataset was used for this project.

### Dataset Details

  Attribute                   Description
  --------------------------- -------------
  Total images                1,380
  Number of classes           6
  Image format                RGB
  Original image dimensions   512 × 512
  Training images             966
  Validation images           207
  Test images                 207

### Classification Categories

1.  Arjun Leaf
2.  Curry Leaf
3.  Marsh Pennywort Leaf
4.  Mint Leaf
5.  Neem Leaf
6.  Rubble Leaf

### Dataset Splits

  Dataset           Images Purpose
  ------------ ----------- -------------------------------------------
  Training             966 Model training
  Validation           207 Hyperparameter tuning and model selection
  Testing              207 Final model evaluation
  **Total**      **1,380** 

The test dataset was kept separate during model training and
validation-based model selection.

## 3. Technology Stack

  Technology         Purpose
  ------------------ ---------------------------------------------
  Python 3.11        Programming language
  PyTorch            Deep learning framework
  TorchVision        Computer vision models and transformations
  Pandas             Dataset and CSV management
  NumPy              Numerical computations
  Matplotlib         Data visualization
  Scikit-learn       Model evaluation and classification metrics
  Pillow             Image processing
  Jupyter Notebook   Interactive development
  Google Colab       Cloud-based GPU execution
  GitHub             Source code and version control

### Hardware

The project supports execution on: - Mac with Apple Silicon using MPS. -
Google Colab with an NVIDIA GPU (T4, when available). - CPU as a
fallback.

## 4. Project Structure

``` text
cnn-image-classification/
├── data/
│   └── leaves/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_cnn_fundamentals.ipynb
│   ├── 04_train_first_cnn.ipynb
│   ├── 05_model_evaluation.ipynb
│   ├── 06_hyperparameter_experiments.ipynb
│   └── 07_resnet50_transfer_learning.ipynb
├── src/
│   ├── data/
│   │   └── leaf_dataset.py
│   ├── models/
│   │   ├── simple_cnn.py
│   │   └── resnet_model.py
│   ├── training/
│   │   └── train.py
│   └── utils/
│       └── metrics.py
├── metadata/
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
├── models/
│   └── experiments/
├── reports/
│   └── figures/
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Adjust notebook and source filenames to match the actual files in
your repository.*

## 5. Project Implementation -- Phases

### Phase 1: Environment Setup and Project Initialization

**Objective:** Set up the development environment and prepare the
project structure.

Activities: - Install Python and PyTorch. - Configure the development
environment using Conda. - Verify PyTorch installation. - Check hardware
acceleration availability. - Configure the project directory
structure. - Prepare the environment for Mac and Google Colab.

Key concepts: - Python environments and dependency management. - CPU,
CUDA, and Apple MPS. - GPU acceleration for deep learning.

### Phase 2: Dataset Acquisition and Exploration

**Objective:** Understand the dataset and prepare the training,
validation, and test splits.

Activities: - Download the medicinal leaf dataset from Hugging Face. -
Load the original dataset configuration. - Inspect image dimensions,
formats, and labels. - Identify corrupted images. - Map integer labels
to leaf categories. - Create training, validation, and test CSV files.

Dataset summary: - 1,380 images. - Six classification categories. - 966
training images. - 207 validation images. - 207 test images. - No
corrupted images identified during initial inspection.

Key concepts: - Dataset exploration. - Class labels and class mapping. -
Training, validation, and test splits. - Data integrity.

### Phase 3: Understanding CNN Fundamentals

**Objective:** Understand how convolutional neural networks process and
classify images.

Topics covered: 1. Image representation and tensors. 2. Channels,
height, and width. 3. Convolution operations. 4. Kernels and filters. 5.
Feature maps. 6. Stride and padding. 7. Output dimension calculations.
8. ReLU activation. 9. Max pooling. 10. Flattening and fully connected
layers. 11. Logits and Softmax. 12. CrossEntropyLoss.

Key concepts: - How CNNs extract visual features. - How convolution
filters identify patterns. - How feature maps evolve through a
network. - How CNNs transform images into class predictions.

### Phase 4: Image Preprocessing and Data Preparation

**Objective:** Prepare images for CNN training.

Activities: - Resize images to 128 × 128. - Convert images into PyTorch
tensors. - Normalize image pixel values. - Apply image
transformations. - Configure separate transformations for training,
validation, and testing.

Techniques explored: - Resize. - ToTensor. - Normalize. - Random
horizontal flip. - Random vertical flip. - Random rotation. - Color
jitter.

Key concepts: - Image normalization. - Data augmentation. - Training
versus inference transformations. - PyTorch Dataset and DataLoader.

### Phase 5: Building and Training the First CNN

**Objective:** Develop a custom CNN architecture and train it using the
medicinal leaf dataset.

Architecture:

``` text
Input Image (3 × 128 × 128)
          |
     Conv2D (32)
          |
         ReLU
          |
      Max Pool
          |
     Conv2D (64)
          |
         ReLU
          |
      Max Pool
          |
    Conv2D (128)
          |
         ReLU
          |
      Max Pool
          |
 Adaptive Average Pooling
          |
       Flatten
          |
    Fully Connected
          |
      6 Outputs
```

Training configuration:

  Parameter        Value
  ---------------- ------------------
  Image size       128 × 128
  Batch size       32
  Optimizer        Adam
  Learning rate    0.001
  Loss function    CrossEntropyLoss
  Epochs           15
  Output classes   6

Activities: - Implement the SimpleCNN architecture. - Create a custom
LeafDataset class. - Configure PyTorch DataLoaders. - Implement the
training loop. - Implement the evaluation loop. - Save the best model
checkpoint. - Visualize training and validation loss and accuracy.

Key concepts: - Forward propagation. - Loss calculation. -
Backpropagation. - Gradient computation. - Optimizer updates. - Model
checkpoints.

### Phase 6: Understanding Backpropagation and Optimization

**Objective:** Understand how neural networks learn from their
prediction errors.

Topics covered: - Forward propagation. - Loss functions. - Derivatives
and the chain rule. - Backpropagation. - Gradient descent. - Learning
rates. - Adam optimizer. - PyTorch autograd. - Gradient accumulation and
optimizer updates.

Key concepts: - How model weights are updated. - How gradients are
calculated. - How the learning rate influences training. - How
optimization reduces prediction errors.

### Phase 7: Model Evaluation and Performance Analysis

**Objective:** Evaluate the initial CNN and understand its
classification performance.

Metrics explored: - Accuracy. - Precision. - Recall. - F1-score. - Macro
F1-score. - Confusion matrix. - True Positives (TP). - True Negatives
(TN). - False Positives (FP). - False Negatives (FN). - ROC curves. -
ROC-AUC.

Initial CNN results:

  Metric            Result
  --------------- --------
  Test Accuracy     89.37%
  Macro ROC-AUC     0.9994

Initial classification observations:

The initial model showed classification challenges involving Neem Leaf.
The most common misclassifications involved Neem Leaf predicted as Curry
Leaf or Mint Leaf.

This analysis helped identify the classes that needed improvement and
motivated the next phase of experimentation.

### Phase 8: Improving CNN Performance Through Experiments

**Objective:** Experiment with model configurations and identify
improvements in validation performance.

The experiments used validation Macro F1 as the primary model-selection
metric.

#### Experiment 1: Learning Rate Optimization

Learning rates evaluated: 0.001, 0.0001, and 0.01.

  Learning Rate     Best Validation Macro F1   Best Epoch
  --------------- -------------------------- ------------
  0.001                               94.26%            4
  0.0001                              90.66%           12
  0.01                                 4.82%            2

**Observation:** A learning rate of 0.001 produced the best result. A
learning rate of 0.01 was too aggressive for this configuration.

#### Experiment 2: Batch Size Optimization

Batch sizes evaluated: 16, 32, and 64.

  Batch Size     Best Validation Macro F1   Best Epoch
  ------------ -------------------------- ------------
  16                               94.27%           15
  32                               95.66%           13
  64                               95.17%           13

**Observation:** Batch size 32 provided the best validation Macro F1.

#### Experiment 3: CNN Architecture Comparison

  Model         Parameters   Best Validation Macro F1
  ----------- ------------ --------------------------
  SimpleCNN        356,294                     95.66%
  DeeperCNN        913,606                     95.63%
  WiderCNN         896,006                     95.12%

**Observation:** - SimpleCNN achieved the highest validation Macro F1. -
DeeperCNN achieved nearly identical performance with substantially more
parameters. - WiderCNN showed closer training and validation curves, but
its validation Macro F1 was lower.

The experiment demonstrated that increasing network depth or width does
not necessarily improve model performance.

#### Experiment 4: Regularization

This optional experiment was intentionally skipped.

#### Experiment 5: Data Augmentation

Three configurations were compared: 1. Baseline: Resize and
normalization. 2. Moderate augmentation: Horizontal flip, vertical flip,
and rotation. 3. Strong augmentation: Random resized crop, flips,
rotation, and ColorJitter.

  Configuration     Best Validation Macro F1   Best Epoch
  --------------- -------------------------- ------------
  Baseline                            97.13%           14
  Moderate                            96.59%            6
  Strong                              95.20%           13

**Observation:** The baseline transformation performed best. Stronger
augmentation did not improve performance and may have altered important
visual characteristics of the leaf images.

This demonstrated that more augmentation is not always better,
particularly with small datasets and visually distinctive features.

#### Phase 8: Final CNN Test Results

The best baseline checkpoint was selected for final evaluation.

  Metric              Result
  ----------------- --------
  Test Accuracy       96.14%
  Macro Precision     96.69%
  Macro Recall        96.19%
  Macro F1-score      96.16%
  Macro ROC-AUC       0.9996

Final classification report:

  Class                    Precision    Recall   F1-score
  ---------------------- ----------- --------- ----------
  Arjun Leaf                 100.00%   100.00%    100.00%
  Curry Leaf                  82.93%   100.00%     90.67%
  Marsh Pennywort Leaf        97.22%   100.00%     98.59%
  Mint Leaf                  100.00%    94.29%     97.06%
  Neem Leaf                  100.00%    82.86%     90.62%
  Rubble Leaf                100.00%   100.00%    100.00%

**Key observation:** The custom CNN improved test accuracy from 89.37%
to 96.14%, an improvement of 6.77 percentage points. The number of
incorrect test predictions decreased from 22 to 8.

### Phase 9: Transfer Learning Using ResNet50

**Objective:** Apply transfer learning using a ResNet50 model pretrained
on ImageNet1K and compare its performance against the custom CNN.

#### 9.1 Understanding ResNet50 and Transfer Learning

Topics covered: - Transfer learning. - ImageNet pretraining. - ResNet50
architecture. - Residual connections. - Skip connections. - Feature
extraction. - Fine-tuning. - Frozen and trainable parameters.

Two transfer-learning approaches were explored: 1. Feature extraction:
Freeze the pretrained backbone and train the new classification layer.
2. Fine-tuning: Unfreeze selected pretrained layers and adapt them to
the target dataset.

#### 9.2 Dataset Preparation for ResNet50

ResNet50 requires different input preprocessing compared with the custom
CNN.

  Parameter            Value
  -------------------- --------------------------------------
  Image size           224 × 224
  Pretrained weights   ImageNet1K V2
  Batch size           32
  Normalization        ImageNet mean and standard deviation
  Output classes       6

The pretrained ResNet50 transformations were used to ensure
compatibility with the model's expected input distribution.

#### 9.3 Feature Extraction

The ResNet50 backbone was frozen, and a new fully connected
classification layer was created for six leaf categories.

Activities: - Load pretrained ResNet50. - Freeze the backbone
parameters. - Replace the final classification layer. - Train only the
new classifier. - Evaluate validation performance. - Save the best
checkpoint.

**Observation:** The model achieved 100% validation accuracy and 100%
validation Macro F1 in the feature-extraction experiment. Validation
loss continued decreasing throughout training.

#### 9.4 Fine-Tuning ResNet50

The next experiment involved unfreezing the final ResNet50 block
(`layer4`) while retaining the pretrained weights in the earlier layers.

Training configuration: - Trainable layers: `layer4` and `fc`. - Lower
learning rate for pretrained layers. - Higher learning rate for the
newly initialized classifier. - Batch normalization running statistics
kept in evaluation mode.

This approach allowed the model to adapt deeper visual representations
to the medicinal leaf dataset while preserving useful pretrained
features.

#### 9.5 Final ResNet50 Evaluation and Model Comparison

The final evaluation compares: - SimpleCNN trained from scratch. -
ResNet50 using feature extraction. - ResNet50 using fine-tuning.

Metrics: - Test accuracy. - Macro precision. - Macro recall. - Macro
F1-score. - Macro ROC-AUC. - Confusion matrix.

**Final numerical comparison to be added after completing the ResNet50
test-set evaluation.**

  -----------------------------------------------------------------------
  Model               Test Accuracy           Macro F1      Macro ROC-AUC
  -------------- ------------------ ------------------ ------------------
  SimpleCNN                  96.14%             96.16%             0.9996

  ResNet50           To be recorded     To be recorded     To be recorded
  Feature                                              
  Extraction                                           

  ResNet50           To be recorded     To be recorded     To be recorded
  Fine-Tuning                                          
  -----------------------------------------------------------------------

## 6. Key Learnings and Conclusions

This project provided practical experience with the complete deep
learning workflow, from dataset preparation to model evaluation and
transfer learning.

### CNN Fundamentals

-   Understood convolution operations, filters, feature maps, pooling,
    and activation functions.
-   Learned how CNNs progressively extract visual features.
-   Implemented forward propagation and backpropagation using PyTorch.

### Model Training and Optimization

-   Understood the influence of learning rate and batch size.
-   Compared different CNN architectures.
-   Learned how to monitor training and validation performance.
-   Explored the impact of data augmentation.

### Model Evaluation

-   Implemented multiclass classification metrics.
-   Interpreted confusion matrices and per-class performance.
-   Understood the differences between accuracy, F1-score, and ROC-AUC.
-   Used validation metrics for model selection.

### Transfer Learning

-   Understood how pretrained models reuse previously learned visual
    representations.
-   Implemented feature extraction and fine-tuning.
-   Explored residual connections in ResNet50.
-   Learned why transfer learning can be especially effective when
    training data is limited.

### Most Important Takeaway

A deeper or larger model does not automatically produce better results.

The experiments demonstrated that architecture, initialization, training
data, preprocessing, optimization, and model selection all influence
performance.

Transfer learning provides a significant advantage for smaller datasets
because pretrained models already contain useful visual representations
that can be adapted to new classification problems.

## 7. Running the Project

### Option 1: Run Locally

Clone the repository:

``` bash
git clone https://github.com/YOUR_USERNAME/cnn-image-classification.git
cd cnn-image-classification
```

Create and activate a Conda environment:

``` bash
conda create -n cnn-project python=3.11
conda activate cnn-project
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Launch Jupyter:

``` bash
jupyter notebook
```

Open the required notebook from the `notebooks` directory.

### Option 2: Run Using Google Colab

Open [Google Colab](https://colab.research.google.com/).

Clone the repository:

``` python
!git clone https://github.com/YOUR_USERNAME/cnn-image-classification.git
%cd /content/cnn-image-classification
```

Install dependencies:

``` python
!pip install -r requirements.txt
```

Configure the Python import path:

``` python
import sys
from pathlib import Path

PROJECT_ROOT = Path("/content/cnn-image-classification")
sys.path.insert(0, str(PROJECT_ROOT))
```

Import project classes:

``` python
from src.data.leaf_dataset import LeafDataset
from src.models.simple_cnn import SimpleCNN
```

Connect Google Drive for datasets and model checkpoints:

``` python
from google.colab import drive
drive.mount("/content/drive")
```

Select GPU using **Runtime → Change runtime type → T4 GPU** (if
available).

Verify GPU availability:

``` python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

## 8. Future Improvements

Potential extensions to this project include: - Evaluate additional
pretrained architectures such as EfficientNet and DenseNet. - Compare
different ResNet variants. - Perform systematic hyperparameter
optimization. - Explore learning-rate schedulers. - Add Grad-CAM for
visual model explainability. - Investigate misclassified leaf images. -
Evaluate model robustness using external leaf images. - Build an
interactive image-classification application using Streamlit or
Gradio. - Deploy the trained model as an inference service. - Explore
model quantization and inference optimization.

## 9. Acknowledgments

-   Dataset: [Project-AgML -- Medicinal Leaf Species
    Classification](https://huggingface.co/datasets/Project-AgML/medicinal_leaf_species_classification)
-   Deep learning framework: [PyTorch](https://pytorch.org/)
-   Pretrained architecture: [ResNet --
    TorchVision](https://pytorch.org/vision/stable/models/resnet.html)
-   Execution environment: [Google
    Colab](https://colab.research.google.com/)

**Dataset License:** CC BY 4.0. Please retain appropriate attribution to
the original dataset and review its license terms when redistributing
the dataset or derived materials.
