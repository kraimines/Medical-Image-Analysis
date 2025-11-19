# Medical Image Analysis for Cancer Detection

This project demonstrates a deep learning approach to cancer detection by combining medical imaging and tabular metadata. It uses a multi-input neural network built with Keras and TensorFlow to classify skin lesions from the ISIC 2024 Challenge dataset.

## Overview

The goal of this project is to build a robust model that leverages both visual information from lesion images and clinical metadata (e.g., age, sex, anatomical site) to improve predictive accuracy. The notebook covers the entire machine learning pipeline, from data loading and preprocessing to model training, evaluation, and inference.

## Features

-   **Multi-Input Model**: A neural network that processes image and tabular data through separate branches before combining them for a final prediction.
-   **Image Branch**: Utilizes a pre-trained `EfficientNetV2` backbone from KerasCV for powerful feature extraction from images.
-   **Tabular Branch**: Employs a `keras.utils.FeatureSpace` to preprocess and encode categorical and numerical metadata efficiently.
-   **Efficient Data Handling**: Implements `tf.data.Dataset` for a highly efficient and parallelized data loading pipeline.
-   **Data Augmentation**: Applies on-the-fly image augmentations like `RandomCutout` and `RandomFlip` using KerasCV to improve model generalization.
-   **Class Imbalance Management**: Addresses class imbalance in the dataset through both upsampling/downsampling of data and the use of class weights during training.
-   **Cross-Validation**: Uses `StratifiedGroupKFold` to ensure a robust validation strategy that respects patient-level data grouping.
-   **Inference Pipeline**: Includes a complete workflow for making predictions on new, unseen images and their corresponding metadata.

## How to Use

1.  **Setup**:
    -   Ensure you have Python and the necessary libraries installed. You can install them using pip:
        ```sh
        pip install tensorflow keras keras-cv pandas numpy opencv-python matplotlib h5py scikit-learn
        ```
2.  **Dataset**:
    -   Download the ISIC 2024 Challenge dataset. The notebook expects the following files:
        -   `train-metadata.csv`
        -   `test-metadata.csv`
        -   `train-image.hdf5`
        -   `test-image.hdf5`
    -   Update the `BASE_PATH` variable in the notebook to point to the directory containing the dataset.
3.  **Run the Notebook**:
    -   Open and run the [Medical Image Analysis.ipynb](Medical%20Image%20Analysis.ipynb) notebook in a Jupyter environment. The notebook will guide you through all the steps, from data exploration to model training and evaluation.

## Model Architecture

The model consists of two main branches:

1.  **Image Branch**: An `EfficientNetV2` backbone processes the input images (`128x128x3`). The output is passed through a `GlobalAveragePooling2D` layer.
2.  **Tabular Branch**: A simple Multi-Layer Perceptron (MLP) with `Dense` layers processes the preprocessed tabular features.
3.  **Concatenation**: The outputs from both branches are concatenated and passed to a final `Dense` layer with a sigmoid activation function to produce the probability of malignancy.
