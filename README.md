# Brain Tumor Detection and Classification Using Deep Learning

A Python deep-learning project that classifies brain MRI images into four categories using **transfer learning with VGG16**. The implementation is provided as a Google Colab/Jupyter notebook (`Brain.ipynb`) and uses TensorFlow/Keras, Pillow, NumPy, Matplotlib, Seaborn, and scikit-learn.

> **Important:** This project is an academic prototype for learning and demonstration. It is not a medical device and must not be used as a substitute for diagnosis or clinical advice.

## Project Overview

The notebook implements the following workflow:

1. Mount Google Drive in Google Colab.
2. Read MRI images from class-wise training and testing folders.
3. Shuffle image paths and labels.
4. Resize images to **128 × 128** pixels.
5. Apply random brightness and contrast augmentation during image loading.
6. Encode class labels as integers.
7. Build a VGG16-based model using ImageNet pretrained weights.
8. Freeze the VGG16 base initially and unfreeze its last three layers.
9. Add a classification head: `Flatten → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.2) → Dense(Softmax)`.
10. Train with Adam (`learning_rate=0.0001`) and sparse categorical cross-entropy for **5 epochs**, using a batch size of **20**.
11. Evaluate predictions using a classification report, confusion matrix, and multi-class ROC curves.
12. Save and reload the trained model as `model.h5`.
13. Predict the class and confidence score for an individual MRI image.

## Classes

The notebook expects four class folders. The report associated with this project identifies these categories:

- `glioma`
- `meningioma`
- `pituitary`
- `notumor` (no tumour)

The folder names in your dataset must match the labels used by the notebook.

## Repository Structure

A suggested layout for the GitHub repository:

```text
Brain-tumor-Detection/
├── Brain.ipynb
├── README.md
├── .gitignore
├── requirements.txt              # Optional: add your tested package versions
├── results/                      # Optional: saved evaluation plots
│   ├── training_history.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
└── docs/                         # Optional: project report
    └── project_report.pdf
```

The MRI dataset and generated model file are not required in the repository. Keep the dataset in Google Drive or another suitable storage location.

## Dataset Setup

The notebook currently uses these Google Drive paths:

```text
/content/drive/MyDrive/Brain/Training
/content/drive/MyDrive/Brain/Testing
```

Arrange the dataset in class-wise subfolders:

```text
Brain/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

If your dataset is stored elsewhere, update `train_dir` and `test_dir` in the dataset-loading cell of `Brain.ipynb`.

## Run in Google Colab

1. Upload or push `Brain.ipynb` to your GitHub repository.
2. Open the notebook in Google Colab.
3. Put the MRI dataset in the Google Drive folder structure shown above.
4. Run the notebook cells in order.
5. Allow the notebook to mount Google Drive when prompted.
6. The notebook loads the data, trains the model, displays evaluation outputs, and saves `model.h5` in the current Colab working directory.
7. Run the final prediction cell with the path to an MRI image you want to test.

You can open the notebook directly in Colab using the badge below (update the GitHub URL if your repository name or branch changes):

[![Open In Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suryapratapsingh009/Brain-tumor-Detection/blob/main/Brain.ipynb)

## Run Locally (Optional)

Create and activate a virtual environment, then install the required libraries:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install tensorflow numpy Pillow matplotlib seaborn scikit-learn jupyter
```

Open the notebook:

```bash
jupyter notebook Brain.ipynb
```

For local execution, change the Google Colab Drive paths to valid local dataset paths and remove or adapt the `google.colab` Drive-mount cell. A compatible TensorFlow installation and sufficient memory are required.

## Example: Single-Image Prediction

The notebook defines `detect_and_display()` to display an MRI image with the predicted class and confidence:

```python
image_path = "/path/to/your/mri_image.jpg"
detect_and_display(image_path, model)
```

The function in the current notebook accepts `img_path` and `model` (with an optional `image_size=128`).

## Evaluation

The notebook generates:

- Training accuracy and loss plot
- Classification report (precision, recall, F1-score)
- Confusion matrix
- One-vs-rest ROC curves and AUC values

Metrics depend on the dataset, its split, preprocessing, class mapping, and training run. Use the outputs produced by your own execution when reporting results.

## Important Implementation Checks

Before relying on the reported metrics or predictions, review these points in the current notebook:

1. **Consistent class-index mapping:** `encode_label()` uses the order returned by `os.listdir(train_dir)`, while `detect_and_display()` uses a separately hard-coded `class_labels` list. These orders may differ. Define one explicit, saved class-to-index mapping and use it for training, evaluation, and inference.
2. **Test preprocessing:** `open_images()` applies random brightness and contrast changes and is also used for test images. For reproducible evaluation, use deterministic preprocessing (resize and normalization only) on the test set.
3. **Training steps:** `steps = int(len(train_paths) / batch_size)` uses floor division, so the final partial batch may be omitted in each epoch. Consider using `math.ceil()` or a generator configuration that includes all samples.
4. **Model artifact:** `model.h5` is saved to the notebook's current working directory. Download it or save it to a persistent Drive location if it must remain available after the Colab session ends.

## Technologies Used

- **Python** — project programming language
- **TensorFlow / Keras** — deep-learning model and training
- **VGG16** — ImageNet-pretrained convolutional neural network
- **NumPy** — numerical operations and image arrays
- **Pillow (PIL)** — image loading and brightness/contrast augmentation
- **Matplotlib / Seaborn** — plots and confusion-matrix visualisation
- **scikit-learn** — shuffling, classification metrics, confusion matrix, ROC and AUC
- **Google Colab / Google Drive** — notebook execution and dataset storage

## Future Improvements

- Use a fixed class-index mapping throughout the full pipeline.
- Separate training augmentation from deterministic validation/test preprocessing.
- Add a validation split and callbacks such as early stopping and model checkpointing.
- Save the class mapping alongside the trained model.
- Add explainability visualisations such as Grad-CAM.
- Test generalisation on independent datasets from different scanners and institutions.
- Consider a simple web interface only after validating the model carefully.

## Author / Project

**Project:** Brain Tumor Detection and Classification Using Deep Learning  
**Author / GitHub:** [suryapratapsingh009](https://github.com/suryapratapsingh009)  
**Repository:** [suryapratapsingh009/Brain-tumor-Detection](https://github.com/suryapratapsingh009/Brain-tumor-Detection)

---

If you use or extend this project, please cite the original dataset and relevant libraries/papers, and clearly distinguish experimental results from clinically validated performance.
