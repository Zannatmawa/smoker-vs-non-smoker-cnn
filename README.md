# Smoker vs Non-Smoker Image Classification Using Convolutional Neural Network (CNN)

A Digital Image Processing group project: binary classification of **visible smoking activity** in photographs.

> The model classifies what is visible in one image. It does **not** determine whether a person is a habitual smoker.

## Objectives
1. Build a clean image-processing pipeline (validation, duplicate detection, resizing, normalization, augmentation).
2. Train a custom CNN from scratch.
3. Compare it with MobileNetV2 transfer learning on the same split.
4. Evaluate on unseen test images and interpret predictions with Grad-CAM.
5. Provide a Streamlit prediction interface.

## Dataset
| Item | Value |
|---|---|
| Name | Dataset containing smoking and not-smoking images (smoker vs non-smoker) |
| Author | Ali Khan |
| Published | 18 July 2020, Version 1 |
| Source | https://data.mendeley.com/datasets/7b52hhzs3r/1 |
| DOI | 10.17632/7b52hhzs3r.1 |
| License | CC BY 4.0 |
| Stated size | 2,400 images: 1,200 smoking, 1,200 not smoking |

The not-smoking class deliberately includes similar gestures (drinking water, using an inhaler, holding a phone). The images were collected through search engines.

**Citation:** Khan, Ali (2020), "Dataset containing smoking and not-smoking images (smoker vs non-smoker)", Mendeley Data, V1, doi: 10.17632/7b52hhzs3r.1

### Download
1. Open the dataset page and click **Download All**.
2. Keep the ZIP file. Do not rename the files inside it.
3. Run `python src/data_preprocessing.py --zip path/to/file.zip`, or upload the ZIP in the notebook.

The loader accepts class folders (`Smoking`, `NotSmoking` and common variants) or file names beginning with `smoking` / `notsmoking`. If the layout differs, create `dataset/original_dataset/Smoking/` and `.../NotSmoking/`, copy the images in, and run without `--zip`.

**If the page or URL changes:** search the DOI at https://doi.org/10.17632/7b52hhzs3r.1 or search the dataset title on Mendeley Data. If you must use a mirror or a different dataset, state that in this README with its own citation and license. Note that `10.17632/j45dj8bgfc.1` is a *different* dataset (1,120 images) by the same author.

## Technologies
Python, TensorFlow/Keras, OpenCV, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, Google Colab, Streamlit, Git/GitHub.

## Folder structure
```
smoker-vs-non-smoker-cnn/
├── dataset/{original_dataset, split_dataset/{train,val,test}/{Smoking,NotSmoking}}
├── notebooks/smoker_classification.ipynb
├── src/{data_preprocessing.py, train.py, evaluate.py, predict.py}
├── app/streamlit_app.py
├── models/     # trained .keras files (not committed)
├── results/    # figures and reports, created by the scripts
├── docs/STAGES.md   # stage-by-stage guide and viva notes
├── requirements.txt, README.md, .gitignore, LICENSE
```

## Image preprocessing
| Operation | Why |
|---|---|
| Loading and validation | Only decodable images reach the model |
| Corrupted image detection | A broken file would crash training |
| Exact duplicate removal (SHA-256 of pixels) | Copies give some pictures extra weight |
| Near-duplicate grouping (pHash, also mirrored) | Similar pictures must not appear in both train and test |
| BGR to RGB | OpenCV and TensorFlow use different channel order |
| Resize to 224 × 224 | The network needs a fixed input size |
| Normalize to 0–1 | Stable, faster training |
| Visualization and class distribution | Spot wrong labels and imbalance |
| Augmentation (training only) | Flip, rotation, zoom, shift, brightness reduce overfitting |

## Dataset splitting
70% train, 15% validation, 15% test, seed 42, stratified by class. A near-duplicate group is always kept in one split. Augmentation is applied in memory to training batches only. `results/splits.csv` records the split. Proportions can differ slightly from 70/15/15 because groups are not broken up.

## Custom CNN
| Layer | Output | Purpose |
|---|---|---|
| Input | 224×224×3 | RGB image, values 0–1 |
| Conv 32, BatchNorm, ReLU, MaxPool | 112×112×32 | Edges and colors |
| Conv 64, BatchNorm, ReLU, MaxPool | 56×56×64 | Textures and corners |
| Conv 128, BatchNorm, ReLU, MaxPool | 28×28×128 | Object parts |
| Conv 128, BatchNorm, ReLU, MaxPool | 14×14×128 | Larger patterns |
| GlobalAveragePooling | 128 | One value per filter, far fewer weights than Flatten |
| Dense 128, ReLU | 128 | Combines features |
| Dropout 0.5 | 128 | Reduces overfitting |
| Dense 1, sigmoid | 1 | Score for "Smoking" |

## MobileNetV2
Input (0–1) → Rescaling to −1…1 → MobileNetV2 (ImageNet weights) → GlobalAveragePooling → Dropout 0.3 → Dense 1 sigmoid. Phase 1 trains the new head with the base frozen; phase 2 fine-tunes the last 30 layers (BatchNorm stays frozen).

## Training configuration
| Setting | Value |
|---|---|
| Optimizer | Adam (1e-3; 1e-5 for fine-tuning) |
| Loss / metric | Binary crossentropy / accuracy |
| Batch size | 32 |
| Maximum epochs | CNN 30; MobileNetV2 10 + 15 |
| Callbacks | EarlyStopping (patience 6), ModelCheckpoint (best val_loss), ReduceLROnPlateau (×0.5, patience 3) |

## Evaluation metrics
Smoking is the positive class. **TP**: smoking predicted as smoking. **TN**: not smoking predicted as not smoking. **FP**: not smoking predicted as smoking. **FN**: smoking predicted as not smoking. Accuracy = (TP+TN)/all, Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean of precision and recall.

## Experimental results
<!-- RESULTS_START -->
Not generated yet. Run `python src/train.py` and then `python src/evaluate.py`.
<!-- RESULTS_END -->

The figures below appear after you run the scripts and commit `results/`.

### Dataset
![Distribution](results/dataset_distribution.png)
![Samples](results/sample_images.png)

### Accuracy and loss
![Accuracy and loss](results/accuracy_loss.png)

### Confusion matrix
![Confusion matrix](results/confusion_matrix.png)

### Grad-CAM
![Grad-CAM](results/gradcam_visualization.png)

### Sample predictions
![Predictions](results/sample_predictions.png)

### Streamlit screenshot
After running the app, save your screenshot as `results/app_screenshot.png`, then add `![App](results/app_screenshot.png)` here.

## Installation
Use Python 3.10–3.12 (check TensorFlow's install page for newer versions).
```bash
git clone https://github.com/YOUR_USERNAME/smoker-vs-non-smoker-cnn.git
cd smoker-vs-non-smoker-cnn
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the notebook (Google Colab, recommended)
1. Upload `notebooks/smoker_classification.ipynb` to https://colab.research.google.com.
2. Runtime → Change runtime type → GPU.
3. Run all cells; upload the project ZIP and dataset ZIP when asked.
4. Download the outputs ZIP made by the last cell and unzip it into your project folder.

## Run locally
```bash
python src/data_preprocessing.py --zip path/to/dataset.zip --review   # prepare
python src/train.py                                                   # train both
python src/evaluate.py                                                # evaluate
python src/predict.py path/to/image.jpg                               # one image
streamlit run app/streamlit_app.py                                    # web app
```
A model trained in Colab should be opened with the same TensorFlow version, listed in `results/environment.txt`.

## Trained models
Model files are not committed. Upload them as assets of a GitHub **Release**, and put them in `models/` after cloning.

## Limitations
- Small dataset gathered from web searches; it may not represent real cameras, lighting, ages or skin tones.
- Cigarettes are small and may be nearly invisible after resizing to 224 × 224.
- The model may learn shortcuts (pose, background, image style) instead of the cigarette. Check Grad-CAM.
- Resizing stretches non-square images.
- pHash does not catch every near-duplicate (for example, heavy crops).
- One random split; scores would vary with another split.
- Only two classes: an unrelated picture (a landscape) still receives one of them.
- The license of the dataset is stated by its publisher; original photographers of web-collected images are unknown.

## Future improvements
Cigarette detection with bounding boxes (object detection), higher input resolution, cross-validation, an independent test set, score calibration, an "uncertain" answer, TensorFlow Lite deployment.

## References
1. Khan, A. (2020). Dataset, doi:10.17632/7b52hhzs3r.1.
2. Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR. arXiv:1801.04381.
3. Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV. arXiv:1610.02391.
4. Keras documentation: https://keras.io

## Group members
| Name | Student ID | Contribution |
|---|---|---|
| [Name 1] | [ID] | [Task] |
| [Name 2] | [ID] | [Task] |
| [Name 3] | [ID] | [Task] |

Course: [Course code and name] · Instructor: [Instructor name]
