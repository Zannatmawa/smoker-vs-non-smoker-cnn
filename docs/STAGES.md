# Stage-by-stage guide

Run commands from the project root. "Expected output" describes the form of the output; the numbers come from your own run.

| Stage | Code | Command |
|---|---|---|
| 1 Download and validation | `data_preprocessing.py`: `extract_zip`, `scan_dataset`, `group_duplicates` | `python src/data_preprocessing.py --zip FILE.zip --review` |
| 2 Preprocessing and visuals | `decode_image`, `resize_image`, `normalize`, `plot_*` | (same command) |
| 3 Split and augmentation | `split_dataset`; `train.py`: `make_augmenter` | (same command) |
| 4 Custom CNN | `train.py`: `build_cnn` | |
| 5 CNN training | `train.py`: `fit`, `train_model` | `python src/train.py --model cnn` |
| 6 Transfer learning | `train.py`: `build_mobilenetv2` | `python src/train.py --model mobilenetv2` |
| 7 Evaluation and comparison | `evaluate.py` | `python src/evaluate.py` |
| 8 Grad-CAM | `predict.py`: `gradcam` | (made by stage 7) |
| 9 Prediction | `predict.py` | `python src/predict.py IMAGE` |
| 10 Web app | `app/streamlit_app.py` | `streamlit run app/streamlit_app.py` |
| 11 GitHub | README, .gitignore | see below |

## Stages 1–3: data
**Does:** extracts, labels, decodes every file, removes exact copies, groups near-duplicates, splits, copies and plots.
**Expected output:** file counts per class, a cleaning report, a split table; `results/dataset_report.txt`, `splits.csv`, `dataset_distribution.png`, `sample_images.png`.
**Check labels by hand:** with `--review`, open `results/label_review/` and look through the sheets. Code cannot tell whether a label is truly correct. Move wrongly labelled originals to the other class folder, note it in the README and run again. If file names carry the label, move and rename them.
| Error | Fix |
|---|---|
| `No images found` | Check that the ZIP was extracted into `dataset/original_dataset` |
| `no recognisable label` | Arrange images into `Smoking` and `NotSmoking` folders |
| Count warning | Re-download; if it persists, report the real counts |
| `BadZipFile` | The download is incomplete or is another archive type; extract it manually |

## Stages 4–6: models
**Does:** builds both networks, trains on augmented training batches, watches validation loss, saves the best version.
**Expected output:** a model summary, one progress line per epoch with `accuracy`, `loss`, `val_accuracy`, `val_loss`; two `.keras` files, `history_*.json`, `training_info.json`.
| Error | Fix |
|---|---|
| Very slow | Select a GPU runtime in Colab |
| `ResourceExhaustedError` | Lower `BATCH_SIZE` to 16 and report the change |
| ImageNet weights download fails | Check the internet connection, then rerun |
| Accuracy stays near 0.5 | Check labels and sample images; try learning rate 3e-4 for the CNN |

## Stages 7–8: evaluation and Grad-CAM
**Does:** scores both models on the test split, draws curves and confusion matrices, fills the README results table, saves sample predictions and heatmaps.
**Expected output:** a two-row comparison table and classification reports; files in `results/`.
**Common errors:** `No trained models found` → train first. `training_info.json` missing → train with these scripts.

**Reading Grad-CAM:** it takes the last convolutional feature maps, weights each by how strongly it pushes toward the predicted class, and overlays the result. Red areas had more influence. Ask: is the heat on the cigarette, hand or mouth, or on the background? Write what you actually see, including failures. A heatmap is coarse and is not proof of reasoning.

## Stages 9–10: prediction and app
**Does:** applies the same RGB → 224×224 → 0–1 steps and returns the class and score.
**Expected output:** `Prediction: <class> (confidence <percent>)`; the app opens at http://localhost:8501.
| Error | Fix |
|---|---|
| `No trained model` | Copy the `.keras` files into `models/` |
| Model fails to load | Install the TensorFlow version in `results/environment.txt` |
| `ModuleNotFoundError` | Activate the virtual environment and install requirements |

## Stage 11: GitHub
Create an empty **public** repository named `smoker-vs-non-smoker-cnn` on github.com (no README or license), then:
```bash
git init
git add .
git status                 # confirm: no dataset images, ZIP or .keras files
git commit -m "Smoker vs non-smoker CNN project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/smoker-vs-non-smoker-cnn.git
git push -u origin main
```
- GitHub rejects files over 100 MB. Upload models under Releases → Draft a new release.
- `.gitignore` does not remove files already committed. Use `git rm --cached PATH`.
- Password sign-in does not work for pushing; use a personal access token or GitHub Desktop.
- The figures in `results/` show dataset photos of real people. Credit the dataset, and remove any image you are not comfortable publishing.

## Viva notes
- **Overfitting:** training score keeps improving while validation gets worse. Remedies: augmentation, dropout, early stopping, more data.
- **Underfitting:** both training and validation scores are poor. Remedies: larger model, longer training, better learning rate.
- **Generalization:** performance on images never seen in training; the test set estimates it.
- **Why a validation set?** It guides learning rate, stopping and model choice, so the test set stays unbiased.
- **Why split before augmenting?** Otherwise versions of one picture could be in both train and test.
- **Why sigmoid and binary crossentropy?** One output between 0 and 1 for two classes, penalising confident mistakes.
- **Why ReLU?** Adds non-linearity and trains quickly.
- **Why transfer learning?** Features learned from ImageNet can help with small datasets. Whether it helps here is decided by your measured results.
