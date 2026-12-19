# Pneumonia classification and explanation

WQF7009 Assignment 3. The numbered layout, three model families, Grad-CAM and LIME follow Khor Yin Loon’s supplied Assignment 3 example. This reimplementation trains fresh models and uses NORMAL = 0 and PNEUMONIA = 1 throughout. It explains the predicted class using signed logits for Grad-CAM and that same class’s probability for LIME.

## Setup

Use Python 3.10–3.12. From this directory:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Unpack the directory containing `train/`, `val/`, and `test/` as `SourceCode/chest_xray/`, or use `--data /path/to/chest_xray` on each command. Each split must contain `NORMAL/` and `PNEUMONIA/`. The first VGG16 training run needs the torchvision ImageNet weights cached or downloadable. The pretrained VGG16 and full fine-tuning are memory-intensive. For low-memory runs, start the VGG16 and explanation commands with a suitable device, lower training `--batch-size`, or use `--device cpu`.

## Run in order

```sh
python 01_logistic_regression.py
python 02_custom_cnn.py
python 03_vgg_cnn.py
python 04_gradcam.py
python 05_lime_explainer.py
```

Both notebooks contain the class-specific XAI implementation and display the completed experiment’s saved panels by default. To regenerate the explanations, set REGENERATE = True and run all cells with the project environment selected as the Jupyter kernel. Install ipykernel in that environment if needed. CUDA is preferred when available, followed by Apple MPS and CPU. Seed 42 is the default. The logistic baseline materializes its training features in memory (roughly 2 GB for the original and augmented float32 data). All models use the supplied split directories. The loader records unreadable images and exact equal-size grayscale pixel duplicates, retaining test before validation before training. Distinct views of the same patient and near duplicates require a separate audit. The original validation set is very small, so its checkpoint choices may be unstable. A run can produce different scores from the supplied example.

## Outputs for the report

| Location under outputs | Evidence |
|---|---|
| split_counts.json, split_manifest.csv, excluded.csv | Actual counts, paths, label mapping and exclusions |
| logistic_regression/, custom_cnn/, vgg16/ | Model, metrics, test predictions and confusion matrix |
| custom_cnn/ and vgg16/ | Training history, loss plot and selected checkpoint configuration |
| xai/cases.csv | Shared case register. Uses the first filename-sorted test example available for each outcome TP, TN, FP and FN |
| xai/gradcam_*.png, xai/lime_*.png | Class-specific Grad-CAM and six-panel signed LIME explanations for the same images |

The report uses the independently generated metrics and XAI panels. The completed run retained 5,824 unique images, including 618 test images. Logistic regression achieved 0.7359 weighted F1, the custom CNN 0.8441, and VGG16 0.8581. Both CNNs ran on Apple MPS. The custom CNN selected epoch 18 and VGG16 selected epoch 5. The archive includes the small evaluation and explanation artifacts. The downloaded dataset and large model weights remain local; train using the commands above to regenerate the checkpoints.

## Optional corner occlusion check

Run `python 06_corner_occlusion.py` after VGG16 evaluation. It compares 22- and 34-pixel corner masks against equal-area central controls with black and mean-intensity replacement. The four shared cases and their probabilities are recorded in `outputs/xai/occlusion_results.csv` and example images in `outputs/xai/occlusion_examples.png`.
