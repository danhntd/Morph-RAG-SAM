# Morph-RAG-SAM: Few-Shot Medical Image Segmentation via Hybrid Semantic–Morphological Re-Ranking and Prompt-Guided Refinement

This repository is the official implementation of the paper entitled: **Morph-RAG-SAM: Few-Shot Medical Image Segmentation via Hybrid Semantic–Morphological Re-Ranking and Prompt-Guided Refinement**. <br>
**Authors**: Lan-Phuong Nguyen Ngoc, Thanh-Danh Nguyen†, and Vinh-Tiep Nguyen.

[[Paper]](https://danhntd.github.io/pdf/RIVF2025_MorphRAGSAM.pdf) [[Code]](https://github.com/danhntd/Morph-RAG-SAM) [[Project Page]](https://danhntd.github.io/projects.html)

---
## Updates
[2025/11] We have released the initial page for Morph-RAG-SAM⚡!

## 🚀 Setup and Installation

Follow these steps to set up the environment, download the necessary models, and prepare the data before running the main script.

### 1. Prerequisites

You must have Python and Git installed on your system. It is highly recommended to use a virtual environment (like conda or venv) to manage dependencies.

### 2. Install Dependencies

All required Python libraries are listed in `requirements.txt`.

```bash
# Create a virtual environment (optional but recommended)
# conda create -n medseg_env python=3.10
# conda activate medseg_env

# Install the required packages
pip install -r requirements.txt
```

### 3. Data Preparation

The project works with three skin lesion datasets: [HAM10000](https://doi.org/10.7910/DVN/DBW86T), [ISIC2018 Task 1](https://challenge.isic-archive.com/data/#2018), and PH2 (the version arranged as `trainx`/`trainy` folders). Create a `data` folder in the project root and arrange the files as follows:

```text
data/
├── HAM10000_images/                     # ISIC_xxxxxxx.jpg
├── HAM10000_segmentations/              # ISIC_xxxxxxx_segmentation.png
├── ISIC2018_Task1-2_Training_Input/     # ISIC_xxxxxxx.jpg
├── ISIC2018_Task1_Training_GroundTruth/ # ISIC_xxxxxxx_segmentation.png
├── ISIC2018_Task1-2_Test_Input/         # ISIC_xxxxxxx.jpg
├── ISIC2018_Task1_Test_GroundTruth/     # ISIC_xxxxxxx_segmentation.png
└── ph2_dataset/
    ├── trainx/                          # IMDxxx.bmp (images)
    └── trainy/                          # IMDxxx_lesion.bmp (masks)
```

An image without a matching mask file is given an empty mask without any warning, so check the file names if the scores look wrong. The first run resizes the images to 224 × 224 and caches them as `.npy` files.

**Support and query sets.** The splits are fixed by sorted file name:

| Dataset | Support | Query |
| :--- | :--- | :--- |
| HAM10000 | first 7,200 images | last 1,015 images |
| ISIC2018 | 2,594 images (the full Task 1 training set) | 1,000 images (the official Task 1 test set) |
| PH2 | first 100 images | remaining 100 images |

> **Note on ISIC2018:** the paper describes this split as 1,594 support and 1,000 query images, both taken from the training set. The reported results were produced with the split in this code: 2,594 training images as support and the 1,000 official test images as query.

### 4. SAM-Med2D

Segmentation uses [SAM-Med2D](https://github.com/OpenGVLab/SAM-Med2D). Run both steps from the project root.

**A. Clone the repository into a folder named `SAM_Med2D`** (with an underscore):

```bash
git clone https://github.com/OpenGVLab/SAM-Med2D.git SAM_Med2D
```

**B. Download the checkpoint** `sam-med2d_b.pth` ([Google Drive](https://drive.google.com/file/d/1ARiB5RkSsWmAB_8mqWnwDF8ZKTtFwsjl/view?usp=drive_link), linked from the SAM-Med2D README) into the project root:

```bash
gdown 1ARiB5RkSsWmAB_8mqWnwDF8ZKTtFwsjl -O sam-med2d_b.pth
```

The DINOv2 ViT-S/14 feature extractor is downloaded automatically through `torch.hub` on the first run.

---

## 💻 Running the Pipeline

Once the dependencies, data, and models are set up, you can run the main script. The script uses `argparse` to select the dataset.

### Usage

The `main.py` file executes the entire pipeline: feature extraction, FAISS index creation, retrieval, hybrid re-ranking, and final segmentation.

```bash
python main.py --dataset [DATASET_NAME]
```

### Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--dataset` | `ham10000` | `ham10000`, `isic2018`, or `ph2`. |
| `--top_k` | `40` | Number of support images retrieved for re-ranking. |
| `--consensus_k` | `5` | Number of top retrieved masks fused into the consensus prompt (Stage 1). `1` uses only the most similar image. |
| `--num_positive_points` | `1` | Number of positive points in the refinement prompt. |

### Examples

```bash
# Main experiment
python main.py --dataset ham10000
python main.py --dataset isic2018
python main.py --dataset ph2

# Ablation on the number of retrieved samples (Table II)
for k in 20 30 40; do python main.py --dataset ph2 --top_k $k; done

# Ablation on the number of positive points (Table III)
for n in 1 3 5; do python main.py --dataset ph2 --num_positive_points $n; done
```

To reproduce the numbers in Table I, run with `--consensus_k 1`. On PH2 this gives a refined DSC of 0.8769 (paper: 0.8767), while the default `--consensus_k 5` gives 0.9024.

Negative points are sampled at random without a fixed seed, so refined scores vary slightly between runs.

---

## ⚙️ Output

Upon completion, the script will:

* Print the mean and standard deviation of DSC, SE, SP, and ACC for three stages: the initial consensus prediction, the prediction after hybrid re-ranking, and the refined prediction.
* Save the generated features and FAISS index in a dataset-specific folder (e.g., `./vector_db_ham10000/`), which later runs reuse. Delete this folder if you change the support images.
