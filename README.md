# Morph-RAG-SAM: Few-Shot Medical Image Segmentation via Hybrid Semantic–Morphological Re-Ranking and Prompt-Guided Refinement

This repository is the official implementation of the paper entitled: **Morph-RAG-SAM: Few-Shot Medical Image Segmentation via Hybrid Semantic–Morphological Re-Ranking and Prompt-Guided Refinement**. <br>
**Authors**: Lan-Phuong Nguyen Ngoc, Thanh-Danh Nguyen†, and Vinh-Tiep Nguyen.

[[Paper]](https://doi.org/) [[Code]](https://github.com/danhntd/Morph-RAG-SAM) [[Project Page]](https://danhntd.github.io/projects.html)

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

The project is designed to work with medical image datasets such as HAM10000, ISIC2018, or PH2.

**Action Required:**

1.  Create a root directory named `data` in the project folder:
    ```bash
    mkdir data
    ```
2.  Download the image files and ground truth masks for your desired datasets (e.g., HAM10000, ISIC2018, PH2).
3.  Place the downloaded data inside the `data` folder according to the structure expected by the dataloaders (e.g., `data_loader_ham10000.py`).

### 4. Clone and Prepare SAM/MedSAM Models

This project relies on the SAM-Med2D model for segmentation. Since the original script also references SAM-related libraries (like `sam2.sam2_video_predictor`), we'll include steps for setting up the necessary model resources.

**A. Clone the SAM/SAM2 Repository**

Clone the required repository (assuming the project structure expects the model to be loaded from a specific path).

```bash
# Clone the SAM2 repository
git clone [https://github.com/facebookresearch/sam.git](https://github.com/facebookresearch/sam.git) sam2_repo 
# Or adjust the path/repo based on which specific SAM/SAM-Med2D implementation is used.
```

**B. Download Model Weights**

You need to download the pretrained weights for the segmentation model being used (`SAMMed2DLoader`).

* **Download:** Obtain the pre-trained weights for the MedSAM-H model (or your chosen variant) and save it in a designated model directory.
* **Model Path:** Ensure your `model_loader.py` is configured to load the model from the correct path. A common practice is to create a `models` folder:

```bash
mkdir models
# Download medsam_vit_h.pth and place it in the models directory
```

*(Note: If the script uses a simplified MedSAM2D loader, you might skip the explicit SAM2 clone, but the model weights are always necessary.)*

---

## 💻 Running the Pipeline

Once the dependencies, data, and models are set up, you can run the main script. The script uses `argparse` to select the dataset.

### Usage

The `main.py` file executes the entire pipeline: feature extraction, FAISS index creation, retrieval, hybrid re-ranking, and final segmentation.

```bash
python main.py --dataset [DATASET_NAME]
```

### Examples

| Dataset Name | Command | Description |
| :--- | :--- | :--- |
| **ham10000** (Default) | `python main.py` | Runs the pipeline using the HAM10000 dataset. |
| **isic2018** | `python main.py --dataset isic2018` | Runs the pipeline using the ISIC2018 dataset. |
| **ph2** | `python main.py --dataset ph2` | Runs the pipeline using the PH2 dataset. |

---

## ⚙️ Output

Upon completion, the script will:

* Print the average performance metrics (DSC, SE, SP, ACC) for both the initial and refined segmentation stages.
* Save the generated features and FAISS index in a dataset-specific folder (e.g., `./vector_db_ham10000/`).
* Save the visualization results (original image, GT mask, predicted mask) in a dataset-specific results folder (e.g., `./result_sam_med2d_ham10000/`).