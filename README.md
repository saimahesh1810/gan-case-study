# Generative Modelling Case Study: GANs Across Medical, Security and Creative Data

This repository contains the code, notebooks and report for a coursework project (7PAM2016) exploring
Generative Adversarial Networks (GANs) across four settings: two synthetic 2D toy distributions, retinal
OCT scans (OCTMNIST), network intrusion traffic (CICIDS 2017), and hand-drawn sketches (Quick, Draw!).

## Project Structure

```
.
├── data
│   ├── cicids
│   │   └── Wednesday-workingHours.pcap_ISCX.csv
│   ├── octmnist.npz
│   └── quickdraw
│       └── birthday cake.npy
├── notebooks
│   ├── 01_toy_signal_gan.ipynb          # Part 1: sine-wave + spiral GANs on synthetic 2D data
│   ├── 02_oct_retina_dcgan.ipynb        # Part 2.1: DCGAN on OCTMNIST retinal scans
│   ├── 03_cicids_traffic_gan.ipynb      # Part 2.2: tabular GAN on CICIDS network traffic
│   └── 04_quickdraw_cake_dcgan.ipynb    # Part 2.3: DCGAN on QuickDraw birthday cake sketches
├── outputs
│   ├── cicids
│   ├── octmnist
│   ├── part1
│   └── quickdraw
├── report
│   └── case_study_report.pdf           
├── src
│   ├── evaluation_utils.py              
│   ├── oct_dcgan_models.py              # Reusable DCGAN Generator/Discriminator (Parts 2.1, 2.3)
│   └── traffic_gan_models.py            # MLP Generator/Discriminator for tabular traffic data (Part 2.2)
├── requirements.txt
└── README.md
```

## Setup

Clone the repository and install dependencies into a virtual environment:

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd gan-research-case-7PAM2016
python3 -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

All experiments were developed and run on CPU only; no GPU is required to reproduce the results, though
training will be slow (see notes per notebook below).

## Data

**The `data/` folder is not included in this repository** because the combined datasets are too large for
Git (several hundred MB in total, including a wide network traffic CSV and a bitmap sketch archive).
Instead, download each dataset from its original public source and place it in the `data/` folder using
the exact structure shown above before running the notebooks.

### 1. OCTMNIST (`data/octmnist.npz`)

Part of the MedMNIST v2 benchmark collection. The `02_oct_retina_dcgan.ipynb` notebook downloads this
automatically via the official `medmnist` Python package on first run (`download=True`), or it can be
fetched manually from:

- MedMNIST project page and download links: https://medmnist.com/
- MedMNIST GitHub repository: https://github.com/MedMNIST/MedMNIST

### 2. CICIDS 2017 (`data/cicids/Wednesday-workingHours.pcap_ISCX.csv`)

Only the Wednesday working-hours file is required for `03_cicids_traffic_gan.ipynb`. Download it from
either of these sources:

- Official CIC dataset page (University of New Brunswick): https://www.unb.ca/cic/datasets/ids-2017.html
- Kaggle mirror (preprocessed CSVs, easier to work with directly): https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset/data

After downloading, place the `Wednesday-workingHours.pcap_ISCX.csv` file inside `data/cicids/`.

### 3. Quick, Draw! birthday cake sketches (`data/quickdraw/birthday cake.npy`)

The bitmap-format `.npy` file for a single category can be downloaded directly from Google's public
Quick, Draw! dataset bucket. See the dataset repository for full download instructions and category list:

- Quick, Draw! dataset repository: https://github.com/googlecreativelab/quickdraw-dataset
- Direct category download format: `gs://quickdraw_dataset/full/numpy_bitmap/birthday cake.npy`
  (accessible via a browser through the Google Cloud Storage bucket browser linked in the repository above)

Place the downloaded file at `data/quickdraw/birthday cake.npy` (note the space in the filename, matching
what the notebook expects).

## Running the Notebooks

Notebooks are numbered in the order they should be run and are independent of one another (each loads its
own data and defines/trains its own models):

| Notebook | Part | What it does |
|---|---|---|
| `01_toy_signal_gan.ipynb` | Part 1 | Reproduces the tutorial sine-wave GAN, extends it to a noisy 2D spiral, and tests an architecture variation (deeper network, LeakyReLU) |
| `02_oct_retina_dcgan.ipynb` | Part 2.1 | Trains a DCGAN on OCTMNIST retinal scans, compares real vs generated images, computes pixel-statistics as a FID substitute |
| `03_cicids_traffic_gan.ipynb` | Part 2.2 | Trains a fully connected GAN on CICIDS 2017 BENIGN traffic features, evaluates with PCA and t-SNE |
| `04_quickdraw_cake_dcgan.ipynb` | Part 2.3 | Reuses the OCTMNIST DCGAN architecture to generate birthday cake sketches from Quick, Draw! |

Launch Jupyter from the project root and run each notebook top to bottom:

```bash
jupyter notebook notebooks/
```

Generated figures, sample grids and loss curves are saved to the corresponding subfolder under `outputs/`.

## Evaluation Notes

- `src/evaluation_utils.py` implements a full Fréchet Inception Distance (FID) pipeline using a pretrained
  Inception-v3 feature extractor. In the environment used for this project, pretrained ImageNet weights
  could not be downloaded (no internet access on the training machine), so FID could not be executed for
  the OCTMNIST and QuickDraw case studies. A pixel-intensity mean/standard-deviation comparison
  (`pixel_stats_comparison`) is used throughout as a documented, lighter-weight substitute — see the
  report for full discussion of this limitation.
- For the CICIDS tabular case study, PCA and t-SNE projections are used instead of FID, since FID is
  designed for image data and is not applicable to raw feature vectors.

## Report

The full written report, covering methodology, architecture justification, results and cross-case
discussion, is available at `report/case_study_report.pdf`.

## Author

Sai Mahesh Battula — Student ID: 24069723

Module: 7PAM2016-0509-2025 — Generative Modelling Case Study
