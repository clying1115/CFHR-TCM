# CFHR-TCM
**CFHR-TCM: A Co-occurrence Feature-Enhanced Deep Learning Framework for Personalized Herb Recommendation in Traditional Chinese Medicine**

## Overview
This repository contains the implementation of **CFHR-TCM**, a novel model designed to enhance herb recommendation in Traditional Chinese Medicine by leveraging co-occurrence features.

## Project Structure
The core components of the project are organized as follows:

- `main.py`: The entry point for executing the entire program.
- `model.py`: Defines the model architecture and components applicable across datasets.
- `dataloader.py`: Handles dataset loading and preprocessing operations.
- `training_and_testing.py`: Contains procedures for model training and performance evaluation.
- `tools.py`: Provides auxiliary utility functions used throughout the project.
- `data/`: Directory containing the datasets used for training and evaluation.
- `result/`: Directory where experimental results are stored (must be created manually).

## Datasets
The model is evaluated on two processed datasets located in the `data` directory:

1.  **TCM1.csv**: Contains **33,765** processed records. Originates from the study by *Yao et al. (2018)*.
2.  **TCM2.csv**: Contains **26,360** processed records. Originates from the study by *Wang et al. (2019)*.

These datasets serve as the benchmark for the experiments and analyses presented in this study.

## Installation
### Setup
It is recommended to use a virtual environment to manage dependencies.

1. **Create a virtual environment:**
   ```bash
   python -m venv venv

2. **Activate the virtual environment:**
* On macOS/Linux:
```bash
source venv/bin/activate
```
* On Windows:
```bash
.\venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Usage
To train the model and evaluate its performance, run the main script:

```bash
python main.py
```

## Experimental Results
Upon execution, the model automatically performs a **Top-K performance evaluation** on the test dataset.

* **Output File:** The metrics are saved as an Excel file named `CFHRTCM_result.xlsx`.
* **Output Location:** The file will be saved in the `result` directory.
