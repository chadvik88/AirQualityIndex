# Air Quality Forecasting Using Diffusion Modeling and ML Algorithms

This project focuses on predicting **PM2.5 concentrations** using a combination of classical machine learning models, deep learning architectures (like LSTM), and an advanced Denoising Diffusion Probabilistic Model (DDPM). The goal is to build a cutting-edge forecasting system that leverages the strengths of generative modeling and multivariate time-series engineering.

## Project Overview

- Forecasting air pollution, especially PM2.5, is critical for public health, urban planning, and climate research.
- This project builds a full-stack ML pipeline:
  - Preprocessing raw CSV sensor data
  - Engineering lag and rolling features
  - Training classical regressors (Random Forest, XGBoost)
  - Training a sequence-based LSTM
  - Designing and implementing a custom DDPM to model time series in a novel way
- Visual comparisons and performance benchmarks reveal strengths and limitations across models.

## Screenshots of Highlights

<p align="center">
  <img src="models/images/Screenshot 2026-01-02 103527.png" width="450"/>
  <img src="models/images/Screenshot 2026-01-02 103541.png" width="450"/>
  <img src="models/images/Screenshot 2026-01-02 103559.png" width="450"/>
  <img src="models/images/Screenshot 2026-01-02 103615.png" width="450"/>
</p>

## Highlights

- Multivariate Time Series Forecasting  
- Custom Sequence Diffusion Model (DDPM)  
- ML Benchmarking (XGBoost, RF, LSTM)  
- Feature-Rich Lag Analysis  
- Notebook pipeline, plus a small MLP denoiser in `src/diffusion_model.py`  

## Project Structure

```bash
air-quality-diffusion/
│
├── data/ # Preprocessed and scaled input datasets
├── models/ # Saved model weights (.pth, .json, .pkl)
├── notebooks/ # Core notebooks (see below)
├── src/ # Source code
│ └── diffusion_model.py # MLP denoiser used by the diffusion notebook
│
├── requirements.txt # Python dependencies
└── README.md # Project documentation
```

## Notebooks Overview

### 01_explore_clean_data.ipynb

- Loads raw CSV files  
- Handles missing values, interpolation, and scaling  
- Concatenates multivariate air quality features across sensors  
**Output:** `scaled_data.csv`

### 02_feature_engineering.ipynb

- Constructs:
  - Lag features (t-1 to t-n)
  - Rolling means and standard deviations
  - Day of week / time encodings  
**Output:** Feature-rich dataset for ML modeling

### 02_dimensionality_reduction.ipynb

- Applies PCA to reduce dimensionality of multivariate feature space
- Compresses high-dimensional sensor data into a lower-dimensional latent space for modeling
- Visualizes variance explained by each principal component and selects optimal number of components
- Prepares compressed input features for use in downstream models (e.g., LSTM, XGBoost, Diffusion)
**Output:** Reduced-dimension dataset and PCA transformation object

### 03_model_training_baselines.ipynb

- Trains linear regression, random forest, and XGBoost on the saved feature tables
- Reads `top_features.csv`, `autoencoder_features.csv`, and `pca_features.csv`
**Output:** `data/baseline_results.csv`

### 04_diffusion_modeling.ipynb

- Implements a custom `Simple1DDiffusionModel`  
- Trains the DDPM to denoise a latent 1D vector representation of PM2.5 sequences  
- Forecasts via iterative reverse sampling  
- Benchmarks model predictions against ground truth  
**Output:** DDPM performance metrics and forecast visualizations

### 05_baseline_models.ipynb

- Trains Random Forest and XGBoost regressors on lag feature data  
- Compares:
  - Random Forest
  - XGBoost
  - LSTM
  - DDPM  
**Output:** Final RMSE, R², and model performance comparison

## Tech Stack

- Python 3.10+  
- PyTorch – Deep learning and DDPM modeling  
- XGBoost – Gradient boosting  
- Scikit-learn – Baseline metrics and preprocessing  
- Pandas / NumPy / Matplotlib – Data wrangling and visualization

```bash
pip install -r requirements.txt
python -m src.forecast --city Delhi
```

`src/forecast.py` compares a persistence forecast with a ridge regression on lagged PM2.5 for one city. The diffusion notebook is where a CUDA GPU is used, when PyTorch can see one.  

## Saved baseline results

From `data/baseline_results.csv`:

| Model | RMSE | R² |
| --- | ---: | ---: |
| Linear Regression (Top Features) | 60.15 | -0.002 |
| Random Forest (Top Features) | 60.59 | -0.017 |
| XGBoost (Top Features) | 61.41 | -0.044 |
| Random Forest (Autoencoder Features) | 56.61 | 0.113 |
| Random Forest (PCA Features) | 35.75 | 0.646 |

## Data files

`data/city_day.csv` is the daily city table the first notebook reads. `data/city_hour.csv` (about 46MB) and `data/sequence_data.csv` (written by `04_diffusion_modeling.ipynb`, also about 46MB) are not in git. Regenerate `sequence_data.csv` by running that notebook. The smaller processed tables (`scaled_data.csv`, `feature_engineered_data.csv`, and the feature CSVs) are still in `data/`.

## How the diffusion notebook works

- `src/diffusion_model.py` is a three-layer MLP. It maps a sequence to a sequence of the same length. It does not implement the noise schedule.
- `notebooks/04_diffusion_modeling.ipynb` trains that network and runs the reverse sampling steps.
- Importing the module does not print or train anything.

## Future Improvements

- Calibrate the diffusion noise schedule (beta_t)  
- Use a Transformer-based denoiser for better attention over time  
- Explore multi-step forecasting (not just one time step ahead)  
- Integrate weather and environmental features (e.g., temperature, humidity)  
- Deploy as a web app using Streamlit or Flask  
