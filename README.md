# AquaSense – Smart Water Quality Monitoring System

AquaSense is a machine-learning-based Smart Water Quality Monitoring System designed to assess and classify water quality using physical and chemical water parameters.

The system uses a **Random Forest Classification model** to classify water quality into four categories: **Good, Fair, Moderate, and Poor**. It also provides an interactive dashboard built with Streamlit to make water quality assessment easier to understand.

## Project Overview

Access to clean and safe water is essential for human health and environmental sustainability. Traditional water quality assessment can involve time-consuming laboratory analysis and manual interpretation.

AquaSense explores how machine learning can support water quality assessment by analyzing water parameter measurements and predicting a corresponding water quality class.

> **Current project stage:** Software-based machine learning and dashboard implementation. Physical sensor and ESP32 integration are planned for future development.

## Main Objectives

- Analyze water quality data using Python.
- Clean and prepare the dataset for machine learning.
- Train a model to classify water quality.
- Predict water quality categories from parameter measurements.
- Display prediction results through an interactive dashboard.
- Support future integration with real-time water sensors.

## Machine Learning Model

The project uses the **Random Forest Classifier** from Scikit-learn.

### Model Performance

| Metric | Result |
|---|---:|
| Algorithm | Random Forest |
| Classification type | Multiclass |
| Test accuracy | 98.24% |
| Number of classes | 4 |
| Training/testing split | 80% / 20% |

The reported accuracy was obtained using the project's test split. Further evaluation using independent datasets is recommended to assess how well the model generalizes to new water samples.

## Dataset Description

The project uses a water quality dataset containing approximately 497,692 original records and 25 columns.

### Data preprocessing

- Removed duplicate records.
- Removed invalid pH records.
- Removed a negative ammonia record.
- Checked the dataset for missing values.
- Prepared the cleaned dataset for model training.

| Dataset stage | Records |
|---|---:|
| Original dataset | 497,692 |
| Cleaned dataset | 454,894 |

### Input Features

The model uses 10 water quality parameters:

1. Dissolved Oxygen (DO)
2. Ammonia
3. Hardness
4. Temperature (Temp)
5. Alkalinity
6. Conductivity
7. Biochemical Oxygen Demand (BOD)
8. Color
9. Orthophosphate
10. pH

### Prediction Classes

| Class | Description |
|---|---|
| Good | Good water quality classification |
| Fair | Fair water quality classification |
| Moderate | Moderate water quality classification |
| Poor | Poor water quality classification |

## Dashboard Features

The Streamlit dashboard provides:

- Water quality parameter input.
- Machine learning-based water quality prediction.
- Good, Fair, Moderate, and Poor classification results.
- Prediction probability visualization.
- Assessment history during the active session.
- CSV export of assessment results.
- Feature importance information.
- Water safety information.

## Technologies Used

- **Python** – Main programming language
- **Pandas** – Data manipulation
- **NumPy** – Numerical operations
- **Scikit-learn** – Machine learning
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Joblib** – Model saving and loading
- **Streamlit** – Interactive dashboard
- **Git and GitHub** – Version control and project hosting

## Project Structure

```text
Smart_Water_Quality/
│
├── datasets/
│   └── cleaned_water_quality.csv
│
├── models/
│   ├── water_quality_model.pkl
│   └── feature_columns.pkl
│
├── scripts/
│   ├── dashboard.py
│   ├── check_data_quality.py
│   ├── explore_dataset.py
│   ├── load_dataset.py
│   ├── predict_water_quality.py
│   ├── prepare_dataset.py
│   ├── split_dataset.py
│   ├── train_model.py
│   └── verify_cleaned_data.py
│
├── .gitignore
└── README.md
```

*Note: Dataset and model files are excluded from the GitHub repository because of their large sizes. Obtain or generate these files locally before running the dashboard.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Niyonsaba123-hub/Smart_Water_Quality_Monitoring.git
```

### 2. Enter the project directory

```bash
cd Smart_Water_Quality_Monitoring
```

### 3. Install the required packages

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit
```

### 4. Prepare the required files

Place the cleaned dataset inside the `datasets/` folder and the trained model files inside the `models/` folder.

If necessary, run the preprocessing, dataset splitting, and model training scripts to generate them.

### 5. Run the dashboard

```bash
python -m streamlit run scripts/dashboard.py
```

The dashboard should open in your web browser.

## Future Improvements

- Integrate ESP32 and real-time water quality sensors.
- Collect live water quality measurements.
- Develop real-time monitoring and alert notifications.
- Deploy the dashboard online.
- Evaluate the model using independent water quality datasets.
- Improve model reliability and prediction calibration.
- Develop a mobile-friendly monitoring interface.

## Important Water Safety Notice

AquaSense is an educational and research-oriented water quality classification project. Its predictions are based on the dataset and trained machine learning model.

**AquaSense does not certify that water is safe for drinking.** Drinking-water safety requires appropriate laboratory testing, including microbiological analysis and assessment against applicable drinking-water standards.

## Author

**AquaSense – Smart Water Quality Monitoring System**

GitHub: [Niyonsaba123-hub](https://github.com/Niyonsaba123-hub)

---

*Using Machine Learning to Support Water Quality Assessment.*
