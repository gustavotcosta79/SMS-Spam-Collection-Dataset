# 📩 SMS Spam Detector (Advanced Pipeline)

## 📌 About the Project
This project tackles the classic SMS Spam Collection dataset (`spam.csv`), but goes far beyond standard introductory NLP tutorials. Instead of a simple Bag-of-Words script, this repository showcases a modular, production-ready Machine Learning Architecture. The goal is to accurately classify text messages as legitimate (Ham) or unsolicited/malicious (Spam) while handling class imbalance.

## 🛠️ Project Architecture & MLOps
The repository is structured logically to separate Data Exploration, Feature Engineering, and Model Training:

* **`01_eda_prep.py` & `eda_spam.py`:** Exploratory Data Analysis (EDA) to understand class distributions, text length variances, and dataset preparation.
* **`feature_engineering_baseline.py`:** Extraction of custom behavioral metrics from the raw text (saved as `spam_features.pkl`) to give the model signals beyond just word frequencies.
* **`baseline_model.py`:** Establishment of a solid mathematical baseline to compare against more complex architectures.
* **`02_pipeline.py`:** Implementation of Scikit-Learn `Pipeline` objects to chain text vectorization (TF-IDF) and classification, strictly preventing Data Leakage during cross-validation.
* **`03_pipeline_imbalanced_smote.py`:** Advanced handling of the minority class (Spam) using **SMOTE** (Synthetic Minority Over-sampling Technique) integrated directly into the pipeline using the `imbalanced-learn` library.

## 🧠 Technologies Used
* **Language:** Python
* **Libraries:** Pandas, Scikit-Learn, NLTK, Imbalanced-Learn
* **Techniques:** TF-IDF Vectorization, Data Augmentation (SMOTE), Pipeline Architecture, Custom Feature Extraction.

## 📊 Key Learnings
* Transitioning from procedural scripts to modular, pipeline-based Machine Learning code.
* Understanding the trade-offs of applying synthetic oversampling (SMOTE) in NLP contexts.
* Proving that combining TF-IDF with custom engineered text features yields a stronger classifier than relying on word counts alone.

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install pandas scikit-learn nltk imbalanced-learn`
3. Follow the numerical order of the scripts (from `01_eda_prep.py` to `03_pipeline_imbalanced_smote.py`) to replicate the data flow and model training.
