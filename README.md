# Iris Flower Classification using Machine Learning

## Project Overview
This project implements a complete machine learning workflow to classify Iris flowers into one of three species: Setosa, Versicolor, or Virginica, based on their morphological measurements. It serves as an internship-level project for the CodeAlpha Data Science Internship, demonstrating skills in data preprocessing, exploratory data analysis, model training, evaluation, and deployment through a Streamlit web application.

## Objective
The primary objective is to build a robust machine learning application capable of accurately classifying Iris flowers. This involves:
- Loading and preprocessing the Iris dataset.
- Performing comprehensive Exploratory Data Analysis (EDA) to understand data patterns.
- Training and evaluating multiple classification models.
- Selecting the best performing model.
- Developing an interactive Streamlit web application for real-time predictions.
- Documenting the entire process in a professional and submission-ready format.

## Dataset
The project utilizes the classic Iris dataset, a multivariate dataset introduced by the British statistician and biologist Ronald Fisher in 1936. It consists of 150 samples from three species of Iris (Iris setosa, Iris virginica, and Iris versicolor), with 50 samples from each. Four features were measured from each sample: the length and the width of the sepals and petals, in centimeters.

The dataset is automatically downloaded and saved as `iris.csv` in the `dataset/` directory during the project setup.

## Technologies
The following technologies and libraries are used in this project:

| Category            | Technology/Library    | Version (or equivalent) |
| :------------------ | :-------------------- | :---------------------- |
| **Language**        | Python                | 3.12+                   |
| **Notebook**        | Jupyter Notebook      | -                       |
| **Data Manipulation** | Pandas                | Latest                  |
| **Numerical Ops**   | NumPy                 | Latest                  |
| **Visualization**   | Matplotlib, Seaborn   | Latest                  |
| **Machine Learning**| Scikit-learn          | Latest                  |
| **Model Persistence**| Joblib                | Latest                  |
| **Web Application** | Streamlit             | Latest                  |

## Installation
To set up and run this project locally, follow these steps:

1.  **Clone the repository (if applicable):**
    ```bash
    git clone <repository_url>
    cd CodeAlpha_Iris_Flower_Classification
    ```
    *(Note: For this submission, the project will be provided as a ZIP archive.)*

2.  **Create a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows: .\venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the Iris dataset:**
    The dataset will be automatically downloaded and saved when the `train.py` script is run or can be explicitly downloaded by running:
    ```bash
    python3 dataset/download_iris.py
    ```

## Project Structure
```
CodeAlpha_Iris_Flower_Classification/
├── dataset/
│   └── iris.csv
├── notebooks/
│   └── Iris_Classification.ipynb
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── preprocess.py
│   └── utils.py
├── models/
│   └── best_model.pkl
│   └── scaler.pkl
├── outputs/
│   └── graphs/
│       ├── confusion_matrix.png
│       ├── accuracy_chart.png
│       └── feature_importance.png
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
└── screenshots/
```

## Workflow
1.  **Data Acquisition:** The Iris dataset is loaded using `sklearn.datasets` and saved as `iris.csv`.
2.  **Data Preprocessing:** The `preprocess.py` module handles missing value checks, duplicate removal, data type validation, and feature scaling.
3.  **Exploratory Data Analysis (EDA):** The `eda.py` script generates various visualizations (histograms, box plots, pair plots, heatmaps, species distribution, feature correlation, scatter plots, violin plots) to gain insights into the dataset.
4.  **Model Training:** The `train.py` script trains multiple machine learning models (Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine, Gaussian Naive Bayes) and evaluates their performance.
5.  **Model Selection & Saving:** The best performing model is automatically selected based on accuracy and saved using `joblib` as `best_model.pkl`.
6.  **Prediction:** The `predict.py` module provides functions for making predictions using the saved model.
7.  **Streamlit Application:** `app.py` creates an interactive web application where users can input flower measurements and get real-time species predictions.
8.  **Jupyter Notebook:** `Iris_Classification.ipynb` provides a step-by-step walkthrough of the entire ML workflow.

## Machine Learning Models
The following classification algorithms were trained and evaluated:
-   **Logistic Regression:** A linear model for binary and multiclass classification.
-   **Decision Tree Classifier:** A non-parametric supervised learning method used for classification and regression.
-   **Random Forest Classifier:** An ensemble learning method that operates by constructing a multitude of decision trees at training time.
-   **K-Nearest Neighbors (KNN):** A non-parametric method used for classification and regression.
-   **Support Vector Machine (SVM):** A powerful and versatile class of supervised learning algorithms for classification, regression, and outlier detection.
-   **Gaussian Naive Bayes:** A probabilistic classifier based on applying Bayes' theorem with strong (naive) independence assumptions between the features.

## Evaluation Metrics
Models were evaluated using the following metrics:
-   **Accuracy:** The proportion of correctly classified instances.
-   **Precision:** The ratio of correctly predicted positive observations to the total predicted positives.
-   **Recall:** The ratio of correctly predicted positive observations to all observations in actual class.
-   **F1 Score:** The weighted average of Precision and Recall.
-   **Confusion Matrix:** A table used to describe the performance of a classification model.
-   **Classification Report:** A text report showing the main classification metrics per class.
-   **Cross-Validation Score:** A technique to evaluate predictive models by partitioning the original sample into a training set to train the model, and a test set to evaluate it.
-   **ROC Curve:** (Where applicable) A plot that illustrates the diagnostic ability of a binary classifier system as its discrimination threshold is varied.

## Screenshots
*(Screenshots of the Streamlit application and generated plots would be included here.)*

-   `outputs/graphs/accuracy_chart.png`: Bar graph showing model accuracies.
-   `outputs/graphs/confusion_matrix.png`: Confusion matrix for the best model.
-   `outputs/graphs/feature_importance.png`: Feature importance plot (e.g., from Random Forest).
-   `outputs/graphs/species_distribution.png`: Distribution of Iris species.
-   `outputs/graphs/pair_plot.png`: Pair plot of all features colored by species.
-   `outputs/graphs/correlation_heatmap.png`: Heatmap of feature correlations.
-   `outputs/graphs/box_plots.png`: Box plots of features by species.
-   `outputs/graphs/violin_plots.png`: Violin plots of features by species.
-   `outputs/graphs/histograms.png`: Histograms of all features.

## Results
The project successfully developed a machine learning pipeline for Iris flower classification. The Decision Tree Classifier was identified as the best-performing model based on accuracy. The Streamlit application provides an intuitive interface for users to interact with the trained model and obtain predictions.

## Future Scope
-   **Hyperparameter Tuning:** Implement advanced hyperparameter tuning techniques (e.g., GridSearchCV, RandomizedSearchCV) to further optimize model performance.
-   **More Advanced Models:** Explore deep learning models (e.g., simple neural networks) for classification.
-   **Deployment:** Deploy the Streamlit application to a cloud platform (e.g., AWS, GCP, Azure) for broader accessibility.
-   **Interactive EDA:** Integrate interactive EDA plots within the Streamlit application.
-   **User Feedback:** Implement a feedback mechanism in the Streamlit app to collect user input and continuously improve the model.

## Author
Manus AI

