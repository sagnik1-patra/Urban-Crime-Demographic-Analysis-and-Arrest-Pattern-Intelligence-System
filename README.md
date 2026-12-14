
# AI-Based Urban Crime Demographic Analysis and Arrest Pattern Intelligence System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow-red)
![AIS](https://img.shields.io/badge/Optimization-AIS-green)
![PSO](https://img.shields.io/badge/Optimization-PSO-purple)
![Dataset](https://img.shields.io/badge/Dataset-NCRB%202019-yellow)
![Status](https://img.shields.io/badge/Status-Research%20Project-brightgreen)

## Project Overview

The Urban Crime Demographic Analysis and Arrest Pattern Intelligence System is an Artificial Intelligence and Machine Learning-based research project designed to analyze historical arrest statistics across Indian metropolitan cities.

The system utilizes the National Crime Records Bureau (NCRB) 2019 dataset to examine age-wise and gender-wise arrest distributions, juvenile apprehension statistics, demographic correlations and metropolitan city-level patterns.

The project integrates traditional Machine Learning, Artificial Neural Networks (ANN), Artificial Immune Systems (AIS) and Particle Swarm Optimization (PSO) to investigate the effectiveness of different computational approaches for aggregate arrest count estimation.

The system also incorporates K-Means clustering and Principal Component Analysis (PCA) to explore similarities in recorded demographic distributions across metropolitan cities.

This project is intended for educational, statistical and academic research purposes rather than operational policing or individual criminal risk assessment.

---

## Model Performance Visualization

The following graph illustrates the regression performance of the baseline machine learning and deep learning models using the R² evaluation metric.

![Model Accuracy Graph](accuracy_graph.png)

The graph is generated automatically after executing the visualization script.

Higher R² values generally indicate better explanatory performance on held-out observations. Negative R² values are retained to accurately represent model performance.

---

## Table of Contents

- Project Overview
- Problem Statement
- Project Objectives
- Dataset Description
- System Architecture
- Project Features
- Machine Learning Algorithms
- Artificial Neural Network
- Artificial Immune System
- Particle Swarm Optimization
- Demographic Clustering
- Mathematical Formulation
- Evaluation Metrics
- Technologies Used
- Project Directory Structure
- Installation
- Execution Instructions
- Generated Output Files
- Model Deployment
- Applications
- Limitations
- Future Enhancements
- Conclusion
- Author
- References

---

## Problem Statement

Urban arrest statistics contain valuable information regarding demographic distributions, historical apprehension patterns and recorded law enforcement activity.

However, manually analyzing large numbers of demographic attributes and comparing statistical patterns across metropolitan cities can be challenging.

Traditional statistical approaches may also struggle to identify nonlinear relationships between aggregate variables.

This project addresses these challenges by developing an integrated analytical framework that combines machine learning, neural networks, bio-inspired optimization and statistical visualization.

The system evaluates whether optimized computational models can improve exploratory arrest count estimation while providing descriptive insights into historical demographic statistics.

---

## Project Objectives

- Analyze historical urban arrest statistics.
- Examine age-wise and gender-wise demographic distributions.
- Investigate juvenile apprehension statistics.
- Identify correlations between aggregate demographic variables.
- Develop machine learning regression models.
- Implement an Artificial Neural Network.
- Optimize model hyperparameters using AIS.
- Optimize model hyperparameters using PSO.
- Compare traditional and optimized machine learning models.
- Identify descriptive metropolitan city clusters.
- Generate performance evaluation graphs.
- Export actual and predicted values into CSV files.
- Save trained models in reusable formats.
- Maintain reproducible model configurations using YAML and JSON.
- Provide an integrated framework for academic research.

---

## Dataset Description

The project utilizes historical arrest statistics published by the National Crime Records Bureau.

| Attribute | Description |
|---|---|
| Dataset Name | NCRB Crime in India 2019 |
| Dataset File | NCRB_CII-2019_Table_19B.2.csv |
| Data Source | National Crime Records Bureau |
| Reference Year | 2019 |
| Country | India |
| Original Records | 20 |
| Metropolitan City Records | 19 |
| Original Columns | 20 |
| Data Format | CSV |
| Problem Type | Regression and Clustering |

The original dataset contains metropolitan city-level demographic records and an aggregate total row.

The aggregate total row is removed before model training to prevent duplicate statistical information from influencing the evaluation.

### Dataset Attributes

| Feature | Description |
|---|---|
| City | Metropolitan city name |
| Juveniles Apprehended - Boys | Recorded juvenile boys apprehended |
| Juveniles Apprehended - Girls | Recorded juvenile girls apprehended |
| Juveniles Apprehended - Total | Total juveniles apprehended |
| Age 18-29 Male | Male arrests in the 18-29 age group |
| Age 18-29 Female | Female arrests in the 18-29 age group |
| Age 18-29 Total | Total arrests in the 18-29 age group |
| Age 30-44 Male | Male arrests in the 30-44 age group |
| Age 30-44 Female | Female arrests in the 30-44 age group |
| Age 30-44 Total | Total arrests in the 30-44 age group |
| Age 45-59 Male | Male arrests in the 45-59 age group |
| Age 45-59 Female | Female arrests in the 45-59 age group |
| Age 45-59 Total | Total arrests in the 45-59 age group |
| Age 60+ Male | Male arrests aged 60 and above |
| Age 60+ Female | Female arrests aged 60 and above |
| Age 60+ Total | Total arrests aged 60 and above |
| Total Male | Overall recorded male arrest count |
| Total Female | Overall recorded female arrest count |
| Total Persons Arrested | Overall recorded arrest count |

### Input Features

The regression models use the following engineered input features:

- Juvenile_Boys
- Juvenile_Girls

### Target Variable

Total Persons Arrested by Age and Sex.

Adult age-group totals and overall gender totals are excluded from the predictive feature set because they may directly reconstruct the target variable.

Juvenile apprehension statistics may also partially overlap with the target. Consequently, the regression task is treated as exploratory cross-sectional estimation rather than independent future forecasting.

---

## System Architecture

```mermaid
flowchart TD
    A[NCRB 2019 Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Exploratory Data Analysis]

    D --> E[Traditional Machine Learning]
    D --> F[Artificial Neural Network]
    D --> G[Artificial Immune System]
    D --> H[Particle Swarm Optimization]
    D --> I[K-Means Clustering]

    G --> J[AIS Optimized Models]
    H --> K[PSO Optimized Models]

    E --> L[Model Evaluation]
    F --> L
    J --> L
    K --> L

    L --> M[Performance Comparison]
    I --> N[Demographic Cluster Analysis]

    M --> O[Results and Predictions]
    N --> O

    O --> P[Graphs and CSV Reports]
    O --> Q[H5 and PKL Models]
    O --> R[YAML and JSON Configurations]
```

---

## Project Features

### 1. Automated Data Preprocessing

The system automatically performs:

- CSV dataset loading.
- Column name normalization.
- Duplicate record removal.
- Aggregate total row removal.
- Missing value handling.
- Numerical data conversion.
- Median imputation.
- Standard feature scaling.
- Target variable selection.

### 2. Exploratory Data Analysis

The system generates descriptive visualizations for:

- City-wise arrest distributions.
- Age-wise arrest distributions.
- Gender-wise arrest distributions.
- Juvenile apprehension statistics.
- Feature correlations.
- Demographic similarities.
- Aggregate statistical patterns.

### 3. Machine Learning Regression

Multiple regression algorithms are trained and evaluated to investigate their ability to estimate historical aggregate arrest counts.

### 4. Deep Learning

An Artificial Neural Network is implemented using TensorFlow and Keras to explore nonlinear relationships between input variables and the target.

### 5. Bio-Inspired Optimization

Artificial Immune Systems and Particle Swarm Optimization are used to search for suitable model hyperparameters.

### 6. Automated Model Selection

Models are ranked according to their cross-validation RMSE.

The best-performing traditional machine learning model and the best overall model are recorded separately.

### 7. Automated Result Generation

The system automatically generates:

- Trained models.
- Configuration files.
- Performance metrics.
- Prediction reports.
- Optimization convergence reports.
- Statistical graphs.
- Model comparison graphs.

---

## Machine Learning Algorithms

### Linear Regression

Linear Regression establishes a linear relationship between independent variables and the target variable.

It serves as a baseline for evaluating more complex regression models.

### Ridge Regression

Ridge Regression incorporates L2 regularization to reduce excessive model complexity and improve numerical stability.

### Decision Tree Regressor

Decision Tree Regression recursively divides the feature space into smaller regions to estimate continuous target values.

### Random Forest Regressor

Random Forest combines multiple decision trees to produce an ensemble regression model.

The algorithm helps reduce the variance associated with individual decision trees.

### Gradient Boosting Regressor

Gradient Boosting sequentially trains weak learners to minimize prediction errors.

Each subsequent learner attempts to improve the predictions of the existing ensemble.

### Support Vector Regression

Support Vector Regression uses kernel-based learning to model nonlinear relationships between features and continuous target values.

The project uses the Radial Basis Function kernel.

---

## Artificial Neural Network

The baseline Artificial Neural Network is implemented using TensorFlow and Keras.

### ANN Architecture

| Layer | Configuration |
|---|---|
| Input Layer | 2 input features |
| Hidden Layer 1 | 16 neurons |
| Activation | ReLU |
| Dropout | 0.10 |
| Hidden Layer 2 | 8 neurons |
| Activation | ReLU |
| Output Layer | 1 neuron |
| Output Activation | Linear |
| Optimizer | Adam |
| Loss Function | Mean Squared Error |
| Learning Rate | 0.001 |
| Epochs | 150 |
| Batch Size | 4 |
| Regularization | L2 |

### ANN Workflow

```mermaid
flowchart TD
    A[Input Features] --> B[Data Imputation]
    B --> C[Standard Scaling]
    C --> D[Dense Layer - 16 Neurons]
    D --> E[ReLU Activation]
    E --> F[Dropout]
    F --> G[Dense Layer - 8 Neurons]
    G --> H[ReLU Activation]
    H --> I[Linear Output Layer]
    I --> J[Estimated Arrest Count]
```

The AIS and PSO implementations optimize neural network architecture, learning rate and regularization strength.

A lightweight Scikit-learn MLP is used as a surrogate during hyperparameter optimization, followed by TensorFlow ANN training.

---

## Artificial Immune System

Artificial Immune Systems are bio-inspired computational algorithms based on mechanisms observed in biological immune systems.

This project implements a Clonal Selection Algorithm-inspired optimization approach.

Each artificial antibody represents a candidate combination of model hyperparameters.

The affinity of an antibody is evaluated using cross-validation RMSE.

### AIS Optimization Process

1. Initialize the antibody population.
2. Decode antibodies into model hyperparameters.
3. Evaluate antibody fitness.
4. Select high-affinity antibodies.
5. Generate clones of selected antibodies.
6. Apply affinity-dependent hypermutation.
7. Evaluate mutated antibodies.
8. Preserve high-performing solutions.
9. Introduce new antibodies to maintain diversity.
10. Repeat until the maximum number of generations.
11. Return the best discovered hyperparameters.

### AIS Configuration

| Parameter | Value |
|---|---:|
| Population Size | 8 |
| Generations | 5 |
| Selected Antibodies | 3 |
| Clone Factor | 3 |
| Mutation Rate | 0.15 |
| Diversity Rate | 0.25 |
| Inner Cross-Validation Folds | 3 |
| Random Seed | 42 |
| Fitness Function | RMSE |
| Optimization Objective | Minimization |

### AIS Optimized Models

- AIS-Ridge Regression
- AIS-Decision Tree
- AIS-Random Forest
- AIS-Gradient Boosting
- AIS-Support Vector Regression
- AIS-Artificial Neural Network

### AIS Workflow

```mermaid
flowchart TD
    A[Initialize Antibodies] --> B[Evaluate Fitness]
    B --> C[Select Best Antibodies]
    C --> D[Clonal Expansion]
    D --> E[Hypermutation]
    E --> F[Evaluate New Antibodies]
    F --> G[Preserve Elite Solutions]
    G --> H[Introduce Diversity]
    H --> I{Maximum Generations Reached?}
    I -- No --> B
    I -- Yes --> J[Optimized Hyperparameters]
    J --> K[Train AIS Optimized Models]
    K --> L[Save AIS Results]
```

---

## Particle Swarm Optimization

Particle Swarm Optimization is a population-based optimization algorithm inspired by the collective behavior of birds and fish.

Each particle represents a candidate hyperparameter configuration.

Particles update their positions using their personal best solutions and the global best solution discovered by the swarm.

### PSO Optimization Process

1. Initialize particle positions.
2. Initialize particle velocities.
3. Decode positions into model hyperparameters.
4. Evaluate particle fitness.
5. Update personal best positions.
6. Update the global best position.
7. Calculate adaptive inertia weight.
8. Update particle velocities.
9. Update particle positions.
10. Repeat until the maximum number of iterations.
11. Return the best discovered hyperparameters.

### PSO Configuration

| Parameter | Value |
|---|---:|
| Number of Particles | 10 |
| Number of Iterations | 10 |
| Maximum Inertia Weight | 0.9 |
| Minimum Inertia Weight | 0.4 |
| Cognitive Coefficient | 1.5 |
| Social Coefficient | 1.5 |
| Velocity Limit | 0.25 |
| Inner Cross-Validation Folds | 3 |
| Random Seed | 42 |
| Fitness Function | RMSE |
| Optimization Objective | Minimization |

### PSO Optimized Models

- PSO-Ridge Regression
- PSO-Decision Tree
- PSO-Random Forest
- PSO-Gradient Boosting
- PSO-Support Vector Regression
- PSO-Artificial Neural Network

### PSO Workflow

```mermaid
flowchart TD
    A[Initialize Particle Swarm] --> B[Evaluate Particle Fitness]
    B --> C[Update Personal Best]
    C --> D[Update Global Best]
    D --> E[Calculate Inertia Weight]
    E --> F[Update Velocity]
    F --> G[Update Position]
    G --> H{Maximum Iterations Reached?}
    H -- No --> B
    H -- Yes --> I[Optimized Hyperparameters]
    I --> J[Train PSO Optimized Models]
    J --> K[Save PSO Results]
```

---

## Demographic Clustering

The project uses K-Means clustering to identify descriptive similarities between metropolitan cities based on recorded demographic distributions.

### Clustering Features

- Proportion of adult arrests aged 18-29.
- Proportion of adult arrests aged 30-44.
- Proportion of adult arrests aged 45-59.
- Proportion of adult arrests aged 60 and above.
- Recorded female arrest ratio.
- Juvenile apprehension-to-arrest ratio.

### Clustering Methodology

1. Extract demographic features.
2. Calculate demographic ratios.
3. Handle missing values.
4. Standardize the feature matrix.
5. Evaluate multiple cluster counts.
6. Calculate silhouette scores.
7. Select the cluster count with the highest silhouette score.
8. Apply Principal Component Analysis.
9. Visualize clusters in two dimensions.

The generated clusters represent similarities in recorded demographic composition.

They do not represent criminal risk categories or establish whether a city or demographic group is inherently more dangerous.

K-Means clustering is performed independently of AIS and PSO optimization.

---

## Mathematical Formulation

### Linear Regression

$$
\hat{y} = \beta_0 + \sum_{i=1}^{n}\beta_i x_i
$$

Where:

- $\hat{y}$ represents the estimated target.
- $\beta_0$ represents the intercept.
- $\beta_i$ represents the regression coefficients.
- $x_i$ represents the input features.

### Ridge Regression

$$
J(\beta) = \sum_{i=1}^{n}(y_i-\hat{y}_i)^2
+ \lambda\sum_{j=1}^{p}\beta_j^2
$$

Where $\lambda$ controls the regularization strength.

### Artificial Neural Network

$$
z = Wx+b
$$

$$
a = \max(0,z)
$$

Where:

- $W$ represents the weight matrix.
- $x$ represents the input vector.
- $b$ represents the bias.
- $a$ represents the ReLU activation.

### AIS Fitness Function

$$
F(A)=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

The optimization objective is:

$$
A^*=\arg\min_A F(A)
$$

### AIS Hypermutation

$$
A_{new}=A_{old}+\sigma N(0,1)
$$

Where $\sigma$ represents the mutation strength.

### PSO Velocity Update

$$
v_i^{t+1}=wv_i^t+c_1r_1(p_i-x_i^t)
+c_2r_2(g-x_i^t)
$$

### PSO Position Update

$$
x_i^{t+1}=x_i^t+v_i^{t+1}
$$

Where:

- $w$ represents the inertia weight.
- $c_1$ represents the cognitive coefficient.
- $c_2$ represents the social coefficient.
- $r_1$ and $r_2$ represent random coefficients.
- $p_i$ represents the personal best position.
- $g$ represents the global best position.
- $v_i$ represents particle velocity.
- $x_i$ represents particle position.

### PSO Fitness Function

$$
F(x)=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

### K-Means Objective Function

$$
J=\sum_{j=1}^{k}\sum_{x_i\in C_j}
\lVert x_i-\mu_j\rVert^2
$$

Where:

- $k$ represents the number of clusters.
- $C_j$ represents a cluster.
- $\mu_j$ represents the cluster centroid.

---

## Evaluation Metrics

### Coefficient of Determination

$$
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

R² measures regression performance relative to a constant-mean reference.

### Mean Absolute Error

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

MAE measures the average absolute prediction error.

### Mean Squared Error

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

MSE penalizes larger prediction errors.

### Root Mean Squared Error

$$
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

RMSE measures prediction error in the original target units.

### Silhouette Score

$$
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}
$$

The silhouette score evaluates cluster cohesion and separation.

### Metric Interpretation

| Metric | Preferred Value |
|---|---|
| R² | Higher |
| MAE | Lower |
| MSE | Lower |
| RMSE | Lower |
| Silhouette Score | Higher |

Since this project uses regression, conventional classification accuracy is not applicable.

The file named accuracy_graph.png displays R² scores rather than classification accuracy.

---

## Cross-Validation Strategy

Due to the limited number of metropolitan city records, the project uses Leave-One-Out Cross-Validation.

### Baseline Evaluation

For each iteration:

1. Hold out one metropolitan city.
2. Train the model on the remaining cities.
3. Generate a prediction for the held-out city.
4. Repeat for every city.
5. Calculate aggregate regression metrics.

### AIS and PSO Evaluation

The optimized implementations use nested cross-validation.

| Validation Stage | Method |
|---|---|
| Outer Validation | Leave-One-Out |
| Inner Validation | 3-Fold Cross-Validation |
| Hyperparameter Objective | Minimize RMSE |
| Final Training | Complete cleaned dataset |

The outer validation evaluates held-out observations, while the inner validation selects hyperparameters.

This reduces hyperparameter selection leakage.

However, the small dataset still limits the reliability and generalizability of performance estimates.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| TensorFlow | Deep learning |
| Keras | Neural network implementation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |
| H5py | HDF5 model storage |
| PyYAML | YAML configuration |
| JSON | Structured configuration |
| AIS | Bio-inspired optimization |
| PSO | Swarm intelligence optimization |
| K-Means | Descriptive clustering |
| PCA | Dimensionality reduction |

---

## Project Directory Structure

```text
Urban Crime Demographic Analysis and Arrest Pattern Intelligence System/
│
├── NCRB_CII-2019_Table_19B.2.csv
├── README.md
│
├── train_model.py
├── visualization.py
├── ais_training.py
├── pso_training.py
│
├── model.h5
├── model.pkl
├── config.yaml
├── config.json
│
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── results.csv
├── results_graph.png
├── predictions.csv
├── predictions_graph.png
├── prediction_scatter_graph.png
├── residual_graph.png
├── training_loss_graph.png
├── ann_mae_graph.png
├── city_wise_graph.png
├── age_distribution_graph.png
├── gender_distribution_graph.png
├── city_gender_graph.png
├── juvenile_analysis_graph.png
├── clustering_graph.png
├── clustering_results.csv
├── feature_importance_graph.png
│
├── ais_model.h5
├── ais_model.pkl
├── ais_config.yaml
├── ais_config.json
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_results.csv
├── ais_results_graph.png
├── ais_predictions.csv
├── ais_predictions_graph.png
├── ais_prediction_scatter_graph.png
├── ais_residual_graph.png
├── ais_convergence.csv
├── ais_convergence_graph.png
├── ais_optimization_results.csv
├── ais_optimized_parameters.csv
├── ais_optimized_parameters_graph.png
├── ais_training_loss_graph.png
├── ais_ann_mae_graph.png
├── ais_city_wise_graph.png
├── ais_age_distribution_graph.png
├── ais_gender_distribution_graph.png
├── ais_city_gender_graph.png
├── ais_juvenile_analysis_graph.png
├── ais_clustering_graph.png
├── ais_clustering_results.csv
├── ais_feature_importance_graph.png
├── ais_baseline_comparison.csv
├── ais_baseline_comparison_graph.png
│
├── pso_model.h5
├── pso_model.pkl
├── pso_config.yaml
├── pso_config.json
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_results.csv
├── pso_results_graph.png
├── pso_predictions.csv
├── pso_predictions_graph.png
├── pso_prediction_scatter_graph.png
├── pso_residual_graph.png
├── pso_convergence.csv
├── pso_convergence_graph.png
├── pso_optimization_results.csv
├── pso_optimized_parameters.csv
├── pso_optimized_parameters_graph.png
├── pso_training_loss_graph.png
├── pso_ann_mae_graph.png
├── pso_city_wise_graph.png
├── pso_age_distribution_graph.png
├── pso_gender_distribution_graph.png
├── pso_city_gender_graph.png
├── pso_juvenile_analysis_graph.png
├── pso_clustering_graph.png
├── pso_clustering_results.csv
├── pso_feature_importance.csv
├── pso_feature_importance_graph.png
├── pso_baseline_comparison.csv
├── pso_baseline_comparison_graph.png
├── pso_ais_comparison.csv
├── pso_ais_comparison_graph.png
├── pso_final_comparison.csv
├── pso_final_comparison_graph.png
└── pso_best_method_results.csv
```

Feature importance and cross-method comparison files are generated conditionally, depending on model compatibility and the availability of previous result files.

---

## Installation

### Prerequisites

- Python 3.10 or a compatible newer version
- Pip package manager
- Jupyter Notebook or Visual Studio Code
- Minimum 4 GB RAM recommended
- Internet connection for dependency installation

### Step 1: Download the Repository

Download or clone the repository and open the project directory.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn joblib pyyaml h5py
```

### Step 5: Configure the Dataset Path

Place the dataset inside the project directory.

Update BASE_DIR in each Python script according to your local system.

Example:

```python
BASE_DIR = (
    r"C:\Users\sagni\Downloads"
    r"\Urban Crime Demographic Analysis and Arrest Pattern Intelligence System"
)
```

---

## Execution Instructions

### Step 1: Train Baseline Models

```bash
python train_model.py
```

This generates:

```text
model.h5
model.pkl
config.yaml
config.json
```

### Step 2: Generate Baseline Results

```bash
python visualization.py
```

This generates the baseline performance graphs, predictions and statistical visualizations.

### Step 3: Execute AIS Optimization

```bash
python ais_training.py
```

All AIS-generated artifacts use the following prefix:

```text
ais_
```

### Step 4: Execute PSO Optimization

```bash
python pso_training.py
```

All PSO-generated artifacts use the following prefix:

```text
pso_
```

### Recommended Execution Order

```text
train_model.py
       |
       v
visualization.py
       |
       v
ais_training.py
       |
       v
pso_training.py
       |
       v
Final Model Comparison
```

Executing the scripts in this order enables the PSO implementation to compare baseline, AIS and PSO results.

---

## Generated Output Files

### Model Files

| File | Description |
|---|---|
| model.h5 | Baseline Artificial Neural Network |
| model.pkl | Baseline machine learning model bundle |
| ais_model.h5 | AIS-optimized ANN |
| ais_model.pkl | AIS-optimized machine learning models |
| pso_model.h5 | PSO-optimized ANN |
| pso_model.pkl | PSO-optimized machine learning models |

### Configuration Files

| File | Description |
|---|---|
| config.yaml | Baseline model configuration |
| config.json | Baseline structured metadata |
| ais_config.yaml | AIS optimization configuration |
| ais_config.json | AIS hyperparameters and metadata |
| pso_config.yaml | PSO optimization configuration |
| pso_config.json | PSO hyperparameters and metadata |

### Performance Reports

| File | Description |
|---|---|
| results.csv | Baseline model evaluation |
| ais_results.csv | AIS model evaluation |
| pso_results.csv | PSO model evaluation |
| predictions.csv | Baseline held-out predictions |
| ais_predictions.csv | AIS held-out predictions |
| pso_predictions.csv | PSO held-out predictions |
| ais_convergence.csv | AIS optimization history |
| pso_convergence.csv | PSO optimization history |
| ais_optimized_parameters.csv | AIS selected hyperparameters |
| pso_optimized_parameters.csv | PSO selected hyperparameters |
| pso_final_comparison.csv | Combined performance comparison |
| pso_best_method_results.csv | Lowest-RMSE method for each model |

### Visualization Files

| Visualization | Purpose |
|---|---|
| accuracy_graph.png | R² performance comparison |
| heatmap.png | Feature correlation analysis |
| comparison_graph.png | MAE, MSE and RMSE comparison |
| results_graph.png | Overall performance dashboard |
| predictions_graph.png | Actual versus estimated values |
| prediction_scatter_graph.png | Prediction scatter analysis |
| residual_graph.png | Residual error analysis |
| training_loss_graph.png | ANN training loss |
| ann_mae_graph.png | ANN training MAE |
| city_wise_graph.png | Historical city-wise arrest counts |
| age_distribution_graph.png | Age-wise demographic distribution |
| gender_distribution_graph.png | Gender-wise distribution |
| city_gender_graph.png | City-level gender distribution |
| juvenile_analysis_graph.png | Juvenile apprehension statistics |
| clustering_graph.png | PCA-based cluster visualization |

Corresponding AIS and PSO visualizations are generated with their respective prefixes.

---

## Comparative Analysis

The project evaluates three computational approaches.

| Model | Baseline | AIS | PSO |
|---|---|---|---|
| Linear Regression | Yes | No | No |
| Ridge Regression | Yes | Yes | Yes |
| Decision Tree | Yes | Yes | Yes |
| Random Forest | Yes | Yes | Yes |
| Gradient Boosting | Yes | Yes | Yes |
| Support Vector Regression | Yes | Yes | Yes |
| Artificial Neural Network | Yes | Yes | Yes |
| Descriptive K-Means | Yes | Yes | Yes |

### Comparison Criteria

- R² score.
- Mean Absolute Error.
- Mean Squared Error.
- Root Mean Squared Error.
- Hyperparameter convergence.
- Model complexity.
- Held-out prediction performance.

### Optimization Improvement

RMSE reduction is calculated as:

$$
Improvement(\%)=
\frac{RMSE_{baseline}-RMSE_{optimized}}
{RMSE_{baseline}}\times100
$$

A positive value indicates reduced RMSE.

A negative value indicates that the optimized model performed worse than the baseline.

The actual best-performing approach is determined from the generated result files rather than assumed in advance.

AIS and PSO use different search budgets, so their results should not be interpreted as a strictly controlled comparison of optimizer efficiency.

---

## Model Loading and Inference

### Load a Saved Machine Learning Model

```python
import joblib
import pandas as pd

bundle = joblib.load("model.pkl")

model = bundle["best_model"]

sample = pd.DataFrame({
    "Juvenile_Boys": [300],
    "Juvenile_Girls": [5]
})

prediction = model.predict(sample)

print("Estimated Arrest Count:", max(0, prediction[0]))
```

### Load the AIS Model

```python
import joblib
import pandas as pd

bundle = joblib.load("ais_model.pkl")

model = bundle["best_model"]

sample = pd.DataFrame({
    "Juvenile_Boys": [300],
    "Juvenile_Girls": [5]
})

prediction = model.predict(sample)

print("AIS Estimated Count:", max(0, prediction[0]))
```

### Load the PSO Model

```python
import joblib
import pandas as pd

bundle = joblib.load("pso_model.pkl")

model = bundle["best_model"]

sample = pd.DataFrame({
    "Juvenile_Boys": [300],
    "Juvenile_Girls": [5]
})

prediction = model.predict(sample)

print("PSO Estimated Count:", max(0, prediction[0]))
```

### Load the Deep Learning Model

```python
import joblib
import pandas as pd

from tensorflow.keras.models import load_model

bundle = joblib.load("model.pkl")

model = load_model("model.h5", compile=False)

sample = pd.DataFrame({
    "Juvenile_Boys": [300],
    "Juvenile_Girls": [5]
})

sample = bundle["ann_imputer"].transform(sample)

sample = bundle["ann_x_scaler"].transform(sample)

prediction = model.predict(sample, verbose=0)

prediction = bundle["ann_y_scaler"].inverse_transform(
    prediction
)

print("ANN Estimated Count:", max(0, prediction[0][0]))
```

These examples use hypothetical aggregate inputs for demonstrating model loading.

They should not be interpreted as forecasts for an actual city or individual.

Only load PKL files from trusted sources because serialized Python objects can execute code during loading.

---

## Applications

### Academic Research

Provides a framework for studying machine learning and bio-inspired optimization algorithms.

### Historical Demographic Analysis

Supports descriptive examination of recorded age-wise and gender-wise arrest distributions.

### Statistical Data Visualization

Converts structured NCRB statistics into interpretable graphs and reports.

### Optimization Research

Enables experimental comparisons between conventional machine learning, AIS and PSO.

### Educational Projects

Can be used for:

- Artificial Intelligence projects.
- Machine Learning projects.
- Deep Learning projects.
- Data Science projects.
- Bio-Inspired Computing projects.
- Swarm Intelligence projects.
- Final-year engineering projects.
- Research methodology demonstrations.

### Public Data Research

Supports transparent exploration of historical public-sector statistics and their limitations.

---

## Research Contributions

The project integrates several computational techniques within a unified experimental framework:

- Traditional machine learning regression.
- Artificial Neural Network-based estimation.
- Clonal Selection-inspired AIS optimization.
- Particle Swarm Optimization.
- Nested cross-validation.
- Demographic clustering.
- Principal Component Analysis.
- Automated model serialization.
- Comparative performance reporting.
- Reproducible configuration management.

The framework allows researchers to examine how different optimization approaches affect regression performance on a small historical dataset.

The integration represents a project-level experimental contribution and does not establish algorithmic novelty without further literature review and validation.

---

## Limitations

- The dataset contains only 19 metropolitan city observations after preprocessing.
- The dataset represents a single reference year.
- The models cannot establish reliable future crime forecasts.
- Juvenile apprehension counts may partially overlap with the target variable.
- Arrest counts are not equivalent to actual crime incidence.
- City population differences are not controlled.
- Differences in policing and reporting practices are not controlled.
- Socioeconomic and contextual variables are unavailable.
- Model performance may be sensitive to individual observations.
- Neural networks may overfit due to the small dataset.
- AIS and PSO do not guarantee improved performance.
- The optimization methods use different computational search budgets.
- ANN optimization uses a surrogate MLP model.
- Clustering results are descriptive rather than causal.
- External validation on independent datasets is required.

The system must not be used for individual criminal propensity prediction, demographic profiling, automated policing decisions or discriminatory resource allocation.

---

## Future Enhancements

- Incorporate multi-year NCRB datasets.
- Include city population statistics for normalized descriptive analysis.
- Incorporate contextual reporting and enforcement variables.
- Develop independent validation datasets.
- Implement temporal models when sufficient longitudinal data becomes available.
- Introduce XGBoost, LightGBM and CatBoost.
- Explore Bayesian hyperparameter optimization.
- Develop a Hybrid AIS-PSO optimization framework.
- Compare optimization algorithms using equal computational budgets.
- Implement Genetic Algorithm-based optimization.
- Incorporate uncertainty estimation.
- Add model explainability using SHAP.
- Develop a Streamlit-based research dashboard.
- Create interactive demographic visualizations.
- Implement automated dataset validation.
- Add REST API-based model access for research demonstrations.
- Introduce fairness and bias evaluation.
- Improve reproducibility through dependency version management.

---

## Ethical Considerations

Historical arrest statistics reflect recorded law enforcement activity and may be influenced by reporting practices, enforcement priorities and institutional differences.

They should not be treated as direct measures of criminal behavior.

Demographic correlations do not establish causation, and differences between demographic groups do not establish inherent criminal propensity.

This project is designed for aggregate statistical analysis, educational experimentation and responsible academic research.

Any interpretation of results must acknowledge dataset limitations, uncertainty and potential historical biases.

---

## Conclusion

The AI-Based Urban Crime Demographic Analysis and Arrest Pattern Intelligence System provides an integrated computational framework for analyzing historical metropolitan arrest statistics.

By combining traditional machine learning, Artificial Neural Networks, Artificial Immune Systems, Particle Swarm Optimization and descriptive clustering, the project enables systematic experimentation with multiple analytical approaches.

The automated generation of trained models, configuration files, evaluation reports, predictions and visualizations improves reproducibility and facilitates comparative analysis.

The AIS and PSO implementations investigate whether bio-inspired optimization can improve model performance through hyperparameter selection.

The project demonstrates the practical integration of machine learning, deep learning, swarm intelligence, immune-inspired computing and statistical visualization within a unified research framework.

Its findings remain exploratory due to the limited single-year dataset and should be interpreted within the stated methodological and ethical constraints.

---

## Author

**Sagnik Patra**

Assistant Professor  
Department of Computer Science and Engineering  
KIET Group of Institutions  
Ghaziabad, Delhi NCR, Uttar Pradesh, India

### Research Interests

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Artificial Immune Systems
- Particle Swarm Optimization
- Swarm Intelligence
- Bio-Inspired Computing
- Data Science
- Computational Intelligence
- Intelligent Optimization Systems

---

## References

1. National Crime Records Bureau, Crime in India 2019, Table 19B.2.

2. Kennedy, J., and Eberhart, R. (1995).
   Particle Swarm Optimization.
   Proceedings of the IEEE International Conference on Neural Networks.

3. De Castro, L. N., and Von Zuben, F. J. (2002).
   Learning and Optimization Using the Clonal Selection Principle.
   IEEE Transactions on Evolutionary Computation.

4. Breiman, L. (2001).
   Random Forests.
   Machine Learning.

5. Friedman, J. H. (2001).
   Greedy Function Approximation: A Gradient Boosting Machine.
   The Annals of Statistics.

6. Pedregosa, F., et al. (2011).
   Scikit-learn: Machine Learning in Python.
   Journal of Machine Learning Research.

7. Kingma, D. P., and Ba, J. (2015).
   Adam: A Method for Stochastic Optimization.
   International Conference on Learning Representations.

8. Scikit-learn Documentation:
   https://scikit-learn.org/

9. TensorFlow Documentation:
   https://www.tensorflow.org/

10. National Crime Records Bureau:
    https://ncrb.gov.in/

---

## License

This project is intended for academic, educational and research purposes.

The dataset remains subject to the terms and conditions of its original publisher.

A separate software license should be added to the repository if redistribution or modification rights are to be granted.

---

## Acknowledgements

Special acknowledgement to the National Crime Records Bureau for publishing historical crime and arrest statistics.

Acknowledgement is also extended to the open-source communities supporting Python, Scikit-learn, TensorFlow, Pandas, NumPy, Matplotlib and Seaborn.

---

## Support

If you find this project useful for academic research, machine learning experimentation or educational purposes, consider starring the repository.

Contributions, constructive feedback and methodological improvements are welcome.

---

**Artificial Intelligence | Machine Learning | Deep Learning | AIS | PSO | Data Science | Computational Intelligence**

**Developed for Academic Research and Responsible Data Analytics.**
