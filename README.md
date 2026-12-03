# Explainable Deep Learning-Based Network Intrusion Detection System

**An Explainable AI-based Network Intrusion Detection System using the NSL-KDD and UNSW-NB15 datasets**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME%20%7C%20IG-008080)

---

## Table of Contents

- [Introduction](#introduction)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Datasets](#datasets)
- [Data Preprocessing](#data-preprocessing)
- [Feature Selection](#feature-selection)
- [Deep Learning Models](#deep-learning-models)
- [Explainable Artificial Intelligence](#explainable-artificial-intelligence)
- [Mathematical Formulations](#mathematical-formulations)
- [Web Application](#web-application)
- [Application Workflow](#application-workflow)
- [Experimental Results](#experimental-results)
- [Evaluation Metrics](#evaluation-metrics)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [How to Use the Application](#how-to-use-the-application)
- [Important Implementation Details](#important-implementation-details)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Research Contribution](#research-contribution)
- [Conclusion](#conclusion)

---

## Introduction

Network security is an essential requirement in modern computing environments. The increasing number of cyberattacks, unauthorized access attempts and sophisticated attack techniques creates significant challenges for organizations.

A **Network Intrusion Detection System (NIDS)** identifies suspicious or malicious activities by analyzing network traffic characteristics. Traditional approaches may have difficulty identifying complex attack patterns. Deep Learning can learn complex relationships from network traffic data, but such models are often considered **black boxes** because their decisions are difficult to interpret.

This project addresses that challenge by combining **Deep Learning** with **Explainable Artificial Intelligence (XAI)**. An interactive **Streamlit** web application lets users upload network traffic CSV files, select datasets and trained models, obtain intrusion predictions and examine explanations for individual predictions.

### Project Overview

| Component | Implementation |
|---|---|
| Domain | Cybersecurity and Network Security |
| Project Type | Explainable Deep Learning |
| Detection Approach | Multi-class Network Traffic Classification |
| Datasets | NSL-KDD and UNSW-NB15 |
| Deep Learning Models | DNN, 1D CNN, 2D CNN |
| Explainability Methods | SHAP, LIME, Integrated Gradients |
| Feature Selection | Mutual Information |
| Selected Features | 30 per dataset |
| Web Framework | Streamlit |
| Programming Language | Python |

---

## Problem Statement

Deep Learning-based intrusion detection systems can classify network traffic into normal and attack categories. However, a classification result alone does not explain the reasons behind a security-related prediction. Security analysts may need to understand:

- Why was a particular network record classified as malicious?
- Which network traffic features influenced the prediction?
- Which features contributed positively or negatively to the predicted class?
- Do different explanation techniques identify similar influential features?
- How do different Deep Learning architectures perform across different datasets?

This project therefore combines classification performance evaluation with feature-level prediction explanations.

---

## Project Objectives

1. Develop a Deep Learning-based Network Intrusion Detection System.
2. Evaluate intrusion detection using the NSL-KDD and UNSW-NB15 datasets.
3. Implement DNN, 1D CNN and 2D CNN architectures.
4. Preprocess network traffic data using encoding and scaling techniques.
5. Select informative features using Mutual Information.
6. Integrate SHAP, LIME and Integrated Gradients.
7. Identify the features influencing model predictions.
8. Compare the performance of the Deep Learning architectures.
9. Investigate the consistency of explanations across XAI techniques.
10. Develop an interactive Streamlit application for detection and explanation.

---

## Key Features

- **Multiple Dataset Support:** NSL-KDD and UNSW-NB15.
- **Multiple Deep Learning Models:** DNN, 1D CNN and 2D CNN for both datasets.
- **Feature Selection:** Top 30 features selected independently for each dataset using Mutual Information.
- **Explainable AI:** SHAP, LIME and Integrated Gradients.
- **Interactive Dashboard:** Project information, dataset details, model availability and detection workflow.
- **CSV-Based Detection:** Upload compatible network traffic CSV files.
- **Prediction Confidence:** Predicted classes, confidence values and class probabilities.
- **Prediction Distribution:** Summary of predicted normal and attack categories.
- **Downloadable Results:** Export predictions as a CSV file.
- **Human-Readable Explanations:** Summaries of influential feature contributions.

---

## System Architecture

```mermaid
flowchart TD
    A[Input Datasets] --> B[NSL-KDD]
    A --> C[UNSW-NB15]
    B --> D[Data Preprocessing<br/>Encoding, Scaling, Label Encoding]
    C --> D
    D --> E[Feature Selection<br/>Mutual Information: Top 30]
    E --> F[DNN]
    E --> G[1D CNN]
    E --> H[2D CNN]
    F --> I[Intrusion Classification]
    G --> I
    H --> I
    I --> J[Prediction Results]
    J --> K[SHAP]
    J --> L[LIME]
    J --> M[Integrated Gradients]
    K --> N[Feature Attributions]
    L --> N
    M --> N
    N --> O[Human-Readable Explanation]
    O --> P[Streamlit Application]
```

1. **Dataset Input:** NSL-KDD and UNSW-NB15 provide network traffic records.
2. **Preprocessing:** Raw features are converted into numerical representations.
3. **Feature Selection:** Mutual Information selects the top 30 features for each dataset.
4. **Model Processing:** Selected features are passed to the DNN, 1D CNN or 2D CNN.
5. **Classification:** The model generates class probabilities and predicts the most likely category.
6. **Explainability:** SHAP, LIME and Integrated Gradients explain individual predictions.
7. **Visualization:** Streamlit presents predictions, confidence values, distributions and explanations.

---

## Datasets

### NSL-KDD

A widely used benchmark dataset for network intrusion detection research.

| Description | Details |
|---|---|
| Training Records | 125,973 |
| Testing Records | 22,543 |
| Total Records | 148,516 |
| Original Input Features | 41 |
| Output Categories | 5 |

| Category | Description |
|---|---|
| Normal | Legitimate network activity |
| DoS | Denial of Service |
| Probe | Scanning and information-gathering activity |
| R2L | Remote to Local |
| U2R | User to Root |

### UNSW-NB15

A benchmark dataset containing normal traffic and multiple attack categories.

| Description | Details |
|---|---|
| Training Records | 175,341 |
| Testing Records | 82,332 |
| Total Records | 257,673 |
| Original Input Features | 42 |
| Output Categories | 10 |

| Category | Description |
|---|---|
| Normal | Legitimate network activity |
| Analysis | Analysis-related attacks |
| Backdoor | Backdoor-related activity |
| DoS | Denial of Service |
| Exploits | Exploitation attempts |
| Fuzzers | Fuzzing-related attacks |
| Generic | Generic attack category |
| Reconnaissance | Information-gathering attacks |
| Shellcode | Shellcode-related attacks |
| Worms | Worm-related attacks |

### Why Two Datasets?

Using two datasets allows model behavior and feature explanations to be compared across different traffic representations and attack categories.

---

## Data Preprocessing

- **Data Loading:** The two datasets are loaded separately.
- **Categorical Encoding:** Categorical attributes are converted to numbers using saved encoding objects.
- **Numerical Scaling:** Numerical features are scaled using fitted preprocessing objects.
- **Target Label Encoding:** Attack categories are converted into numerical classes.
- **Feature Selection:** Mutual Information identifies informative features.
- **Data Leakage Prevention:** Preprocessing parameters and feature selection are learned from training data, then applied to testing data and inference.

The application verifies the selected feature order to keep training and prediction consistent.

---

## Feature Selection

**Mutual Information** measures the statistical dependence between an input feature $X$ and the target class $Y$:

```math
I(X;Y) = \sum_{x \in X} \sum_{y \in Y} P(x,y) \log \frac{P(x,y)}{P(x)\,P(y)}
```

where $P(x,y)$ is the joint probability distribution, and $P(x)$ and $P(y)$ are the marginal distributions. Features with higher scores provide more information about the target.

The **top 30 features** are selected independently for each dataset using training data.

---

## Deep Learning Models

### Deep Neural Network (DNN)

Interconnected layers learn relationships between input features. The output of a neuron is:

```math
z = \sum_{i=1}^{n} w_i x_i + b, \qquad a = f(z)
```

where $x_i$ is an input, $w_i$ its weight, $b$ the bias, $f$ the activation function and $a$ the neuron output.

### One-Dimensional CNN (1D CNN)

Convolution over an ordered sequence of input features learns local patterns:

```math
Y[i] = \sum_{k=0}^{K-1} X[i+k]\,W[k] + b
```

where $X$ is the input sequence, $W$ the kernel, $K$ the kernel size and $b$ the bias.

### Two-Dimensional CNN (2D CNN)

Two-dimensional convolution is applied to a reshaped representation of the selected tabular features:

```math
Y(i,j) = \sum_{m} \sum_{n} X(i+m,\,j+n)\,W(m,n) + b
```

It is evaluated to investigate whether 2D convolution can learn useful patterns from the reshaped features.

### Model Configuration

| Dataset | Model 1 | Model 2 | Model 3 |
|---|---|---|---|
| NSL-KDD | DNN | 1D CNN | 2D CNN |
| UNSW-NB15 | DNN | 1D CNN | 2D CNN |

**Total trained model configurations: 6**

---

## Explainable Artificial Intelligence

XAI helps interpret predictions by estimating the contribution of individual input features.

### SHAP (SHapley Additive exPlanations)

Based on Shapley values from cooperative game theory:

```math
\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(M-|S|-1)!}{M!} \left[ f(S \cup \{i\}) - f(S) \right]
```

where $F$ is the set of all features, $M$ the number of features, $S$ a feature subset, $f(S)$ the model output using that subset and $\phi_i$ the contribution of feature $i$.

**Usage:** identifies influential features and visualizes positive and negative contributions to a selected class score for individual records.

### LIME (Local Interpretable Model-Agnostic Explanations)

Approximates the complex model around a particular input with an interpretable one:

```math
\xi(x) = \arg\min_{g \in G} \left[ L(f, g, \pi_x) + \Omega(g) \right]
```

where $f$ is the original model, $g$ the local model, $G$ the set of interpretable models, $L$ the local fidelity loss, $\pi_x$ the locality weighting function and $\Omega(g)$ the complexity penalty.

**Usage:** explains individual predictions through important feature conditions and their positive or negative weights.

### Integrated Gradients (IG)

A gradient-based method that integrates gradients along a path from a baseline input $x'$ to the actual input $x$:

```math
IG_i(x) = (x_i - x'_i) \int_{0}^{1} \frac{\partial F(x' + \alpha (x - x'))}{\partial x_i} \, d\alpha
```

where $F$ is the model output for the selected class and $\alpha$ is the interpolation parameter.

**Implementation:**
- The training-background mean is used as the baseline.
- The application uses 128 integration steps.
- Feature contributions are visualized for the selected prediction.
- Convergence and baseline sensitivity checks are performed during research evaluation.

### Comparison of XAI Methods

| Characteristic | SHAP | LIME | Integrated Gradients |
|---|---|---|---|
| Main Approach | Shapley-value attribution | Local interpretable approximation | Gradient-based attribution |
| Explanation | Feature contributions | Local feature conditions | Feature attributions |
| Model Requirement | Model-agnostic interface | Model-agnostic | Differentiable model |
| Main Purpose | Explain prediction contributions | Explain individual predictions | Attribute output to input features |

### Human-Readable Explanation

The application also summarizes the predicted category, model confidence, influential features and whether each contribution supports or moves away from the selected class.

> **Note:** Explanations describe model behavior. They are not proof of an actual cyberattack or of an attacker's intent.

---

## Mathematical Formulations

### Standardization

```math
Z = \frac{X - \mu}{\sigma}
```

where $\mu$ and $\sigma$ are the training-data mean and standard deviation.

### Softmax

```math
P(y=i \mid x) = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}, \qquad \hat{y} = \arg\max_i P(y=i \mid x)
```

where $z_i$ is the score for class $i$ and $C$ is the number of classes.

### Categorical Cross-Entropy

```math
L = -\sum_{i=1}^{C} y_i \log \hat{y}_i
```

### Accuracy, Precision, Recall and F1-Score

```math
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
```

```math
\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}
```

```math
F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
```

For multi-class classification, accuracy is the number of correctly classified records divided by the total number of records.

### Macro F1-Score

```math
\text{Macro F1} = \frac{1}{C} \sum_{i=1}^{C} F1_i
```

Macro F1 gives equal importance to each class, which is useful for imbalanced multi-class data.

### Spearman Rank Correlation

For rankings without ties:

```math
\rho = 1 - \frac{6 \sum d_i^2}{n(n^2 - 1)}
```

where $d_i$ is the rank difference for feature $i$ and $n$ is the number of ranked features.

### Top-10 Feature Overlap

```math
\text{Overlap}(A,B) = |A \cap B|
```

where $A$ and $B$ are the Top-10 feature lists from two explanation methods. The value ranges from 0 to 10.

---

## Web Application

The Streamlit application uses a white-and-teal interface with three sections.

| Section | What it provides |
|---|---|
| **Dashboard** | Supported datasets, model configurations, XAI methods, selected features, categories and workflow instructions |
| **Run Detection** | Dataset and model selection, CSV upload and preview, predictions, summaries and explanations |
| **About the Project** | Information about the project, datasets, models and explainability methods |

### Prediction Output

- Total records processed, and counts predicted as attack or normal
- Predicted class distribution and chart
- Original records with predicted class, confidence and class probabilities
- Downloadable results in CSV format

### Individual Prediction Explanation

Select a record and view it in four tabs: **SHAP**, **LIME**, **Integrated Gradients** and **Human-readable explanation**.

---

## Application Workflow

```mermaid
flowchart TD
    A[Open Streamlit App] --> B[Project Dashboard]
    B --> C[Select Dataset]
    C --> D[Select Model]
    D --> E[Upload Raw Test CSV]
    E --> F[Run Detection]
    F --> G[Data Preprocessing]
    G --> H[Model Prediction]
    H --> I[Prediction Summary]
    I --> J[Select Individual Record]
    J --> K[Generate SHAP, LIME and IG Explanations]
    K --> L[Human-Readable Explanation]
    L --> M[Download Results CSV]
```

---

## Experimental Results

### NSL-KDD

| Model | Macro F1-Score |
|---|---|
| **DNN** | **48.50%** |
| 1D CNN | 43.48% |
| 2D CNN | 46.18% |

Highest observed accuracy: **2D CNN, 74.33%**

### UNSW-NB15

| Model | Macro F1-Score |
|---|---|
| **DNN** | **40.51%** |
| 1D CNN | 32.51% |
| 2D CNN | 34.53% |

Highest observed accuracy: **DNN, 75.95%**

### Summary

| Dataset | Highest Accuracy | Highest Macro F1-Score |
|---|---|---|
| NSL-KDD | 2D CNN (74.33%) | DNN (48.50%) |
| UNSW-NB15 | DNN (75.95%) | DNN (40.51%) |

### XAI Feature Overlap (Common Top-10 Features)

| Comparison | NSL-KDD | UNSW-NB15 |
|---|---|---|
| SHAP vs LIME | 5 | 4 |
| SHAP vs IG | 6 | 4 |
| LIME vs IG | 6 | 7 |

Features in the Top-10 lists of all three methods:

- **NSL-KDD:** `dst_host_same_src_port_rate`, `dst_host_same_srv_rate`, `logged_in`, `service_private`
- **UNSW-NB15:** `ct_state_ttl`, `dload`, `sttl`

Different techniques identify some common influential features while also producing method-specific rankings.

---

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall correct classifications |
| Precision | Correctness of positive predictions |
| Recall | Proportion of actual positives identified |
| F1-Score | Balance of precision and recall |
| Macro F1-Score | Equal importance to each class |
| Spearman Rank Correlation | Agreement between feature rankings |
| Top-10 Feature Overlap | Common important features between XAI methods |

---

## Technologies Used

| Technology | Purpose | Version |
|---|---|---|
| Python | Main programming language | |
| Streamlit | Web application | 1.67.0 |
| TensorFlow / Keras | Deep Learning, model loading and inference | 2.22.0 |
| NumPy | Numerical operations | 2.5.5 |
| Pandas | Dataset processing | 3.1.2 |
| Scikit-learn | Encoding, scaling and feature selection | 1.6.1 |
| SHAP | Explainable AI | 0.54.1 |
| LIME | Local explanations | 0.2.0.1 |
| Matplotlib | Visualization | 3.11.2 |
| Joblib | Loading preprocessing objects | 1.6.0 |

---

## Project Structure

```text
TRW_WORK/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── deployment_package/
│   ├── kdd_dnn.keras
│   ├── kdd_1d_cnn.keras
│   ├── kdd_2d_cnn.keras
│   ├── unsw_dnn.keras
│   ├── unsw_1d_cnn.keras
│   ├── unsw_2d_cnn.keras
│   ├── metadata.json
│   ├── preprocessing_objects.joblib
│   └── explanation_background.npz
│
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python dependencies |
| `deployment_package/` | Saved models and supporting artifacts |
| `*.keras` | Trained Deep Learning models |
| `metadata.json` | Dataset and selected-feature metadata |
| `preprocessing_objects.joblib` | Saved preprocessing objects |
| `explanation_background.npz` | Background records for explanation methods |
| `README.md` | Project documentation |

---

## Installation and Setup

### Prerequisites

- A Python environment compatible with the listed dependencies
- Git
- Internet connection for installing packages
- Sufficient memory and storage for TensorFlow and the model files

### Steps

**1. Clone the repository**

```bash
git clone https://github.com/Vishnuvardhan200320/TRW_WORK.git
cd TRW_WORK
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate it**

```bash
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Windows Command Prompt
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

**4. Install dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**5. Verify deployment files**

Make sure the model and preprocessing files are present inside `deployment_package/`.

**6. Run the application**

```bash
streamlit run app.py
```

Open the local URL shown in the terminal in your web browser.

---

## How to Use the Application

1. Start the Streamlit application and open the **Dashboard**.
2. Go to **Run Detection**.
3. Select **NSL-KDD** or **UNSW-NB15**.
4. Select **DNN**, **1D CNN** or **2D CNN**.
5. Upload the corresponding raw test CSV file and preview it.
6. Click **Run Intrusion Detection**.
7. View predicted classes, confidence values and class probabilities.
8. Select an individual record.
9. Generate SHAP, LIME and Integrated Gradients explanations.
10. Read the human-readable explanation.
11. Download the results as a CSV file.

---

## Important Implementation Details

- **Dataset Compatibility:** The uploaded CSV must match the selected dataset and contain its expected raw feature columns.
- **Feature Consistency:** Prediction is disabled if the saved feature selector and metadata disagree on the 30-feature order.
- **Model Selection:** The selected dataset determines which group of trained models is loaded.
- **Explanation Baseline:** Integrated Gradients uses the mean of the saved explanation background.
- **Prediction Interpretation:** Confidence is the highest predicted class probability, not a calibrated probability of a real-world attack.
- **CSV-Based Detection:** The application does not capture live packets or monitor a network interface.

---

## Limitations

- Experiments are based on benchmark datasets.
- Performance differs across attack categories.
- Minority attack categories may be harder to identify.
- Different XAI techniques may produce different feature rankings.
- Predictions depend on the quality and compatibility of input data.
- Explanations describe model behavior, not the actual cause or intent of an attack.
- Input is CSV-based rather than live traffic.
- This is an academic research prototype, not a replacement for a production security platform.

---

## Future Enhancements

- Live network traffic capture
- Real-time intrusion detection
- Automated security alerts
- SIEM platform integration
- Evaluation on additional datasets
- Improved minority-class detection
- Advanced Deep Learning architectures
- Deeper XAI reliability and consistency analysis
- Cloud deployment and scalability improvements

---

## Research Contribution

- Comparative evaluation of DNN, 1D CNN and 2D CNN architectures
- Experiments on NSL-KDD and UNSW-NB15
- Mutual Information-based selection of 30 features per dataset
- Integration of SHAP, LIME and Integrated Gradients
- Feature-level interpretation of individual predictions
- Comparison of explanation methods using Top-10 feature overlap
- A Streamlit application for interacting with models and explanations

---

## Conclusion

This project implements and evaluates DNN, 1D CNN and 2D CNN models for classifying network traffic on NSL-KDD and UNSW-NB15. SHAP, LIME and Integrated Gradients improve interpretability by showing how features influence predictions, and a Streamlit application makes detection and explanation interactive. Overall, it combines network security, Deep Learning and XAI to explore a more transparent approach to intrusion detection.

---

## Author

**Project Title:** Explainable Deep Learning-Based Network Intrusion Detection Using NSL-KDD and UNSW-NB15 Datasets

**GitHub Repository:** https://github.com/Vishnuvardhan200320/TRW_WORK

## Acknowledgement

This project uses publicly available benchmark datasets and open-source Python libraries for academic and research purposes. Thanks to the maintainers of NSL-KDD and UNSW-NB15 and the communities behind Python, TensorFlow, Streamlit, Scikit-learn, SHAP and LIME.

---

*Built with Python, Deep Learning and Explainable AI.*
