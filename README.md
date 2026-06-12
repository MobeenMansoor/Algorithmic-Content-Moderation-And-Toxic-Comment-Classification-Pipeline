# 🛡️ Algorithmic Content Moderation & Toxic Comment Classification Pipeline

A comprehensive machine learning pipeline demonstrating the evolution from a raw AI-generated baseline to a robust, ethical, secure, and sustainable text classification system. This project detects toxic comments while mitigating demographic bias, preventing injection attacks, and minimizing computational carbon footprints.

---

## 📑 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Machine Learning Architecture](#machine-learning-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Ethical, Security & Sustainability Framework](#ethical-security--sustainability-framework)
- [Contributors](#contributors)
- [License](#license)

---

## Overview

This project was built to address the critical challenges in automated content moderation systems. It takes a phased approach, starting with a basic text classification model and refining it to incorporate essential real-world constraints. The pipeline is designed not just for high accuracy, but for fairness across demographic groups, resilience against adversarial inputs (like XSS), and resource efficiency through intelligent caching and model compression.

---

## Features

### 🧠 Machine Learning Features
| Feature | Description |
|---|---|
| **Text Classification** | Evaluates and flags toxic comments using NLP techniques. |
| **Model Compression** | Uses Truncated SVD dimensionality reduction to decrease memory footprints and speed up inference. |
| **Caching Mechanism** | Implements `joblib` memory caching to avoid redundant computation, optimizing the sustainability of the pipeline. |

### ⚖️ Ethics & Fairness
| Feature | Description |
|---|---|
| **Bias Detection** | Evaluates False Positive Rates across demographic groups to ensure minority identities aren't disproportionately flagged. |
| **Fairlearn Integration** | Leverages the Fairlearn library to systematically generate metrics and detect fairness disparities. |

### 🛡️ Security
| Feature | Description |
|---|---|
| **Input Validation** | Rejects suspiciously long inputs, protecting against buffer overflow risks. |
| **XSS Prevention** | Scans for and drops malicious script injection payloads before processing. |
| **Audit Logging** | Maintains logs of security incidents (`security_audit.log`) for review and monitoring. |

---

## Technology Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3 |
| **Machine Learning** | Scikit-learn, Pandas, Numpy, Joblib |
| **Ethics & Fairness** | Fairlearn |
| **Data Processing** | Regex (`re`), custom validation pipelines |

---

## Project Structure

```
Algorithmic-Content-Moderation-And-Toxic-Comment-Classification-Pipeline/
├── 1_baseline_ai_generated.py           # Initial AI-generated baseline model
├── 2_human_refined.py                   # Human-refined modeling script
├── 3_ethics_security_sustainability.py  # Advanced pipeline with fairness, security, and caching
├── 5_sustainability_benchmark.py        # Scripts to evaluate the computational efficiency
├── Ethics_Report.md                     # Deep dive into bias and fairness considerations
├── Security_Checklist.md                # System security and vulnerability mitigations
├── Sustainability_Report.txt            # Analysis of model compression and energy usage
├── Assignment 1.docx                    # Detailed assignment instructions and context
├── pipeline_cache/                      # Joblib caching directory
├── compressed_toxic_model.joblib        # Serialized, compressed ML model
└── security_audit.log                   # Logs of captured malicious inputs
```

---

## Machine Learning Architecture

### 📊 Text Vectorization
The system converts natural language comments into numerical data using `TfidfVectorizer` (Term Frequency-Inverse Document Frequency) restricted to a maximum number of features.

### 📉 Dimensionality Reduction
A custom `SafeTruncatedSVD` transformer compresses the sparse matrix output by TF-IDF, capturing the most critical semantic dimensions while massively reducing the computational requirements.

### 🤖 Classification
A `LogisticRegression` model is trained on the compressed representations to distinguish between toxic and safe inputs.

---

## Installation

### Prerequisites
- **Python 3.8+**
- **pip**

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/MobeenMansoor/Algorithmic-Content-Moderation-And-Toxic-Comment-Classification-Pipeline.git
   cd Algorithmic-Content-Moderation-And-Toxic-Comment-Classification-Pipeline
   ```

2. **Install Dependencies**
   ```bash
   pip install pandas numpy scikit-learn fairlearn joblib
   ```

---

## Usage

You can run the pipelines sequentially to observe the progression of the model:

1. **Run the baseline model**
   ```bash
   python 1_baseline_ai_generated.py
   ```

2. **Run the human-refined model**
   ```bash
   python 2_human_refined.py
   ```

3. **Run the final, optimized pipeline (Ethics, Security, Sustainability)**
   ```bash
   python 3_ethics_security_sustainability.py
   ```

4. **Evaluate sustainability improvements**
   ```bash
   python 5_sustainability_benchmark.py
   ```

---

## Ethical, Security & Sustainability Framework

- **Fairness First:** Identity phrases (e.g., "I am a woman", "Black lives matter") are often incorrectly flagged by naive models due to historical biases. We use Fairlearn to track disparity in these False Positive Rates.
- **Defensive Design:** ML systems are software systems. Our pipeline includes standard application security practices, such as sanitizing and validating raw string inputs before they ever reach the vectorizer.
- **Green AI:** Retraining models is expensive. By persisting transformer states via caching, we dramatically reduce the compute cycles needed during iterative development.

---

## Contributors

| Name | Role |
|---|---|
| Mobeen Mansoor | Developer |

---

## License

This project was developed as a university course project focusing on the intersection of Machine Learning, Artificial Intelligence, and Ethics.

---
