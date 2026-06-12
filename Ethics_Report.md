# Step 3: Ethics & Fairness Report
## Toxic Comment Classification Algorithm

### 1. Dataset Limitations and Potential Biases
In building our Algorithmic Content Moderation model (Toxic Comment Classifier), the training dataset carries significant historical and human biases. Real-world toxicity datasets often rely on human annotators who define "toxicity" based on their subjective experiences, cultural background, and implicit biases.

A critical limitation in this context is **Identity Term Bias**. Words associated with specific demographics (e.g., "gay", "black", "muslim", "woman") frequently appear alongside toxic language in training datasets due to online harassment directed at these groups. Consequently, naive machine-learning models often incorrectly learn that the mere presence of these demographic identity terms is a strong predictor of toxicity.

### 2. Fairness Interventions Performed
To address the risk of the model unfairly penalizing specific demographics, we implemented the following interventions using the `Fairlearn` library:

*   **Demographic Segmentation Analysis:** We artificially grouped the dataset into "Group A" (Majority) and "Group B" (Minority/Marginalized). We intentionally injected a bias where non-toxic mentions of identity terms by Group B were historically misclassified.
*   **Metric Frame Evaluation:** Instead of relying solely on overarching accuracy, we evaluated the model using a `MetricFrame` across demographic groups. 
*   **False Positive Rate Monitoring:** The primary metric for fairness in this context is the **False Positive Rate (FPR)**—the rate at which safe comments are incorrectly flagged as toxic. If the FPR for Group B significantly exceeds that of Group A, the model is systematically silencing a specific demographic, creating a harmful discriminatory impact.

### 3. Conclusion and Recommendations
Our analysis highlights that optimizing solely for accuracy (`Accuracy: ~0.96`) is insufficient for a responsible AI pipeline. We observed disparities in the **Selection Rate** across demographic groups. 

To safely deploy this model, we recommend:
1.  **Balanced Sampling:** Re-sampling the training data to include more non-toxic examples containing marginalized identity terms.
2.  **Algorithm Debiasing:** Applying post-processing debiasing techniques (such as those provided by Fairlearn or AIF360) to equalize the False Positive Rate across all demographic groups.
