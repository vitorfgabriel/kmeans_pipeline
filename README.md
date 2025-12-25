# Clustering Pipeline Project

This project implements a complete, configurable clustering pipeline using `scikit-learn`. It includes outlier removal, automatic K determination, evaluation metrics, and business-friendly SQL interpretation.

## Files Structure

### 1. `clustering_pipeline.py`
The core Python module containing reusable classes:
*   `OutlierRemover`: Custom transformer for filtering outliers via IQR, Z-Score, or Isolation Forest.
*   `ClusterPipelineFactory`: Helper to create scikit-learn pipelines with scaling and clustering.
*   `determine_optimal_k`: Calculates metrics (Elbow, Silhouette, etc.) for a range of clusters.
*   `evaluate_clustering`: specific function to assess cluster quality and provide text interpretation.
*   `generate_sql_case_when`: Converts the clustering logic into a SQL `CASE WHEN` statement using a Decision Tree.

### 2. `clustering_demo.ipynb`
A Jupyter Notebook demonstrating the entire workflow:
*   Generating/Loading data.
*   Visualizing outlier removal.
*   Determining the optimal number of clusters ($k$).
*   Training the final pipeline.
*   Visualizing results (PCA) and Metrics.
*   Generating the SQL logic for deployment.
*   Exporting the model (`.pkl`).

### 3. `verify_pipeline.py`
A script used to test and verify the pipeline's logic programmatically.

## Installation

1.  **Environment Setup**:
    It is recommended to use a virtual environment.
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Running the Demo
Open the notebook `clustering_demo.ipynb` in Jupyter:
```bash
jupyter notebook clustering_demo.ipynb
```
Follow the cells to see the step-by-step execution.

### Using the Module in Your Code
```python
import pandas as pd
import clustering_pipeline as cp

# Load data
df = pd.read_csv('your_data.csv')

# 1. Pipeline Creation
pipeline = cp.ClusterPipelineFactory.create_pipeline(
    scaler_type='standard',
    outlier_method='iqr',
    k=4
)

# 2. Fit (Note: Outlier removal may reduce dataset size)
pipeline.fit(df)

# 3. Get Labels
# Access the kmeans step labels directly or predict
labels = pipeline.named_steps['kmeans'].labels_
```
