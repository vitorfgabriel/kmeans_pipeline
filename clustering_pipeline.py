
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy import stats

class OutlierRemover(BaseEstimator, TransformerMixin):
    """
    Custom transformer for outlier removal.
    Note: In a standard sklearn Pipeline, transformers usually return the same number of samples
    unless designed for resampling. This transformer WILL reduce the number of samples.
    """
    def __init__(self, method='iqr', factor=1.5, z_threshold=3):
        self.method = method
        self.factor = factor
        self.z_threshold = z_threshold
        self.mask_ = None

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        # Convert to dataframe if numpy array for easier handling
        is_df = isinstance(X, pd.DataFrame)
        X_df = X if is_df else pd.DataFrame(X)
        
        if self.method == 'iqr':
            Q1 = X_df.quantile(0.25)
            Q3 = X_df.quantile(0.75)
            IQR = Q3 - Q1
            # Keep rows where ALL columns are within bounds? Or ANY?
            # Usually we remove if ANY column is an outlier.
            # Here: Remove rows that have at least one outlier value
            outlier_condition = ((X_df < (Q1 - self.factor * IQR)) | (X_df > (Q3 + self.factor * IQR))).any(axis=1)
            self.mask_ = ~outlier_condition
            
        elif self.method == 'zscore':
            z_scores = np.abs(stats.zscore(X_df))
            outlier_condition = (z_scores > self.z_threshold).any(axis=1)
            self.mask_ = ~pd.Series(outlier_condition, index=X_df.index)
            
        elif self.method == 'isolation_forest':
            iso = IsolationForest(contamination='auto', random_state=42)
            preds = iso.fit_predict(X_df)
            self.mask_ = preds != -1
            self.mask_ = pd.Series(self.mask_, index=X_df.index)
            
        else:
            # No filtering
            self.mask_ = pd.Series(True, index=X_df.index)

        X_filtered = X_df[self.mask_]
        
        if not is_df:
            return X_filtered.values
        return X_filtered

class ClusterPipelineFactory:
    """
    Factory to create the clustering pipeline.
    """
    @staticmethod
    def create_pipeline(scaler_type='standard', outlier_method=None, k=3, random_state=42):
        steps = []
        
        # 1. Outlier Removal (Optional in pipeline, but usually done before if using Pipeline wrapper)
        # Note: If used inside Pipeline.transform, it might break downstream if labels are expected.
        # But for strictly unsupervised Pipeline.fit_predict, it works if we handle it carefully.
        # However, typically outlier removal is a pre-processing step before the pipeline or 
        # implemented as a transformer that returns modified X.
        if outlier_method:
            steps.append(('outlier_remover', OutlierRemover(method=outlier_method)))

        # 2. Scaling
        if scaler_type == 'minmax':
            steps.append(('scaler', MinMaxScaler()))
        elif scaler_type == 'standard':
            steps.append(('scaler', StandardScaler()))
        elif scaler_type == 'robust':
            steps.append(('scaler', RobustScaler()))
        
        # 3. Clustering
        steps.append(('kmeans', KMeans(n_clusters=k, random_state=random_state)))
        
        return Pipeline(steps)

def determine_optimal_k(X, k_range, scaler):
    """
    Calculates metrics for a range of K to help determine the optimal number.
    Returns a dataframe of metrics.
    """
    results = []
    
    # Scale once for analysis
    X_scaled = scaler.fit_transform(X)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        
        inertia = kmeans.inertia_
        sil = silhouette_score(X_scaled, labels)
        calinski = calinski_harabasz_score(X_scaled, labels)
        davies = davies_bouldin_score(X_scaled, labels)
        
        results.append({
            'k': k,
            'Inertia (Elbow)': inertia,
            'Silhouette': sil,
            'Calinski-Harabasz': calinski,
            'Davies-Bouldin': davies
        })
        
    return pd.DataFrame(results)

def plot_k_metrics(metrics_df):
    """
    Plots the metrics from determine_optimal_k.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    sns.lineplot(data=metrics_df, x='k', y='Inertia (Elbow)', ax=axes[0,0], marker='o')
    axes[0,0].set_title('Elbow Method (Inertia)')
    
    sns.lineplot(data=metrics_df, x='k', y='Silhouette', ax=axes[0,1], marker='o', color='orange')
    axes[0,1].set_title('Silhouette Score (Higher is better)')
    
    sns.lineplot(data=metrics_df, x='k', y='Calinski-Harabasz', ax=axes[1,0], marker='o', color='green')
    axes[1,0].set_title('Calinski-Harabasz (Higher is better)')
    
    sns.lineplot(data=metrics_df, x='k', y='Davies-Bouldin', ax=axes[1,1], marker='o', color='red')
    axes[1,1].set_title('Davies-Bouldin (Lower is better)')
    
    plt.tight_layout()
    plt.show()

def evaluate_clustering(X, labels):
    """
    Evaluates specific clustering results and returns text interpretation.
    """
    sil = silhouette_score(X, labels)
    cal = calinski_harabasz_score(X, labels)
    dav = davies_bouldin_score(X, labels)
    
    # Simple thresholds for qualitative assessment (Heuristic)
    sil_rating = 'Ótima' if sil > 0.6 else ('Média' if sil > 0.4 else 'Ruim')
    
    # CH and DB vary a lot by data scale/shape, hard to set global thresholds.
    # We will just report them relative to general expectations or skip rating for now.
    # But user requested "Ótima/Média/Ruim".
    # Davies-Bouldin: closer to 0 is better. < 1 is usually good.
    dav_rating = 'Ótima' if dav < 1.0 else ('Média' if dav < 1.5 else 'Ruim')
    
    metrics = {
        'Silhouette': {'value': sil, 'rating': sil_rating},
        'Calinski-Harabasz': {'value': cal, 'rating': 'N/A (Comparativo)'},
        'Davies-Bouldin': {'value': dav, 'rating': dav_rating}
    }
    
    overall = "Confiável" if (sil_rating in ['Ótima', 'Média'] and dav_rating in ['Ótima', 'Média']) else "Pouco Confiável"
    
    return metrics, overall

def generate_sql_case_when(X, labels, feature_names):
    """
    Trains a Decision Tree to explain clusters and generates a SQL CASE WHEN statement.
    Performs a small parameter search to find optimal tree depth for explanation.
    """
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
    from sklearn.preprocessing import label_binarize

    # Setup GridSearch for parameters
    dt = DecisionTreeClassifier(random_state=42)
    param_grid = {
        'max_depth': [3, 4, 5],
        'min_samples_leaf': [1, 5, 10],
        'criterion': ['gini', 'entropy']
    }
    
    # Using cv=3 for a quick search
    grid = GridSearchCV(dt, param_grid, cv=3, scoring='accuracy')
    grid.fit(X, labels)
    
    clf = grid.best_estimator_
    preds = clf.predict(X)
    
    print("\n--- Explanatory Decision Tree Performance ---")
    print(f"Best Parameters: {grid.best_params_}")
    print(f"Accuracy: {accuracy_score(labels, preds):.4f}")
    
    # Calculate ROC AUC if possible
    try:
        classes = sorted(list(set(labels)))
        if len(classes) == 2:
            probs = clf.predict_proba(X)[:, 1]
            auc = roc_auc_score(labels, probs)
            print(f"ROC AUC: {auc:.4f}")
        elif len(classes) > 2:
            probs = clf.predict_proba(X)
            auc = roc_auc_score(labels, probs, multi_class='ovr')
            print(f"ROC AUC (OvR): {auc:.4f}")
    except Exception as e:
        print(f"Could not calculate ROC AUC: {e}")

    print("\nClassification Report:")
    print(classification_report(labels, preds))

    # Custom recursive function to traverse tree and build SQL
    from sklearn.tree import _tree
    
    def tree_to_sql(tree, feature_names):
        tree_ = tree.tree_
        feature_name = [
            feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
            for i in tree_.feature
        ]
        
        sql_lines = []
        
        def recurse(node, condition_path):
            if tree_.feature[node] != _tree.TREE_UNDEFINED:
                name = feature_name[node]
                threshold = tree_.threshold[node]
                
                # Left child (<=)
                recurse(tree_.children_left[node], condition_path + [f"{name} <= {threshold:.4f}"])
                # Right child (>)
                recurse(tree_.children_right[node], condition_path + [f"{name} > {threshold:.4f}"])
            else:
                layout = " AND ".join(condition_path)
                value = np.argmax(tree_.value[node])
                sql_lines.append(f"  WHEN {layout} THEN 'Cluster {value}'")

        if tree_.node_count > 0:
            recurse(0, [])
        
        return "CASE\n" + "\n".join(sql_lines) + "\n  ELSE 'Outros'\nEND"

    return tree_to_sql(clf, feature_names)

