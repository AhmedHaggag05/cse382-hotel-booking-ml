"""The CSE382 dashboard roster and its fitted artifact names."""

MODEL_SPECS = (
    ("decision-tree", "Decision Tree", "Classification", "dashboard_decision-tree_before.joblib", "dashboard_decision-tree_after.joblib"),
    ("gaussian-nb", "Gaussian Naive Bayes", "Classification", "dashboard_gaussian-nb_before.joblib", "dashboard_gaussian-nb_after.joblib"),
    ("rf-classifier", "Random Forest Classifier", "Classification", "dashboard_rf_classifier_before.joblib", "dashboard_rf_classifier_after.joblib"),
    ("knn", "K-Nearest Neighbors", "Regression", "dashboard_knn_before.joblib", "dashboard_knn_after.joblib"),
    ("linear-regression", "Linear Regression / ElasticNet", "Regression", "dashboard_linear-regression_before.joblib", "dashboard_linear-regression_after.joblib"),
    ("rf-regression", "Random Forest Regressor", "Regression", "dashboard_rf_regression_before.joblib", "dashboard_rf_regression_after.joblib"),
    ("gmm", "Gaussian Mixture Model", "Clustering", "dashboard_gmm_before.joblib", "gmm_clustering.joblib"),
    ("kmeans", "K-Means", "Clustering", "dashboard_kmeans_before.joblib", "dashboard_kmeans_after.joblib"),
    ("dbscan", "DBSCAN", "Clustering", "dashboard_dbscan_before.joblib", "dashboard_dbscan_after.joblib"),
)
