# NYC Taxi Trip Duration Prediction

An end-to-end machine learning and deep learning solution for the [Kaggle NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration) competition. This project predicts the total ride duration of taxi trips in New York City using spatial geometry transformations, unsupervised clustering, and a blended ensemble of a Neural Network with Entity Embeddings and Gradient Boosted Decision Trees.

## Key Highlights & Feature Engineering

* **Spatial Grid Alignment (PCA):** Rotates raw pickup and dropoff coordinates by ~29° to align with Manhattan's physical avenue and street grid, producing accurate `pca_manhattan_dist` block-distance proxies rather than diagonal "as-the-crow-flies" approximations[cite: 1].
* **Neighborhood Traffic Zones (MiniBatch K-Means):** Partitions 1.45M+ NYC coordinate pairs into 100 distinct spatial clusters to capture localized congestion patterns (e.g., Midtown gridlock vs. highway access)[cite: 1].
* **Landmark Traversal & Bearing:** Computes minimum segment-to-point Haversine distances and binary traversal flags for major traffic bottlenecks and transit hubs (Times Square, JFK, LGA, Penn Station, Grand Central), alongside trip direction bearings[cite: 1].
* **Temporal & Outlier Filtering:** Extracts fractional hours, day of week, weekend indicators, and seasonal flags while filtering GPS anomalies and extreme duration outliers (`< 10s` or `> 24h`)[cite: 1].

## Model Architecture & Ensembling

The target variable (`trip_duration`) is log-transformed (`log1p`) so that optimizing MSE/Huber loss directly aligns with the competition's **RMSLE** evaluation metric[cite: 1]:

1. **Deep Neural Network (TensorFlow / Keras):**
   * **Entity Embeddings:** Maps discrete categorical features (`vendor_id`, `passenger_count`, `day`, `month`, `pickup_cluster`, `dropoff_cluster`) into dense vector representations[cite: 1].
   * **Dense Backbone:** Concatenates embeddings with `StandardScaler`-normalized continuous features through a `128 → 64 → 32` Dense architecture with `BatchNormalization`, `Dropout(0.2)`, `Adam(clipnorm=1.0)`, and `Huber` loss[cite: 1].
2. **Gradient Boosting (`HistGradientBoostingRegressor`):**
   * Configured inside a Scikit-Learn `ColumnTransformer` pipeline to capture sharp, non-linear geographic boundaries[cite: 1].
3. **Log-Space Blending:**
   * Combines predictions in log-space (`0.7 * ANN + 0.3 * HistGBM`) before applying `expm1` and clipping bounds (`10s` to `86,400s`)[cite: 1].

## Project Structure

```text
├── nyc_taxi_trip_duration.ipynb   # Main Kaggle notebook (EDA, feature engineering, ANN & GBDT training, inference)
├── README.md                      # Project documentation
└── .gitignore                     # Excludes raw Kaggle datasets and large submission CSVs