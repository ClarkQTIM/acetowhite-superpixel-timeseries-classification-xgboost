# Colposcopy Time Series Classification

> **A machine learning pipeline for classifying expert rater agreement levels in colposcopy image sequences using time series analysis and XGBoost.**

---

## Publication

**Automating the Detection of Acetowhite Lesions by Classification of Colposcopy Time Series Images**

Chiang CL, Befano B, Xue Z, Rodriguez AC, Desai KT, Jeronimo J, Gage JC, Wentzensen N, Schiffman M, Duran R  
*Journal of Lower Genital Tract Disease* (2026)  
https://journals.lww.com/jlgtd/fulltext/2026/01000/automating_the_detection_of_acetowhite_lesions_by.6.aspx

### Abstract

**Objective**  
Cervical acetowhitening is a strong visual cue for lesion identification; however, clinician opinions are subjective and inconsistent. To provide objective evaluation, a machine learning model that enhances colposcopy by automating acetowhite lesion detection in cervical time-series images was developed.

**Methods**  
A dataset of time-series images collected during 238 colposcopy examinations, where in each case, acetowhitening areas had been annotated by 5 expert colposcopists, was utilized. After preprocessing the images, which included aligning them and extracting the cervix by bounding-box detection, the time-series images were divided into discrete segments, and the transient visual changes were extracted as local statistical features. Using the local agreement levels of the reviewers' predictions for the presence of a lesion, a machine learning model was trained to classify the time-series data and generate synthetic annotations.

**Results**  
The model-generated synthetic acetowhite lesion maps aligned well with the experts' annotations. In a subset of cases with localized histology results from punch biopsy, model predictions correlated well with histopathology, highlighting potential for clinical utility.

**Conclusions**  
The proposed method was effective in mimicking expert colposcopists in identifying lesions based on classification of time-series images and outputs correlated with histology. Application of a machine learning model in the clinical setting may streamline lesion identification, support clinician decision-making for punch biopsy, and eventually improve accuracy in detecting precancerous lesions.

---

## Project Overview

This repository reproduces the methodology for analyzing colposcopy image time series to predict expert rater agreement levels (None/Low/Med/High). The pipeline processes 17-timepoint image sequences (0-124 seconds after acetic acid application), extracts super-pixel-level time series, performs K-means clustering, extracts statistical features, and trains XGBoost models using 5-fold cross-validation.

**Key Features:**
- Super-pixel time series extraction from colposcopy images
- Normalization, EWMA smoothing, and quality control
- K-means clustering with slope-based reordering
- Statistical feature extraction (AUC, Max Value, Time-to-Rise, Mean, Std)
- Exhaustive hyperparameter search via 5-fold cross-validation
- Final model training with optimal features
- Inference pipeline for generating spatial prediction maps

---

## Repository Structure
```
acetowhite-superpixel-timeseries-classification/
├── src/                                      # Python scripts
│   ├── 00_extract_timeseries.py             # Time series extraction
│   ├── 02_kfold_model_training.py           # K-fold CV & training
│   ├── 03_aggregate_kfold_results.py        # Aggregate K-fold results
│   ├── 04_create_agreement_map.py           # Inference script
│   └── legacy/                               # Deprecated scripts (not used in paper)
│       ├── 01_clustering_and_features.py    # Train/val/test workflow (unused)
│       ├── create_agreement_map_registration.py
│       ├── final_model_training.py
│       ├── image_classification.py
│       ├── timeseries_classification.py
│       └── visualization.py
├── bash_scripts/                            # Inference automation
│   ├── run_biopsy_inference.sh              # Batch inference (20 patients)
│   └── run_known_annotation_inference.sh    # Validation inference (4 patients)
├── training/                                # Model training outputs
│   └── Four_Class_5Fold/
│       ├── Original_Training/               # Step 1: Hyperparameter search
│       │   ├── validation_results0-4.csv    # All feature combinations tested
│       │   ├── averaged_results.csv         # Averaged across folds
│       │   └── feature_extraction_args.json
│       └── Specific_Feature_Training/       # Step 3: Final models
│           ├── xgboost_model0-4.json        # 5 trained models
│           ├── 10_subtract_fold_0-4.pkl     # 5 cluster centroids
│           ├── validation_results0-4.csv    # Best features only
│           ├── patient_splits.csv           # Fold assignments
│           └── feature_extraction_args.json
├── Inference_paper/                         # Inference results (paper outputs)
│   ├── Biopsy_Analysis/
│   │   └── Four_Class/
│   │       ├── 00030/                       # 20 patient folders
│   │       │   ├── 00030_inference_map.png
│   │       │   ├── 00030_inference_map_ker_size_6.png
│   │       │   ├── 00030_inference_map_ker_size_12.png
│   │       │   ├── 00030_blank_map*.png
│   │       │   ├── 00030_feature_csv.csv
│   │       │   └── 00030_args.json
│   │       └── ...
│   └── Known_Annotations/
│       ├── 00133_img056.bmp                 # Figure 1 from paper
│       └── Four_Class/
│           ├── 00053/                       # 4 validation patient folders
│           │   ├── 00053_inference_map*.png
│           │   ├── 00053_annotation.png     # Ground truth
│           │   ├── 00053_dice_result.png    # Comparison
│           │   └── ...
│           └── ...
├── README.md
├── requirements_full.txt
└── .gitignore
```

---

## Complete Workflow

### Prerequisites

**Input Data:**
- Registered colposcopy images (17 timepoints per patient)
- Expert annotation masks (agreement levels)
- Bounding box CSV (optional cropping)
- Histology labels CSV

**Key Parameters:**
- **Segmentation:** Grid-based (5×5 pixels per super-pixel)
- **Normalization:** Subtract baseline (`subtract`)
- **Quality Control Threshold:** 0.1
- **Number of Classes:** 4 (None, Low, Med, High)
- **K-fold Splits:** 5 (patient-level)
- **Number of Clusters:** 10

---

### Step 0: Extract Time Series from Raw Images

**Script:** `00_extract_timeseries.py`

**Purpose:** Process raw colposcopy image sequences into super-pixel time series data.

**Command:**
```bash
python 00_extract_timeseries.py \
  --data_dir /path/to/DysisImageMaskRegistration \
  --reg_image_dir registered_images \
  --reg_mask_dir registered_masks \
  --bb_csv /path/to/bounding_boxes.csv \
  --label_csv /path/to/histology_labels.csv \
  --num_classes 4 \
  --width 768 \
  --height 1024 \
  --subsection_size 5 \
  --grid_flag True \
  --full_time_series_flag True \
  --save_dir /path/to/output/dictionaries \
  --timeseries_save_name grid_5_bb_four_class_voting_timeseries \
  --voting_save_name grid_5_bb_four_class_voting_timeseries_vote_outcomes \
  --segmentation_save_name grid_5_bb_four_class_voting_segmentations
```

**Outputs:**
- `grid_5_bb_four_class_voting_timeseries.pkl` - Time series data
- `grid_5_bb_four_class_voting_timeseries_vote_outcomes.pkl` - Voting labels
- `grid_5_bb_four_class_voting_segmentations.pkl` - Segmentation maps
- `timeseries_extraction_args.json` - Extraction parameters

---

### Step 1: K-Fold Hyperparameter Search

**Script:** `02_kfold_model_training.py` (Run #1)

**Purpose:** Exhaustively search all combinations of cluster distances and statistical features across 5 folds.

**Configuration Required:**
Edit the script to **uncomment** the full feature combination generation code:
```python
# Features
feat_columns = ['AUC', 'Max_Val', 'TTR', 'Mean', 'Std']
cluster_nums = [0, 10]  # 0 = features only, 10 = 10-cluster distances

all_combinations = []
all_subsets = list(chain.from_iterable(combinations(feat_columns, r) for r in range(len(feat_columns) + 1)))

for num in cluster_nums:
    for subset in all_subsets:
        combined_set = set(subset)
        combined_set.add(num)
        all_combinations.append(combined_set)
all_combinations.remove({0})

# COMMENT OUT THIS SECTION:
# '''
# Specific feature Set
# '''
# all_combinations = [{10, 'Std', 'Mean', 'Max_Val'}]
```

**Command:**
```bash
python 02_kfold_model_training.py \
  --timeseries_dict /path/to/grid_5_bb_four_class_voting_timeseries.pkl \
  --voting_dict /path/to/grid_5_bb_four_class_voting_timeseries_vote_outcomes.pkl \
  --norm_type subtract \
  --qc_cutoff 0.1 \
  --graph_output_dir /path/to/Four_Class_5Fold \
  --args_json_save_path /path/to/Four_Class_5Fold/feature_extraction_args.json \
  --val_results /path/to/Four_Class_5Fold/validation_results
```

**Outputs:**
- `validation_results0.csv` through `validation_results4.csv` - Results for all feature combinations (one per fold)
- `patient_splits.csv` - Patient assignments per fold
- `feature_extraction_args.json` - Training arguments

---

### Step 2: Aggregate K-Fold Results

**Script:** `03_aggregate_kfold_results.py`

**Purpose:** Average AUC scores across all 5 folds to identify the best feature combination.

**Configuration Required:**
Edit the script to update the directory path:
```python
directory_with_k_fold = '/path/to/Four_Class_5Fold'
```

**Command:**
```bash
python 03_aggregate_kfold_results.py
```

**Outputs:**
- `averaged_results.csv` - Mean AUC for each feature combination (sorted by performance)

**Best Features Identified:** `{10, 'Std', 'Mean', 'Max_Val'}`
- 10 cluster distances
- Standard Deviation
- Mean
- Max Value

---

### Step 3: Train Final Models with Best Features

**Script:** `02_kfold_model_training.py` (Run #2)

**Purpose:** Train final production models using the optimal features from Step 2.

**Configuration Required:**
Edit the script to **uncomment** the "Specific feature Set" section:
```python
# Features
feat_columns = ['AUC', 'Max_Val', 'TTR', 'Mean', 'Std']
cluster_nums = [0, 10]

# COMMENT OUT THE FULL SEARCH CODE

'''
Specific feature Set
'''
all_combinations = [{10, 'Std', 'Mean', 'Max_Val'}]  # Best features from Step 2
'''
End specific feature set
'''
```

**Command:**
```bash
python 02_kfold_model_training.py \
  --timeseries_dict /path/to/grid_5_bb_four_class_voting_timeseries.pkl \
  --voting_dict /path/to/grid_5_bb_four_class_voting_timeseries_vote_outcomes.pkl \
  --norm_type subtract \
  --qc_cutoff 0.1 \
  --graph_output_dir /workstation_directory/cervical_time_series_xgboost_classification/training/Four_Class_5Fold/Specific_Feature_Training \
  --args_json_save_path /workstation_directory/cervical_time_series_xgboost_classification/training/Four_Class_5Fold/Specific_Feature_Training/feature_extraction_args.json \
  --val_results /workstation_directory/cervical_time_series_xgboost_classification/training/Four_Class_5Fold/Specific_Feature_Training/validation_results
```

**Outputs:**
- `xgboost_model0.json` through `xgboost_model4.json` - Trained XGBoost models (one per fold)
- `10_subtract_fold_0.pkl` through `10_subtract_fold_4.pkl` - K-means cluster centroids (one per fold)
- `validation_results0.csv` through `validation_results4.csv` - Validation results with best features only
- `patient_splits.csv` - Patient-level fold assignments
- `Grid_5_BB_Two_Class_Clustering_Val_Results_10_subtract.png` - Clustering visualization
- `feature_extraction_args.json` - Training arguments

---

### Step 4: Inference on New Patients

**Script:** `create_agreement_map.py`

**Purpose:** Generate spatial prediction maps showing expert rater agreement levels for new patients.

We provide two inference workflows:

#### **4A: Biopsy Analysis (20 Patients)**

Run inference on 20 biopsy-confirmed patients for clinical analysis.

**Command:**
```bash
bash run_biopsy_inference_four_class.sh
```

**Configuration:** Edit the script to set:
```bash
WORKSTATION_DIRECTORY="/your/path/cervical_time_series_xgboost_classification"
```

**Patients:**
```
00030, 00037, 00051, 00086, 00109, 00113, 00132, 00140, 00144, 00150,
00158, 00159, 00168, 00171, 00204, 00218, 00243, 00269, 00270, 00295
```

**Outputs (per patient):**
- `{patient}_inference_map.png` - Raw prediction map
- `{patient}_inference_map_ker_size_6.png` - Cleaned with 6×6 kernel
- `{patient}_inference_map_ker_size_12.png` - Cleaned with 12×12 kernel
- `{patient}_blank_map.png` - Transparent overlays (all kernel sizes)
- `{patient}_annotation.png` - Ground truth annotation
- `{patient}_dice_result.png` - Comparison with Dice scores
- `{patient}_feature_csv.csv` - Extracted features
- `{patient}_args.json` - Inference parameters

---

#### **4B: Known Annotations (4 Validation Patients)**

Run inference on 4 patients with high-quality annotations for model validation.

**Command:**
```bash
bash run_known_annotations_inference_four_class.sh
```

**Configuration:** Edit the script to set:
```bash
WORKSTATION_DIRECTORY="/your/path/cervical_time_series_xgboost_classification"
```

**Patients:**
```
00053, 00620, 01873, 02875
```

**Note:** Uses Fold 3 model (`xgboost_model3.json`) to ensure validation patients were held out during training.

**Outputs:** Same as 4A (per patient)

---

## Pipeline Summary

### What Happens in Each Step

**Step 0 (Extract Timeseries):**
1. Load registered image sequences (17 timepoints)
2. Segment into super-pixels (5×5 grid)
3. Extract median green channel intensity per super-pixel → time series
4. Record expert agreement votes per super-pixel

**Step 1 (Hyperparameter Search):**
1. Load raw time series data
2. Normalize (subtract baseline) → EWMA smooth (α=0.5) → Quality control (threshold=0.1)
3. Split patients into 5 folds
4. For each fold:
   - Fit K-means (10 clusters) on training data
   - Extract statistical features (AUC, Max, TTR, Mean, Std)
   - Test ALL feature combinations (~64 combinations)
   - Save validation AUC per combination

**Step 2 (Aggregate Results):**
1. Load 5 validation CSVs
2. Average AUC across folds for each feature combination
3. Identify best features: `{10 clusters, Std, Mean, Max_Val}`

**Step 3 (Final Training):**
1. Load raw time series data
2. Normalize → EWMA → Quality control (same as Step 1)
3. Split patients into 5 folds (same splits as Step 1)
4. For each fold:
   - Fit K-means (10 clusters) on training data
   - Extract statistical features
   - Train XGBoost with ONLY best features
   - Save trained model + cluster centroids

**Step 4 (Inference):**
1. Load new patient image sequence
2. Segment into super-pixels → Extract time series
3. Normalize → EWMA → Quality control
4. Compute cluster distances using saved centroids
5. Extract statistical features
6. Load trained model and predict per super-pixel
7. Generate spatial prediction map
8. Apply morphological cleaning (erosion + dilation)
9. Compare with ground truth (if available) → Dice coefficients

---

## Technical Details

### Time Series Processing
- **Normalization:** `(pixel_value/255) - (first_pixel/255)` → starts at 0
- **EWMA Smoothing:** Exponentially weighted moving average with α=0.5
- **Quality Control:** Remove time series with jumps > 0.1

### K-Means Clustering
- **Number of Clusters:** 10
- **Reordering:** Clusters sorted by slope (most negative → flat → most positive)
- **Distance Features:** Euclidean distance to each of 10 cluster centers

### Statistical Features
- **AUC:** Area under curve (trapezoidal rule)
- **Max_Val:** Maximum intensity value
- **TTR:** Time-to-rise (timepoint of maximum value)
- **Mean:** Average intensity across timepoints
- **Std:** Standard deviation of intensity

### XGBoost Configuration
- **Device:** GPU (`tree_method="hist", device="cuda"`)
- **Random Seed:** 42 (K-fold splits), 20 (model training - used in hyperparameter search)
- **Multi-class:** One-vs-Rest (OVR) strategy
- **Evaluation Metric:** ROC-AUC (macro-averaged)

### Morphological Post-Processing (Inference)
- **Erosion + Dilation:** Remove small isolated predictions
- **Kernel Sizes:** 6×6 and 12×12 pixels
- **Purpose:** Clean noisy predictions and improve spatial coherence

---

## Requirements
CHRIS 12/29/35: You need to do a dry run of this ENTIRE THING and make sure you have a good environment for reproducibility!
```
numpy
pandas
matplotlib
scikit-learn
xgboost
cupy  # For GPU acceleration
tslearn  # For time series clustering
opencv-python
pillow
scipy
joblib
scikit-image
```

---

## Notes

- Patient IDs `02029`, `04519`, `05410`, `04462` are excluded (hardcoded in extraction script)
- All super-pixels from a patient stay together in the same fold (no data leakage)
- The same K-fold splits are used in both Run #1 (hyperparameter search) and Run #2 (final training)
- Models are saved in `.json` format for easy loading with XGBoost
- The K-fold script (`02_kfold_model_training.py`) performs data preprocessing, clustering, feature extraction, AND model training all in one script
- Inference uses pre-computed cluster centroids from training (no re-fitting)
- Different folds can be used for inference to ensure validation patients were held out during training
- The file `Inference_paper/Known_Annotations/00133_img056.bmp` is the example image used in Figure 1 of the published paper, showing the original cervical image at the 56-second timepoint.

---

## Citation

If you use this code, please cite:
```
Clark C, Aquilina A, Perkins RB, Papagiannakis E, Kalpathy-Cramer J. 
Automating the Detection of Acetowhite Lesions by Classifying the Temporal 
Behavior of Cervical Regions. Journal of Lower Genital Tract Disease. 
2026;30(1):31-38. doi: 10.1097/LGT.0000000000000927
```

---

**Last Updated:** May 2025