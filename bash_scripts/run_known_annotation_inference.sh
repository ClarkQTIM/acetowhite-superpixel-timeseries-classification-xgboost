#!/bin/bash

################################################################################
# INFERENCE: Generate Agreement Maps for Known Annotation Validation Patients
################################################################################
#
# PURPOSE:
# --------
# Run inference on 4 patients with high-quality expert annotations to validate
# model performance. These patients are used to assess prediction accuracy
# against ground truth using Dice coefficients.
#
# WHAT IT DOES:
# -------------
# For each patient:
#   1. Extract super-pixel time series from registered image sequences
#   2. Normalize, EWMA smooth, and quality control
#   3. Compute statistical features and cluster distances
#   4. Load trained XGBoost model and cluster centroids
#   5. Predict agreement class per super-pixel
#   6. Generate inference maps (raw + cleaned with morphological operations)
#   7. Compare with ground truth annotations (Dice coefficients)
#
# OUTPUTS (per patient):
# ----------------------
# - {patient}_inference_map.png - Raw prediction map
# - {patient}_inference_map_ker_size_6.png - Cleaned (6×6 kernel)
# - {patient}_inference_map_ker_size_12.png - Cleaned (12×12 kernel)
# - {patient}_blank_map.png - Transparent overlay versions
# - {patient}_annotation.png - Ground truth annotation
# - {patient}_dice_result.png - Comparison with Dice scores
# - {patient}_feature_csv.csv - Extracted features
# - {patient}_args.json - Inference parameters
#
# NOTE ON DIFFERENT MODEL FOLD:
# ------------------------------
# This script uses Fold 3 (xgboost_model3.json) instead of Fold 0.
# This ensures validation patients are truly held out from the training data.
#
# USAGE:
# ------
# 1. Set WORKSTATION_DIRECTORY to your repository base directory
# 2. Ensure models are trained (from Step 3 in main workflow)
# 3. Run: bash run_known_annotations_inference_four_class.sh
#
################################################################################

# ==============================================================================
# CONFIGURATION - UPDATE THIS PATH FOR YOUR WORKSTATION
# ==============================================================================

WORKSTATION_DIRECTORY="/workstation_directory/cervical_time_series_xgboost_classification"

# ==============================================================================
# DIRECTORY STRUCTURE
# ==============================================================================

# Python inference script
PYTHON_SCRIPT="${WORKSTATION_DIRECTORY}/src/04_create_agreement_map.py"

# Input data directories
BASE_DIR="${WORKSTATION_DIRECTORY}/data/DysisImageMaskRegistration/registered_images"
ANNOT_DIR="${WORKSTATION_DIRECTORY}/data/DysisImageMaskRegistration/registered_masks"

# Model and clustering outputs from training
# NOTE: Using Fold 3 to ensure validation patients weren't in training
CLUSTER_DIR="${WORKSTATION_DIRECTORY}/training/Four_Class_5Fold/Specific_Feature_Training/10_subtract_fold_3.pkl"
MODEL_DIR="${WORKSTATION_DIRECTORY}/training/Four_Class_5Fold/Specific_Feature_Training/xgboost_model3.json"

# Output directory for inference results
SAVE_DIR="${WORKSTATION_DIRECTORY}/Inference_paper/Known_Annotations/Four_Class"

# Bounding box CSV (set to None if not using)
BB_CSV="None"

# ==============================================================================
# PATIENT LIST - 4 Validation Patients with Known Annotations
# ==============================================================================

PATIENT_LIST=(
    '00053'
    '00620'
    '01873'
    '02875'
)

# ==============================================================================
# INFERENCE PARAMETERS
# ==============================================================================

# Image dimensions
WIDTH=768
HEIGHT=1024

# Segmentation parameters
SUBSECTION_SIZE=5          # Grid size (5×5 pixels per super-pixel)
NUM_SLIC_SUPERPIXELS=1000  # Not used (grid_flag=true)

# Time series configuration
NORM_TYPE="subtract"        # Normalization method (subtract baseline)
NUM_CLASSES=4               # Four agreement classes: None, Low, Med, High

# Boolean flags (set via command-line arguments in Python script)
# - grid_flag=true: Use grid-based segmentation
# - full_time_series_flag=true: Use all 17 timepoints

# ==============================================================================
# RUN INFERENCE
# ==============================================================================

echo "=========================================="
echo "Starting Known Annotations Inference"
echo "=========================================="
echo "Model: ${MODEL_DIR}"
echo "Clusters: ${CLUSTER_DIR}"
echo "Output: ${SAVE_DIR}"
echo "Number of patients: ${#PATIENT_LIST[@]}"
echo "=========================================="
echo ""

# Create output directory if it doesn't exist
mkdir -p "${SAVE_DIR}"

# Loop through patients and run inference
for PATIENT in "${PATIENT_LIST[@]}"; do
    EXAM_DIR="${BASE_DIR}/${PATIENT}"
    
    echo "Processing patient: ${PATIENT}"
    
    # Check if patient directory exists
    if [ ! -d "${EXAM_DIR}" ]; then
        echo "WARNING: Patient directory not found: ${EXAM_DIR}"
        echo "Skipping ${PATIENT}"
        echo "---"
        continue
    fi
    
    python3 "${PYTHON_SCRIPT}" \
        -exam_dir "${EXAM_DIR}" \
        -annot_dir "${ANNOT_DIR}" \
        -cluster_dir "${CLUSTER_DIR}" \
        -bb_csv "${BB_CSV}" \
        -save_dir "${SAVE_DIR}" \
        -model_dir "${MODEL_DIR}" \
        -width ${WIDTH} \
        -height ${HEIGHT} \
        -subsection_size ${SUBSECTION_SIZE} \
        -num_slic_superpixels ${NUM_SLIC_SUPERPIXELS} \
        -grid_flag \
        -full_time_series_flag \
        -norm_type ${NORM_TYPE} \
        -num_classes ${NUM_CLASSES}
    
    echo "Completed: ${PATIENT}"
    echo "---"
done

echo ""
echo "=========================================="
echo "Inference Complete!"
echo "Results saved to: ${SAVE_DIR}"
echo "=========================================="