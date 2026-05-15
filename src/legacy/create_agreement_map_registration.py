#########
# Imports
#########

# Standard
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
import sys
import argparse
import pickle
import os

import torch
import torch.nn.functional as F

# XGB
import xgboost as xgb
from xgboost import XGBClassifier

# Image Manipulation
from PIL import Image
from skimage.segmentation import slic
import cv2
from skimage.transform import resize
from matplotlib.image import imsave

# Metrics
from sklearn.metrics import pairwise_distances_argmin_min, pairwise_distances

# Py files
from clustering_features_timeseries import *
from final_model_training import process_combination, cluster_dist_others, prep_data, get_y_labels


###########
# Functions
###########

# Loading in model
def load_xgb(model_path):

    loaded_model = XGBClassifier()
    loaded_model.load_model(model_path)

    return loaded_model

# Creating Segmentations

def create_segmented_mask(mask_size, subsection_size):
    # Calculate the number of subsections in each dimension
    num_subsections_height = mask_size[0] // subsection_size[0]
    num_subsections_width = mask_size[1] // subsection_size[1]

    # Create a blank mask of the specified size
    mask = np.zeros(mask_size, dtype=int)

    # Assign unique values to each subsection
    for i in range(num_subsections_height):
        for j in range(num_subsections_width):
            start_row = i * subsection_size[0]
            end_row = (i + 1) * subsection_size[0]
            start_col = j * subsection_size[1]
            end_col = (j + 1) * subsection_size[1]
            mask[start_row:end_row, start_col:end_col] = i * num_subsections_width + j

    return mask


def scale_bounding_box_to_256(bbox, original_shape):
    """Scales bounding box coordinates to a 256x256 image scale."""
    orig_h, orig_w = original_shape
    scale_h, scale_w = 256 / orig_h, 256 / orig_w
    y1, y2, x1, x2 = bbox
    y1, y2 = int(y1 * scale_h), int(y2 * scale_h)
    x1, x2 = int(x1 * scale_w), int(x2 * scale_w)
    return y1, y2, x1, x2


def crop_registered_image(image, bbox):
    """Crops the registered image using the bounding box and clamps it."""
    x1, y1, x2, y2 = bbox
    H, W = image.shape[1], image.shape[2]  # [C, H, W] format

    # Clamp coordinates to valid ranges
    x1 = max(0, min(W - 1, x1))
    x2 = max(0, min(W, x2))
    y1 = max(0, min(H - 1, y1))
    y2 = max(0, min(H, y2))

    # Ensure bounding box has positive area
    if x1 >= x2 or y1 >= y2:
        print(f"Warning: Invalid bounding box after clamping {x1, y1, x2, y2}. Returning original image.")
        return image  # Return the image as is

    # Crop the image based on the clamped bounding box
    return image[:, y1:y2, x1:x2]


def apply_deformation(image_tensor, deformation_path):

        # Ensure the image is a PyTorch tensor
        if isinstance(image_tensor, np.ndarray):
            image_tensor = torch.tensor(image_tensor, dtype=torch.float32)

        # Load the deformation field
        sampling_grid = torch.load(deformation_path, weights_only=True)[1]

        # Apply the deformation using grid_sample
        deformed_image_tensor = F.grid_sample(image_tensor, sampling_grid, mode='bilinear', padding_mode='border', align_corners=True)

        return deformed_image_tensor

def transform_bounding_box_with_deformation(bbox, deformation_path):
    """
    Transforms a bounding box using the affine component of the deformation.
    Args:
        bbox (tuple): Bounding box (x1, y1, x2, y2).
        deformation_path (str): Path to the deformation field containing the affine component.
    Returns:
        tuple: Transformed bounding box (x1_new, y1_new, x2_new, y2_new).
    """
    # Load the deformation grid and extract affine matrix
    params, _ = torch.load(deformation_path, weights_only=True)
    affine = params[0, -3:, :].T.numpy()  # Extract affine component
    affine = np.concatenate([affine[:, 1:], affine[:, :1]], axis=1)  # Adjust format
    affine = np.concatenate([affine, np.array([[0, 0, 1]])], axis=0)
    affine = np.linalg.inv(affine)  # Invert the affine matrix

    # Represent bounding box corners as homogeneous coordinates
    x1, y1, x2, y2 = bbox
    corners = np.array([
        [x1, y1, 1],  # Top-left
        [x2, y1, 1],  # Top-right
        [x1, y2, 1],  # Bottom-left
        [x2, y2, 1],  # Bottom-right
    ])

    # Apply the affine transformation
    transformed_corners = np.dot(affine, corners.T).T  # Apply affine transformation

    # Extract new bounding box coordinates
    x1_new, y1_new = transformed_corners[:, 0].min(), transformed_corners[:, 1].min()
    x2_new, y2_new = transformed_corners[:, 0].max(), transformed_corners[:, 1].max()
    return (int(x1_new), int(y1_new), int(x2_new), int(y2_new))

def get_segment_timeseries(
    exam_dir, subsection_size, num_slic_superpixels, bb_csv_path, width, height, slic_flag, grid_flag, 
    image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag
):
    """
    Processes images for a patient, including registration and segmentation.

    Args:
        exam_dir (str): Directory containing patient images.
        subsection_size (tuple): Subsection size for grid segmentation.
        num_slic_superpixels (int): Number of superpixels for SLIC.
        bb_csv_path (str): Path to bounding box CSV.
        width (int): Target width for resizing.
        height (int): Target height for resizing.
        slic_flag (bool): Whether to use SLIC for segmentation.
        grid_flag (bool): Whether to use grid segmentation.
        image_56s_only_flag (bool): Use only the 56s image.
        image_0s_and_image_56s_flag (bool): Use 0s and 56s images.
        image_56s_minus_0s_flag (bool): Use 56s minus 0s difference.
        full_time_series_flag (bool): Use all time points.

    Returns:
        tuple: Segments time series and segmentation images.
    """
    from torchvision.transforms import Resize
    import torch

    # Preparing everything
    exam_guid = Path(exam_dir).parts[-1]
    segments_timeseries = []
    segments_image = []
    return_dict_timseries = {exam_guid: segments_timeseries}
    return_dict_image = {exam_guid: segments_image}

    # Load all images in the exam directory
    exam_image_paths = [os.path.join(exam_dir, img) for img in sorted(os.listdir(exam_dir))]
    stacked_image = []

    # Process each image
    for index, image_path in enumerate(exam_image_paths):
        image = Image.open(image_path).convert("RGB")
        image = cv2.resize(np.array(image), (width, height))
        image_tensor = torch.Tensor(image).permute(2, 0, 1)  # [C, H, W]

        # Apply deformation if applicable
        deformation_path = None
        if pd.notna(bb_csv_path) and bb_csv_path and os.path.exists(bb_csv_path):
            bb_df = pd.read_csv(bb_csv_path)
            img_row = bb_df[bb_df['img_path'] == image_path]
            if not img_row.empty and pd.notna(img_row['params'].values[0]):
                registration_base_dir = '/sddata/projects/Chris_Active/Colposcopy_Time_Series_Histology_Classification/registered_tn_to/'
                deformation_path = os.path.join(registration_base_dir, img_row['params'].values[0].split('results/')[-1])

        if deformation_path:
            resize_to_256 = Resize((256, 256))
            resize_to_original = Resize((height, width))

            # Resize to 256x256, apply deformation, then resize back
            image_tensor = resize_to_256(image_tensor)
            image_tensor = apply_deformation(image_tensor.unsqueeze(0), deformation_path).squeeze(0)
            image_tensor = resize_to_original(image_tensor)

        # Ensure consistent resizing to (height, width)
        if image_tensor.shape[-2:] != (height, width):
            resize_to_consistent = Resize((height, width))
            image_tensor = resize_to_consistent(image_tensor)

        # Apply segmentation (SLIC or grid)
        if slic_flag and "img056" in image_path:
            segments = slic(image, n_segments=num_slic_superpixels, sigma=5) - 1
        elif grid_flag:
            segments = create_segmented_mask(image.shape[:2], subsection_size)
        print(image_tensor.shape)
        # Handle time-series selection flags
        if image_56s_only_flag and "img056" in image_path:
            stacked_image.append(image_tensor[1])  # Green channel
        elif image_0s_and_image_56s_flag and ("img000" in image_path or "img056" in image_path):
            stacked_image.append(image_tensor[1])
        elif full_time_series_flag:
            stacked_image.append(image_tensor[1])

    # Stack images and create time series
    stacked_image = torch.stack(stacked_image)
    if image_56s_minus_0s_flag:
        stacked_image = stacked_image[1] - stacked_image[0]

    segments_image.append(segments)
    segment_ids = np.unique(segments)

    for seg_id in segment_ids:
        intensities = []
        for img in stacked_image:
            segment_pixels = img[segments == seg_id].numpy()
            segment_pixels = segment_pixels[segment_pixels != 0]
            intensities.append(np.median(segment_pixels) if len(segment_pixels) > 0 else 0)
        segments_timeseries.append(intensities)

    return return_dict_timseries, return_dict_image


def flattening(thing_to_flatten):

    flattened_thing = {}
    for item in thing_to_flatten:
        if item == None:
            continue
        else:
            for key, value in item.items():
                if key != '02029' and key != '04519' and key != '05410' and key != '04462': # Is there a better way to do this?
                    flattened_thing[key] = value

    return flattened_thing

def segment_and_flatten(exam_dir, subsection_size, num_slic_superpixels, bb_csv_path, width, height, slic_flag, grid_flag, image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag):

    '''
    This function generates super-pixel time series from the patients, recording the median intensity of each super-pixel in each image
    to create a time series of length 17 (number of images per patient) for each super-pixel. It also records the voting outcome
    of that super-pixel for later training/analysis. 
    '''

    # Fail-safes
    print('Parameters:', exam_dir, subsection_size, num_slic_superpixels, bb_csv_path, width, height, slic_flag, grid_flag, image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag)

    if slic_flag and not grid_flag:
        print(f'For this extraction, we are using SLIC with {num_slic_superpixels} super-pixels per image.')
    elif not slic_flag and grid_flag:
        print(f'For this extraction, we are using grids of {subsection_size}.')
    elif slic_flag and grid_flag:
        print('Issue! We can only have one of slic_flag or grid_flag true. Exiting system.')
        sys.exit()
    elif image_56s_minus_0s_flag and full_time_series_flag:
        print('The image_56s_minus_0s_flag AND full_time_series_flag are set. They are mutually exclusive. Terminating.')
        sys.exit()
    elif image_56s_only_flag and full_time_series_flag:
        print('The image_56s_only_flag AND full_time_series_flag are set. They are mutually exclusive. Terminating.')
        sys.exit()
    elif image_0s_and_image_56s_flag and full_time_series_flag:
        print('The image_0s_and_image_56s_flag AND full_time_series_flag are set. They are mutually exclusive. Terminating.')
        sys.exit()

    # Getting segmentations
    output = get_segment_timeseries(exam_dir, subsection_size, num_slic_superpixels, bb_csv_path, width, height, slic_flag, grid_flag, image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag)

    return output

# Cleaning

def quality_checking(timeseries_df, timeseries_col, threshold):

    quality_checked_timeseries = list()
    quality_checked_names = list()
    names = list(range(len(timeseries_df)))

    all_differences = []

    quality_checking_timeseries = timeseries_df[timeseries_col]
    for i in range(len(quality_checking_timeseries)):
        ts = quality_checking_timeseries[i]
        name = names[i]
        diff_list = difference(ts)
        all_differences += diff_list
        # large_change = is_above_threshold(diff_list, two_std_dev)
        large_change = is_above_threshold(diff_list, threshold)
        sum_ts = np.sum(ts)
        if large_change or sum_ts == 0: # If there are large differences or if the values of the ts are all 0 (meaning it has been registered out or something else is going on), we ignore them
            continue
        else:
            quality_checked_timeseries.append(ts)
            quality_checked_names.append(name)

    print(f'After removing the low-quality timeseries (which show a large one-step absolute value change above {np.round(threshold, 3)}), we have removed {len(quality_checking_timeseries) - len(quality_checked_timeseries)} timeseries.')

    return quality_checked_timeseries, quality_checked_names

def clean_small_islands(output_classes, kernel_size=(8, 8)):
        # Define structuring element for morphological operations
        kernel = np.ones(kernel_size, np.uint8)
        cleaned_output_classes = np.zeros_like(output_classes)

        # Iterate over each unique class label
        unique_labels = np.unique(output_classes)
        for label in unique_labels:
            if label == 0:  # Skip background class
                continue

            # Create a binary mask for the current class
            class_mask = (output_classes == label).astype(np.uint8)

            # Erosion
            eroded_mask = cv2.erode(class_mask, kernel, iterations=1)

            # Dilation
            cleaned_mask = cv2.dilate(eroded_mask, kernel, iterations=1)

            # Update the cleaned output classes with the current class mask
            cleaned_output_classes[cleaned_mask > 0] = label

        return cleaned_output_classes

def dice_coefficient(prediction, ground_truth, class_id):
    prediction_binary = (prediction == class_id).astype(np.uint8)
    ground_truth_binary = (ground_truth == class_id).astype(np.uint8)
    
    intersection = (prediction_binary * ground_truth_binary).sum()
    dice = (2. * intersection) / (prediction_binary.sum() + ground_truth_binary.sum())
    return dice
def save_normal_map(inference_map, num_classes, patient_save_dir, patient_name, suffix=''):
    """
    Save the inference map with consistent colormap across different number of classes.
    
    Args:
        inference_map (numpy.ndarray): The inference map to display.
        num_classes (int): Number of classes.
        patient_save_dir (str): Directory to save the maps.
        patient_name (str): Name of the patient.
        suffix (str): Suffix to append to the filename.
    """
    # Use a consistent colormap
    cmap = plt.cm.viridis  # Or any other colormap you prefer

    # Set fixed vmin and vmax to ensure consistent colors across images
    vmin, vmax = 0, num_classes - 1

    # Plot the inference map with the consistent colormap range
    plt.imshow(inference_map, cmap=cmap, vmin=vmin, vmax=vmax)
    # cbar = plt.colorbar(ticks=np.arange(num_classes))
    
    # Check unique values and adjust colorbar labels accordingly
    unique_values = np.unique(inference_map)
    # cbar_labels = ['No Agreement', 'Low Agreement', 'Medium Agreement', 'High Agreement']

    # Ensure the labels only match the number of classes present
    # filtered_labels = [cbar_labels[i] for i in range(num_classes) if i in unique_values]
    # cbar.set_ticklabels(filtered_labels)

    # Save the figure
    plt.savefig(os.path.join(patient_save_dir, f"{patient_name}_inference_map{suffix}.png"))
    plt.close()

def save_blank_map(inference_map, num_classes, patient_save_dir, patient_name, suffix=''):
    """
    Save a blank map with consistent colormap and transparent background.
    
    Args:
        inference_map (numpy.ndarray): The inference map to display.
        num_classes (int): Number of classes.
        patient_save_dir (str): Directory to save the maps.
        patient_name (str): Name of the patient.
        suffix (str): Suffix to append to the filename.
    """
    # Get the original size of the inference map
    orig_width, orig_height = inference_map.shape[1], inference_map.shape[0]
    dpi = 100
    figsize = orig_width / dpi, orig_height / dpi

    # Use a consistent colormap
    cmap = plt.cm.viridis  # Or any other colormap you prefer
    vmin, vmax = 0, num_classes - 1  # Ensure consistent colormap range

    # Create a new figure with the same size as the original image
    fig, ax = plt.subplots(figsize=figsize, frameon=False, dpi=dpi)
    ax.set_axis_off()
    ax.imshow(inference_map, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Save the blank map
    blank_save_name = os.path.join(patient_save_dir, f"{patient_name}_blank_map{suffix}.png")
    fig.savefig(blank_save_name, format='png', bbox_inches='tight', pad_inches=0, dpi=dpi, transparent=True)
    plt.close()

def save_inference_map(inference_map_orig, patient_save_dir, patient_name, num_classes, preds, kernel_sizes=None, include_cbar=False):
    """
    Save visual representations of inference maps before and after cleaning small islands.
    
    Args:
        inference_map_orig (numpy.ndarray): Original inference map.
        patient_save_dir (str): Directory to save the maps.
        patient_name (str): Name of the patient.
        num_classes (int): Number of classes.
        preds (numpy.ndarray): Predictions.
        kernel_sizes (list of int, optional): List of kernel sizes for cleaning small islands.
    """

    # Save original inference map (with normal view and blank)
    save_normal_map(inference_map_orig, num_classes, patient_save_dir, patient_name, '')
    save_blank_map(inference_map_orig, num_classes, patient_save_dir, patient_name, '')

    # Clean small islands if kernel sizes provided and save both normal and blank versions
    if kernel_sizes:
        for kernel_size in kernel_sizes:
            inference_map_cleaned = clean_small_islands(inference_map_orig, kernel_size=(kernel_size, kernel_size))
            save_normal_map(inference_map_cleaned, num_classes, patient_save_dir, patient_name, f'_ker_size_{kernel_size}')
            save_blank_map(inference_map_cleaned, num_classes, patient_save_dir, patient_name, f'_ker_size_{kernel_size}')

def map_annotation_values(annot, num_classes):
    """
    Map the annotation values to the number of classes specified.
    
    Args:
        annot (numpy.ndarray): Annotation map with raw values.
        num_classes (int): Number of classes to map to.
    
    Returns:
        numpy.ndarray: Mapped annotation values.
    """
    if num_classes == 2:
        mapping = {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
            4: 1,
            5: 1
        }
    elif num_classes == 3:
        mapping = {
            0: 0,
            1: 1,
            2: 1,
            3: 1,
            4: 2,
            5: 2
        }
    elif num_classes == 4:
        mapping = {
            0: 0,
            1: 1,
            2: 1,
            3: 2,
            4: 2,
            5: 3
        }
    return np.vectorize(mapping.get)(annot)
    
if __name__ == '__main__':

    ############
    # Arg Parser
    ############

    parser = argparse.ArgumentParser(description='Time series extraction')
    # Directories and paths
    parser.add_argument('-exam_dir', '--exam_dir', help='Directory where one can find the registered images for a single patient', type=str, default='/sddata/projects/Dysis_Timeseries/Data/DysisImageMaskRegistration/registered_images/00770')
    parser.add_argument('-annot_dir', '--annot_dir', help='Directory to find the annotations if we have one', type=str, default='/sddata/projects/Dysis_Timeseries/Data/DysisImageMaskRegistration/registered_masks/')
    parser.add_argument('-cluster_dir', '--cluster_dir', help='Directory to find the saved clusters', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/grid_5_bb/grid_5_bb_qc_three_class_clusters_subtract.pkl')
    parser.add_argument('-bb_csv', '--bb_csv', help='Bounding box csv path', type=str, default='/sddata/projects/Dysis_Timeseries/csvs/SRA_dysis_bb_V2_bb_resized_to_largest_bb_from_768_1024.csv') # If we don't have a bb_csv_path, putting any non-working path here (or None) turns it off
    parser.add_argument('-save_dir', '--save_dir', help='Directory to save to', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Inference/')
    parser.add_argument('-model_dir', '--model_dir', help='Where to find the model', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Models_Outputs/xgb_grid_5_subtract_testing/xgboost_model.json')
    # Time series creation values
    parser.add_argument('-width', '--width', help='Resizing width', type=int, default=768)
    parser.add_argument('-height', '--height', help='Resizing height', type=int, default=1024)
    parser.add_argument('-subsection_size', '--subsection_size', help='If using grid, how large the subsection will be of shape (n,n)', type=int, default=20)
    parser.add_argument('-num_slic_superpixels', '--num_slic_superpixels', help='Number of super-pixels if using SLIC', type=int, default=1000)
    # Boolean flags for time series type
    parser.add_argument('-slic_flag', '--slic_flag', help='Whether to use SLIC or not for super-pixel creation', action='store_true')
    parser.add_argument('-grid_flag', '--grid_flag', help='Whether to use a grid for super-pixel creation', action='store_true')
    parser.add_argument('-image_56s_only_flag', '--image_56s_only_flag', help='When set, creates a time series with a single point taken from the 56s image', action='store_true')
    parser.add_argument('-image_0s_and_image_56s_flag', '--image_0s_and_image_56s_flag', help='When set, creates a time series with two points taken from the 0 and 56s images', action='store_true')
    parser.add_argument('-image_56s_minus_0s_flag', '--image_56s_minus_0s_flag', help='When set, creates a time series with a single point derived from subtracting the 0s image from 56s image', action='store_true')
    parser.add_argument('-full_time_series_flag', '--full_time_series_flag', help='When set, creates a time series using ALL the images', action='store_true')
    # Time series cleaning
    parser.add_argument('-norm_type', '--norm_type', help='What kind of normalization to use. Options are subtract, divide, and single_value', type=str, default='subtract')
    # Annotation Cleaning
    parser.add_argument('-num_classes', '--num_classes', help='Number of classes for annotation', type=int, default=3)
    args, extras = parser.parse_known_args()
    print('Args', args)

    ####################
    # Running Everything
    ####################

    patient_name = args.exam_dir.split('/')[-1]

    # Setting up saving directories
    patient_save_dir = os.path.join(args.save_dir, patient_name)
    if not os.path.exists(patient_save_dir):
        # Create the directory if it doesn't exist
        os.makedirs(patient_save_dir)
        print(f"Directory '{patient_save_dir}' created.")
    else:
        print(f"Directory '{patient_save_dir}' already exists.")

    # Save args to a JSON file
    args_dict = vars(args)
    json_file_path = os.path.join(patient_save_dir, patient_name + '_args.json')
    with open(json_file_path, 'w') as json_file:
        json.dump(args_dict, json_file)

    # Getting the time series
    output = segment_and_flatten(args.exam_dir, (args.subsection_size, args.subsection_size), 
                                     args.num_slic_superpixels, args.bb_csv, args.width, args.height, 
                                     args.slic_flag, args.grid_flag,
                                     args.image_56s_only_flag, args.image_0s_and_image_56s_flag,
                                     args.image_56s_minus_0s_flag, args.full_time_series_flag)
    timeseries = list(output[0].values())[0]
    seg_map = list(output[1].values())[0][0]
    
    # Load in the clusters
    cluster_path = args.cluster_dir
    with open(cluster_path, 'rb') as file:
        cluster_centroids = pickle.load(file)
    if isinstance(cluster_centroids, pd.DataFrame):
        print('Cluster centers are a Dataframe. Continuing as normal')
    else:
        print('Cluster centers are an array. We need to convert them. Make sure this is the right format for inference.')
        num_clusters = 10  # Assuming you have 10 clusters

        # Create DataFrame
        cluster_centroids_df = pd.DataFrame(columns=['Cluster_Nums', 'Centers'])

        # Set values for 'Cluster_Nums' and 'Centers' columns
        cluster_centroids_df['Cluster_Nums'] = [num_clusters]
        cluster_centroids_df['Centers'] = [cluster_centroids]
        cluster_centroids = cluster_centroids_df

    # Setting up our feature dataframe for this patient
    # dataframe_path_to_take_columns_from = '/sddata/projects/Dysis_Timeseries/Data/dictionaries/grid_5_bb/grid_5_bb_qc_three_class_test_subtract.pkl'
    dataframe_path_to_take_columns_from_path = '/sddata/projects/Dysis_Timeseries/Data/dictionaries/others_OLD_11_1/slic_1000_bb_qc_three_class_test.pkl'
    # with open(dataframe_path_to_take_columns_from_path, 'rb') as file:
    #     dataframe_to_take_columns_from = pickle.load(file)
    dataframe_to_take_columns_from = pd.read_pickle(dataframe_path_to_take_columns_from_path)
    inference_ts_df = pd.DataFrame()
    inference_ts_df['Timeseries'] = timeseries

    # Time series cleaning
    path_to_save = None # Leaving this as is in the normalize and EWMA functions so we don't save anything here
    title = None # Leaving this as is in the normalize and EWMA functions so we don't save anything here
    inference_ts_df = normalize(inference_ts_df, path_to_save, title, args.norm_type)
    inference_ts_df = ewma(inference_ts_df, 'Norm_Timeseries', 0.5, path_to_save, title)
    quality_inference_ts, quality_inference_names = quality_checking(inference_ts_df, 'EWMA_Norm_Timeseries', 0.1)
    quality_inference_ts_df = pd.DataFrame(columns=dataframe_to_take_columns_from.columns) # Creating our proper dataframe
    quality_inference_ts_df['Timeseries'] = quality_inference_ts # Filling in the time series
    quality_inference_ts_df['Name'] = quality_inference_names # Filling in the names, which in this case, are the segment IDs

    # Statistical Metrics and AUC
    quality_inference_ts_df = statistical_metrics(quality_inference_ts_df, 'Timeseries', 'Max_Val', 'TTR', 'Mean', 'Std')
    quality_inference_ts_df = add_auc_to_dict(quality_inference_ts_df, 'Timeseries', 'AUC')

    # Cluster Distances and Placement
    for i in range(len(quality_inference_ts_df)): # Running through each time series
        ts = quality_inference_ts_df['Timeseries'][i] # Time series in question

        ## Getting the distance to each cluster center
        for j in range(len(cluster_centroids['Cluster_Nums'])): # Getting the cluster number and centers
            cluster_val = cluster_centroids['Cluster_Nums'][j]
            cluster_centers = cluster_centroids['Centers'][j]

            ### Getting the distances
            distances = pairwise_distances(np.array(ts).reshape(1, -1),  np.array(cluster_centers).reshape(cluster_val, -1))[0]

            ### Placing the cluster assignment in the proper place in the dataframe
            cluster_assignment = np.argmin(distances) + 1
            placement_col_name = f'Timeseries_{cluster_val}'
            quality_inference_ts_df.loc[i, placement_col_name] = cluster_assignment

            ### Placing the distances in their proper place in the dataframe
            for k in range(cluster_val):
                dist_col_name = f'Distance_to_Cluster_{k+1}_in_{cluster_val}_Clusters'
                quality_inference_ts_df.loc[i, dist_col_name] = distances[k]

    # Load in the model
    model = load_xgb(args.model_dir)

    # Getting the relevant features of our new ts from our trained model
    expected_features = model.get_booster().feature_names # Making sure we get exact features our model was trained on
    if expected_features:
        X_inf = quality_inference_ts_df[expected_features] # Subsetting our inference df by just those features
    else:
        print('We need to explicitly state the expected features. Make sure this is correct.')
        expected_features = ['Distance_to_Cluster_1_in_10_Clusters', 'Distance_to_Cluster_2_in_10_Clusters', 'Distance_to_Cluster_3_in_10_Clusters',
        'Distance_to_Cluster_4_in_10_Clusters', 'Distance_to_Cluster_5_in_10_Clusters', 'Distance_to_Cluster_6_in_10_Clusters', 'Distance_to_Cluster_7_in_10_Clusters',
        'Distance_to_Cluster_8_in_10_Clusters', 'Distance_to_Cluster_9_in_10_Clusters', 'Distance_to_Cluster_10_in_10_Clusters', 'Max_Val', 'Mean',
        'Std']
        # expected_features = ['Distance_to_Cluster_1_in_10_Clusters', 'Distance_to_Cluster_2_in_10_Clusters', 'Distance_to_Cluster_3_in_10_Clusters',
        # 'Distance_to_Cluster_4_in_10_Clusters', 'Distance_to_Cluster_5_in_10_Clusters', 'Distance_to_Cluster_6_in_10_Clusters', 'Distance_to_Cluster_7_in_10_Clusters',
        # 'Distance_to_Cluster_8_in_10_Clusters', 'Distance_to_Cluster_9_in_10_Clusters', 'Distance_to_Cluster_10_in_10_Clusters', 'Max_Val', 'AUC',
        # 'Std']
        # expected_features = ['Max_Val', 'Mean', 'TTR', 'Std']
        X_inf = quality_inference_ts_df[expected_features] # Subsetting our inference df by just those features
    X_inf = X_inf.astype(float)

    # Running inference
    preds = model.predict(X_inf)
    quality_inference_ts_df['Prediction'] = preds
    quality_inference_ts_df.to_csv(os.path.join(patient_save_dir, patient_name + '_feature_csv.csv'))
    print(np.unique(quality_inference_ts_df['Prediction']))

    # Inference Map/Synthetic Annotation and Real Annotation
    ## Inference Map
    inference_map = np.zeros_like(seg_map)
    for index, row in quality_inference_ts_df.iterrows():
        seg_id = row['Name']
        pixels_with_label = (seg_map == seg_id)
        pred_class = row['Prediction']
        inference_map[pixels_with_label] = pred_class

    ## Cleaning of small islands and saving the inference
    save_inference_map(inference_map, patient_save_dir, patient_name, args.num_classes, preds, kernel_sizes=[6,12])

    # Saving annotations in both formats
    try:
        base_annotation_path = os.path.join(args.annot_dir, args.exam_dir.split('/')[-1], patient_name + '_img056')
        annotation_path_bmp = base_annotation_path + '.bmp'
        annotation_path_jpg = base_annotation_path + '.jpg'

        annot = None

        if os.path.isfile(annotation_path_bmp):
            annot = cv2.imread(annotation_path_bmp, cv2.IMREAD_GRAYSCALE)

        if annot is None and os.path.isfile(annotation_path_jpg):
            annot = cv2.imread(annotation_path_jpg, cv2.IMREAD_GRAYSCALE)

        if annot is None:
            print(f"Annotation file not found for patient: {patient_name}")

        # Resize and map annotation values
        annot = resize(annot, output_shape=inference_map.shape, order=0, anti_aliasing=False, preserve_range=True)
        annot = np.round(annot / 25).astype(np.uint8)  # Puts the pixels into [0, 1, 2, 3, 4, 5]
        annot = map_annotation_values(annot, args.num_classes)

        # Save annotation map normally and blank
        cmap = plt.cm.viridis  # Consistent colormap
        vmin, vmax = 0, args.num_classes - 1

        plt.imshow(annot, cmap=cmap, vmin=vmin, vmax=vmax)
        # cbar_ticks = np.arange(args.num_classes)

        # Ensure the colorbar labels match the actual data values
        unique_values = np.unique(annot)
        # cbar_labels = ['No Agreement', 'Low Agreement', 'Medium Agreement', 'High Agreement']
        # filtered_labels = [cbar_labels[i] for i in range(args.num_classes) if i in unique_values]
        # cbar = plt.colorbar(ticks=range(len(filtered_labels)))
        # cbar.set_ticklabels(filtered_labels)
        
        plt.savefig(os.path.join(patient_save_dir, patient_name + '_annotation.png'))
        plt.close()

        # Save blank version of the annotation map
        save_blank_map(annot, args.num_classes, patient_save_dir, patient_name, '_annotation')

        # DICE Coefficients (unchanged logic for now)
        dice_dict = {}
        for cl in range(args.num_classes):
            dice = dice_coefficient(inference_map, annot, cl)
            dice_dict[cl] = [dice]

        title_text = 'Dice Coefficients: '
        for cl, dice in dice_dict.items():
            title_text += f'Class {cl}: {dice[0]:.4f}  |  '

        # Creating the subplot for Dice coefficient result
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Show inference map in ax1, with consistent colormap
        ax1.imshow(inference_map, cmap=cmap, vmin=vmin, vmax=vmax)
        ax1.set_title('Inference Map')

        # Show annotation in ax2, with consistent colormap
        ax2.imshow(annot, cmap=cmap, vmin=vmin, vmax=vmax)
        ax2.set_title('Annotation Map')

        # Add the Dice coefficients to the figure
        fig.suptitle(title_text, fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(patient_save_dir, patient_name + '_dice_result.png'))
        plt.close()

    except Exception as e:
        print(f'Error: {e}')
        print('We have no ground truth.')