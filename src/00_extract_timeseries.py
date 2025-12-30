"""
COLPOSCOPY TIME SERIES: Raw Image Processing & Time Series Extraction
======================================================================

WHAT THIS DOES:
---------------
Processes raw colposcopy image sequences to extract super-pixel time series
and voting labels for each patient. This is the FIRST STEP that creates the
raw data used by all downstream analysis.

INPUT:
------
- Registered colposcopy image sequences (17 timepoints: 0s, 7s, 14s...56s)
- Registered expert annotation masks (showing agreement levels)
- Bounding box CSV (optional, for cropping to region of interest)
- Histology labels CSV (patient-level diagnoses)

PROCESS:
--------
1. For each patient's image sequence:
   - Load all 17 registered images
   - Load expert annotation mask (from 56s timepoint)
   - Apply bounding box crop (if provided)
   
2. Segmentation (choose one):
   - SLIC: Adaptive super-pixels (~1000 per image)
   - Grid: Fixed grid (e.g., 5x5 pixel blocks)
   
3. For each super-pixel:
   - Extract median GREEN channel intensity at each timepoint
   - Creates time series: [I₀, I₇, I₁₄, ..., I₅₆]
   - Vote on expert annotations: determine agreement level (None/Low/Med/High)
   
4. Attach patient-level histology label to all time series

OUTPUT:
-------
Three dictionaries (saved as .pkl):
1. **Timeseries dictionary**: {patient_id: [ts₁, ts₂, ..., tsₙ, histology_label]}
2. **Voting outcomes**: {patient_id: [vote₁, vote₂, ..., voteₙ]}
3. **Segmentation maps**: {patient_id: [segmentation_image]}

WHY THIS MATTERS:
-----------------
Colposcopy videos capture how cervical tissue responds to acetic acid over
~2 minutes. Acetowhite effect (tissue turning white) indicates abnormality.
This script converts raw pixel data into structured time series that capture
this diagnostic signal at super-pixel resolution.

The voting labels come from expert annotations where multiple raters marked
regions - the "vote" is the agreement level (e.g., "High" = 4-5 raters agreed
this region is abnormal).

USAGE:
------
# SLIC segmentation, full time series (17 timepoints)
python 00_extract_timeseries.py --data_dir <path> --num_classes 4 \
    --slic_flag True --num_slic_superpixels 1000 --full_time_series_flag True

# Grid segmentation (5x5 pixels), with bounding box
python 00_extract_timeseries.py --data_dir <path> --num_classes 4 \
    --grid_flag True --subsection_size 5 --bb_csv <bbox.csv> \
    --full_time_series_flag True

# Difference image only (56s - 0s)
python 00_extract_timeseries.py --data_dir <path> --num_classes 4 \
    --grid_flag True --image_56s_minus_0s_flag True

KEY PARAMETERS:
---------------
--num_classes: Number of agreement classes (2, 3, or 4)
    2: None/Low vs. High
    3: None vs. Low vs. High  
    4: None vs. Low vs. Medium vs. High

--slic_flag / --grid_flag: Segmentation method (mutually exclusive)
--subsection_size: Grid cell size (e.g., 5 = 5x5 pixels)
--num_slic_superpixels: Target number of SLIC superpixels

Time series options (mutually exclusive):
--full_time_series_flag: All 17 timepoints
--image_56s_only_flag: Single timepoint (just 56s image)
--image_0s_and_image_56s_flag: Two timepoints (0s and 56s)
--image_56s_minus_0s_flag: Difference image (56s - 0s)

NOTES:
------
- All images resized to 1024×768 before processing
- Green channel used (clinical standard for acetowhite detection)
- Median intensity per super-pixel (robust to outliers)
- Patient IDs: 02029, 04519, 05410, 04462 excluded (hardcoded, likely bad data)
- Parallel processing: 40 workers (adjust based on your CPU)
"""

#########
# Imports
#########

# Standard
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import os
import json

# Image Manipulation
from PIL import Image
from skimage.segmentation import slic
from joblib import Parallel, delayed
import cv2

# Misc
from tqdm import tqdm
import sys
import argparse
import pickle

###########
# Functions
###########

def voting_on_mask(num_classes, mask):

    # Define the categories and their corresponding values
    if num_classes == 2:
        categories = {
            'None': [0, 1, 2, 3],
            'Any': [4, 5]
        }
    elif num_classes == 3:
        categories = {
            'None': [0],
            'Low': [1, 2, 3],
            'High': [4, 5]
        }
    elif num_classes == 4:
        categories = {
            'None': [0],
            'Low': [1, 2],
            'Med': [3, 4],
            'High': [5]
        }
    # Initialize counters for each category
    category_counts = {category: 0 for category in categories}

    # Count the occurrences of each category in the mask
    for category, values in categories.items():
        category_counts[category] = np.sum(np.isin(mask, values))

    # Find the category with the highest count
    max_category = max(category_counts, key=category_counts.get)

    return max_category if category_counts[max_category] > 0 else None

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

def get_segment_timeseries(exam_dir, data_dir, registered_mask_dir_name, num_classes, subsection_size, num_slic_superpixels, bb_csv_path, width, height, slic_flag, grid_flag, image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag):

    # Preparing everything
    exam_guid = Path(exam_dir).parts[-1]
    segments_timeseries = []
    segments_image = []
    voting_labels = []
    return_dict_timseries = {exam_guid: segments_timeseries}
    return_dict_voting_outcomes = {exam_guid: voting_labels}
    return_dict_image = {exam_guid: segments_image}
    exam_image_paths = sorted(list(exam_dir.iterdir()))
    masks_dir = Path(data_dir, registered_mask_dir_name, exam_guid)

    # Checking if we have a bounding box csv
    try:
        bb_df = pd.read_csv(bb_csv_path)
    except:
        bb_df = None

    # Checking if we have a mask directory    
    if not masks_dir.is_dir():
        print(f'We do not have a mask directory.')
        return return_dict_timseries, return_dict_voting_outcomes, return_dict_image
    mask_paths = list(masks_dir.iterdir())
    
    # Find 56s mask path.
    mask_path = None
    for path in mask_paths:
        if 'img056' in str(path):
            mask_path = path
            break
    # If no mask path is found:
    if mask_path is None:
        print(f'{exam_dir} has no mask.')
        return return_dict_timseries, return_dict_voting_outcomes, return_dict_image

    # Creating the stacked images
    stacked_image = []
    for index, image_path in enumerate(exam_image_paths):

        ## Getting the patient name, current image, and resizing the current image
        patient_name = image_path.name.split('/')[-1].split('_')[0] # We will need this to find the correct bounding box
        image = Image.open(str(image_path))
        image = cv2.resize(np.array(image), (height, width))

        ## Reading in and resizing the mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(np.array(mask), (height, width))
        mask = np.round(mask/25).astype(np.uint8) 

        ## Bounding box
        if bb_df is not None:
            ### Subsetting the bounding box dataframe for only the 056 timepoint
            df_mask = bb_df['image'].str.contains('img056', regex=True)
            bb_df_056 = bb_df[df_mask].reset_index()
            ### Getting the row where our image appears
            row_in_bb_df_056 = bb_df_056[bb_df_056['image'].str.contains(patient_name)]
            ### Getting the bounding box coordinates
            x1 = int(row_in_bb_df_056['x1_new'])
            x2 = int(row_in_bb_df_056['x2_new'])
            y1 = int(row_in_bb_df_056['y1_new'])
            y2 = int(row_in_bb_df_056['y2_new'])

            ### Cropping the image and mask based on the bounding box coordinates
            image = image[y1:y2, x1:x2]
            mask = mask[y1:y2, x1:x2]

            # print(patient_name, mask.shape, x1, x2, y1, y2)

        if slic_flag: # This should act only once per patient
            # Get segments from 56s image
            if 'img056' in str(image_path):
                segments = slic(image, n_segments = num_slic_superpixels, sigma = 5) # This gives you an "image" where each pixel is given
                segments -= 1 # Needed so our index starts at 0

        if image_56s_only_flag: # If we only want the 56s image. This means we DO NOT have a time series
            if 'img056' in str(image_path):
                stacked_image.append(image[:,:,1]) # Add green channel of (cropped) image to stack.
            
        if image_0s_and_image_56s_flag: # If we only want the first and 56s image. This is a time series of length 2.
            if 'img000' in str(image_path) or 'img056' in str(image_path):
                stacked_image.append(image[:,:,1]) # Add green channel of (cropped) image to stack.

        if full_time_series_flag:
            stacked_image.append(image[:,:,1]) # Add green channel of (cropped) image to stack.

    # Creating the segmented mask
    stacked_image = np.array(stacked_image) # All the green channeled images

    if image_56s_minus_0s_flag:
        stacked_image = stacked_image[1] - stacked_image[0]
        stacked_image = stacked_image.reshape(1, stacked_image.shape[0], stacked_image.shape[1])

    if grid_flag:
        segments = create_segmented_mask(mask.shape, subsection_size) # This gives you an "image" where each pixel is given a placement in the grid
    segments_image.append(segments)
    segment_ids = np.unique(segments) # Just [0, num_segments]
    
    # Running through segment id to vote on each super-pixel and record the relevant information in that super-pixel
    for id in segment_ids:
        intensities = []
        mask_pixels = mask[segments == id]
        voting_outcome = voting_on_mask(num_classes, mask_pixels)
        voting_labels.append(voting_outcome)
        for g_image in stacked_image: # Running through the green images
            segment_pixels = g_image[segments==id] # Finds the pixels in the green image associated with the segment id
            segment_pixels = segment_pixels[segment_pixels != 0] # We want to remove the pixel values that were masked out
            intensity = np.median(segment_pixels) # Median to avoid outliers
            intensities.append(intensity)
        segments_timeseries.append(intensities)

    # Return a 3-tuple of time series, voting, and image
    return return_dict_timseries, return_dict_voting_outcomes, return_dict_image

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

def parallel_segmentations(data_dir, registered_mask_dir_name, registered_image_dir_name, num_classes, subsection_size, num_slic_superpixels, bounding_box_csv_path, width, height, slic_flag, grid_flag, image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag):

    '''
    This function generates super-pixel time series from the patients, recording the median intensity of each super-pixel in each image
    to create a time series of length 17 (number of images per patient) for each super-pixel. It also records the voting outcome
    of that super-pixel for later training/analysis. 
    '''

    # Fail-safes
    print('Parameters:', data_dir, registered_mask_dir_name, registered_image_dir_name, subsection_size, num_slic_superpixels, bounding_box_csv_path, width, height, slic_flag, grid_flag, image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag)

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

    # Image paths
    registered_image_dir = Path(data_dir, registered_image_dir_name)
    exams_paths = [path for path in registered_image_dir.iterdir() if path.is_dir()]

    # Getting segmentations
    output = Parallel(n_jobs=40)(delayed(get_segment_timeseries)(exam_path, data_dir, registered_mask_dir_name, num_classes, subsection_size, num_slic_superpixels, bounding_box_csv_path, width, height, slic_flag, grid_flag, image_56s_only_flag, image_0s_and_image_56s_flag, image_56s_minus_0s_flag, full_time_series_flag) for exam_path in tqdm(exams_paths))
    # Flattening
    timeseries_outputs = [op[0] for op in output]
    voting_outcomes = [op[1] for op in output]
    image_outputs = [op[2] for op in output]

    flattened_timeseries = flattening(timeseries_outputs)
    flattened_voting_outcomes = flattening(voting_outcomes)
    flattened_images = flattening(image_outputs)

    return flattened_timeseries, flattened_voting_outcomes, flattened_images

def labeling(timeseries_dict, label_csv):

    '''
    This function finds the histological classification of each patient and assigns that label to each time series originating from that
    patient.
    '''

    # Getting the csv
    hist_csv = pd.read_csv(label_csv)

    # Getting the masks with their labels. We know this is in order, which we will use later
    masks = list(hist_csv['Mask'])
    masks = [mask.split('/')[-1].split('.')[0].split('_')[0] for mask in masks]
    labels = list(hist_csv['Label'])

    # We are going to iterate through our keys, find the label associated with that key by finding the index where the key shows
    # up in the masks and, because we know the masks and labels list are aligned, we get the label from that index
    for key in timeseries_dict.keys():
        try:
            associated_label = labels[masks.index(key)]
            timeseries_dict[key].append(associated_label)
        except:
            print(f'This key {key} is not in the flattened timeseries')

    return timeseries_dict

def saving(dict_to_save, path_to_save):

    with open(path_to_save, 'wb') as output_file:
        pickle.dump(dict_to_save, output_file)

############
# Running it
############

if __name__ == "__main__":

    ############
    # Arg Parser
    ############

    parser = argparse.ArgumentParser(description='Time series extraction')
    # Directories and paths
    parser.add_argument('-data_dir', '--data_dir', help='Directory where one can find the registered images and masks/annotations', type=str, default='/sddata/projects/Dysis_Timeseries/Data/DysisImageMaskRegistration')
    parser.add_argument('-reg_image_dir', '--reg_image_dir', help='Sub-directory of main directory with the registered images', type=str, default='registered_images')
    parser.add_argument('-reg_mask_dir', '--reg_mask_dir', help='Sub-directory of main directory with the registered masks', type=str, default='registered_masks')
    parser.add_argument('-bb_csv', '--bb_csv', help='Bounding box csv path', type=str, default='/sddata/projects/Dysis_Timeseries/csvs/SRA_dysis_bb_V2_bb_resized_to_largest_bb_from_768_1024.csv') # If we don't have a bb_csv_path, putting any non-working path here (or None) turns it off
    parser.add_argument('-label_csv', '--label_csv', help='Label csv path', type=str, default='/sddata/projects/Dysis_Timeseries/csvs/dysis_cervix_images_masks_labels.csv') 
    # Time series creation values
    parser.add_argument('-num_classes', '--num_classes', help='Number of classes', type=int, default=2)
    parser.add_argument('-width', '--width', help='Resizing width', type=int, default=768)
    parser.add_argument('-height', '--height', help='Resizing height', type=int, default=1024)
    parser.add_argument('-subsection_size', '--subsection_size', help='If using grid, how large the subsection will be of shape (n,n)', type=int, default=5)
    parser.add_argument('-num_slic_superpixels', '--num_slic_superpixels', help='Number of super-pixels if using SLIC', type=int, default=1000)
    # Boolean flags for time series type
    parser.add_argument('-slic_flag', '--slic_flag', help='Whether to use SLIC or not for super-pixel creation', type=bool, default=False)
    parser.add_argument('-grid_flag', '--grid_flag', help='Whether to use a grid for super-pixel creation', type=bool, default=True)
    parser.add_argument('-image_56s_only_flag', '--image_56s_only_flag', help='When set, creates a time series with a single point taken from the 56s image', type=bool, default=False)
    parser.add_argument('-image_0s_and_image_56s_flag', '--image_0s_and_image_56s_flag', help='When set, creates a time series with two points taken from the 0 and 56s images', type=bool, default=False)
    parser.add_argument('-image_56s_minus_0s_flag', '--image_56s_minus_0s_flag', help='When set, creates a time series with a single point derived from subtracting the 0s image from 56s image', type=bool, default=False)
    parser.add_argument('-full_time_series_flag', '--full_time_series_flag', help='When set, creates a time series using ALL the images', type=bool, default=True)
    # Saving paths
    parser.add_argument('-save_dir', '--save_dir', help='Where to save the various dictionaries', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/two_classes')
    parser.add_argument('-timeseries_save_name', '--timeseries_save_name', help='Where to save the time series dictionary', type=str, default='grid_5_bb_two_class_voting_timeseries')
    parser.add_argument('-voting_save_name', '--voting_save_name', help='Where to save the time series voting outcomes dictionary', type=str, default='grid_5_bb_two_class_voting_timeseries_vote_outcomes')
    parser.add_argument('-segmentation_save_name', '--segmentation_save_name', help='Where to save the segmentation map', type=str, default='grid_5_bb_two_class_voting_segmentations')
    
    args, extras = parser.parse_known_args()
    print('Args', args)

    ####################
    # Running Everything
    ####################

    # Saving Training Args and Extra
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    ## Args
    args_dict = vars(args)
    savepath = os.path.join(args.save_dir, "timeseries_extraction_args.json")
    with open(savepath, "w") as f:
        json.dump(args_dict, f)

    # Getting the time series
    flattened_timeseries, flattened_voting_outcomes, flattened_images = parallel_segmentations(args.data_dir, args.reg_mask_dir, args.reg_image_dir, args.num_classes, 
                                                                                               (args.subsection_size, args.subsection_size), args.num_slic_superpixels, 
                                                                                               args.bb_csv, args.width, args.height, 
                                                                                               args.slic_flag, args.grid_flag,
                                                                                               args.image_56s_only_flag, args.image_0s_and_image_56s_flag,
                                                                                               args.image_56s_minus_0s_flag, args.full_time_series_flag)
    flattened_timeseries = labeling(flattened_timeseries, args.label_csv)

    # Saving everything
    saving(flattened_timeseries, os.path.join(args.save_dir, args.timeseries_save_name + '.pkl'))
    saving(flattened_voting_outcomes, os.path.join(args.save_dir, args.voting_save_name + '.pkl'))
    saving(flattened_images, os.path.join(args.save_dir, args.segmentation_save_name + '.pkl'))