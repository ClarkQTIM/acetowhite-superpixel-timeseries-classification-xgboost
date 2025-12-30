'''
11/11: Not updated in some time. Go through and update this.
'''

#########
# Imports
#########

# Standard
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import os
import matplotlib.pyplot as plt
from PIL import Image

###########
# Functions
###########

def load_in_segmentations(segmentations_path):

    input_file = Path(segmentations_path)
    with open(input_file, 'rb') as input_fd:
        segmentation_data = pickle.load(input_fd)

    return segmentation_data

def load_in_data(data_path):

    input_file = Path(data_path)
    with open(input_file, 'rb') as input_fd:
        all_data = pickle.load(input_fd)
    patients = list(set([name.split('_')[0] for name in all_data['Name']]))

    return all_data, patients

# Visualization

def plot_segmentations_by_cluster(patient_name, seq_timepoint, cluster_df, cluster_set, segmentations, alpha, save_path, title):

    # Getting all the information
    segmentation = segmentations[patient_name][0] # Getting the full segmentations image
    subset = cluster_df[cluster_df['Name'].str.contains(patient_name)] # Subsetting the dataframe for only the image we want
    timeseries_names = [int(name.split('_')[-1]) for name in subset['Name']] # Gets all the timeseries names which survived the quality check
    cluster_assignments = list(subset[cluster_set]) # Getting the cluster assignments given to the segmentations of that image

    masks_clusters = []
    for i in range(len(timeseries_names)): # Ranging through the various segmentations and creating a mask/cluster_val pair for each
        segs = segmentation.copy() # Copying the original, full segmentation
        mask = segs == timeseries_names[i] # Creates a boolean mask where each value is True if that pixel has the same value as the timeseries name
        masks_clusters.append((mask, cluster_assignments[i]))

    combined_mask = np.zeros_like(masks_clusters[0][0], dtype=int) # Blank image into which we will populate our cluster assignments

    # Creating our map with each segment colored based on its cluster assignment
    for i in range(len(masks_clusters)): # Ranging through our pairs
        mc = masks_clusters[i] # Getting the mask/cluster pair
        mask = mc[0] # Getting the mask. Note that this is boolean
        # cluster_val = mc[1] + 1 # Getting the cluster number. Note that we add one so that we can see segmentations with value 0 mean that the timeseries for
        # # that segmentation was removed during quality control
        cluster_val = mc[1]
        if mc[1] == 'None':
            cluster_val = 1
        elif mc[1] == 'Low':
            cluster_val = 2
        elif mc[1] == 'High':
            cluster_val = 3
        else:
            cluster_val = mc[1] + 1
        masked_conv = np.where(mask, cluster_val, 0) # Converting all the True values in the mask to the cluster number
        combined_mask += masked_conv # Adding the masks. They should never overlap, so this grows the full mask at each point

    # Getting our timepoint
    sequence_image_dir = os.path.join('/projects/Dysis_Timeseries/Data/DysisImageMaskRegistration/registered_images', patient_name)
    try:
        specific_image_path = os.path.join(sequence_image_dir, patient_name + '_img' + seq_timepoint + '.bmp')
        image = np.array(Image.open(specific_image_path))
    except:
        specific_image_path = os.path.join(sequence_image_dir, patient_name + '_img' + seq_timepoint + '.jpg')
        image = np.array(Image.open(specific_image_path))

    # Getting our annotation
    sequence_image_dir = os.path.join('/projects/Dysis_Timeseries/Data/DysisImageMaskRegistration/registered_masks', patient_name)
    try:
        specific_image_path = os.path.join(sequence_image_dir, patient_name + '_img' + '056' + '.bmp')
        annot = np.array(Image.open(specific_image_path))
    except:
        specific_image_path = os.path.join(sequence_image_dir, patient_name + '_img' + '056' + '.jpg')
        annot = np.array(Image.open(specific_image_path))

    overlay_image = np.concatenate((image/255, 1-combined_mask[:,:,None]/(4*2)), axis = -1)

    fig, axs = plt.subplots(2, 2, figsize=(10, 10), facecolor='white')

    # Plot the segmented mask on the first subplot
    axs[0,0].imshow(combined_mask)
    axs[0,0].set_title('Cluster Mask')
    axs[0,0].set_xticks([])
    axs[0,0].set_yticks([])
    colorbar = axs[0, 0].imshow(combined_mask)
    fig.colorbar(colorbar, ax=axs[0, 0], orientation='vertical', fraction=0.046, pad=0.04)
    axs[0,1].imshow(annot)
    axs[0,1].set_title('Annotation')
    axs[0,1].set_xticks([])
    axs[0,1].set_yticks([])
    axs[1,0].imshow(image)
    axs[1,0].set_title(f'Image at {seq_timepoint}')
    axs[1,0].set_xticks([])
    axs[1,0].set_yticks([])
    axs[1,1].imshow(overlay_image)
    axs[1,1].set_title('Overlay')
    axs[1,1].set_xticks([])
    axs[1,1].set_yticks([])
    plt.suptitle(f'Patient {patient_name}')
    plt.savefig(save_path + title + patient_name + '_' + seq_timepoint + '_' + cluster_set)
    plt.show()
    plt.close()

    # assert len(combined_mask.shape) == 2, "Check: mask must be 2D"
    # # Normalize mask to 0-1
    # mask1 = combined_mask / 3 # Will only work when you have all classes. Might just want to leave it at 3

    # # Generate an alpha layer for the mask
    # alpha = np.where(mask1 > 0, 0.5, 0) # assuming you want half transparency for non-zero mask areas

    # # Generate RGB colormap
    # cmap = plt.get_cmap('hot') # use any colormap you like
    # mask_rgb = cmap(mask1)[:,:,:3]

    # # New image is a blend of original image and rgb mask
    # overlay_image = image.copy()
    # for channel in range(3):

    #     overlay_image[:,:,channel] = overlay_image[:,:,channel] * (1 - alpha) + mask_rgb[:,:,channel] * alpha
    # # Plot original image and new image with the overlay

    # fig, axes = plt.subplots(1, 2, figsize=(10, 10))
    # axes[0].imshow(image)
    # axes[0].set_title('Original Image')
    # axes[1].imshow(overlay_image)
    # axes[1].set_title('Image with mask')
    # plt.show()

if __name__ == '__main__':

    segmentation_path = ''
    data_path = ''
    save_path = '/projects/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Models_Outputs/Sample_Images/'
    title = 'slic_bb'

    segmentation_data = load_in_segmentations(segmentation_path)
    all_data, patients = load_in_data(data_path)
    print(patients)

    # plot_segmentations_by_cluster('01120', '056', all_data, 'Timeseries_3', segmentation_data, 0.5, save_path, title)


