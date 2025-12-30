"""
COLPOSCOPY TIME SERIES: Data Preparation, Clustering & Feature Extraction
===========================================================================

WHAT THIS DOES:
---------------
Processes colposcopy image sequences into time series data and extracts features
for machine learning classification of rater agreement levels.

PIPELINE:
1. Load raw time series data (median green channel intensity per super-pixel)
2. Normalize time series (subtract baseline)
3. Apply EWMA smoothing (α=0.5) to reduce noise
4. Quality control: remove noisy time series (large jumps > threshold)
5. K-means clustering (10 clusters, reordered by slope)
6. Compute cluster distances for each time series
7. Extract statistical features: AUC, Max Value, Time-to-Rise, Mean, Std
8. Save processed train/val/test datasets (80/10/10 split, patient-level)

WHY THIS MATTERS:
-----------------
Raw pixel intensities over time aren't directly useful for classification.
This script transforms them into meaningful features that capture how tissue
responds to acetic acid application - a key diagnostic signal in colposcopy.

OUTPUTS:
--------
- Processed dataframes with features (train/val/test)
- Cluster centroids (saved for inference)
- Visualization plots (optional)

USAGE:
------
python 01_clustering_and_features.py --timeseries_dict <path> --voting_dict <path> \
    --norm_type subtract --qc_cutoff 0.1 --graph_output_dir <output_dir>
"""

#########
# Imports
#########

# Standard
import pickle
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import random
import os
import sys
import argparse
import json

# Time Series
from tslearn.clustering import TimeSeriesKMeans

# Image Manipulation
from PIL import Image
import cv2

# Statistics
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
# from tslearn.shapelets import LearningShapelets

###################
# Loading Functions
###################

# Saving the data
def save_data(data_to_save, path_to_save):
    with open(path_to_save, 'wb') as file:
        pickle.dump(data_to_save, file)

# Loading in the data
def load_pickle(path_to_load):
    input_file = Path(path_to_load)
    with open(input_file, 'rb') as input_fd:
        data = pickle.load(input_fd)

    return data

###########################
# Time Series Cleaning/Prep
###########################

# Generating a timeseries dataframe
def create_timeseries_df(dict_of_timeseries, dict_of_voting):
    '''
    This function creates a dataframe from the dictionary of time series which we can add on to.
    '''

    ## Getting all the info as a dataframe
    timeseries_df = pd.DataFrame()

    for key, value in dict_of_timeseries.items():
        try:            
            # Create temporary DataFrame for this patient
            temp_df = pd.DataFrame({
                'Timeseries': value[:-1],  # All but the last element as timeseries
                'Name': [key + '_' + str(i) for i in range(len(value[:-1]))],  # Create a unique name for each time series
                'Label': [value[-1]] * len(value[:-1]),  # The last element is the classification (label)
                'Vote': dict_of_voting[key]  # Get vote from dict_of_voting
            })

            # Append to the main DataFrame
            timeseries_df = pd.concat([timeseries_df, temp_df], ignore_index=True)

        except Exception as e:
            print(f"Error processing {key}: {e}")
            sys.exit()

    return timeseries_df

# Normalizing the timeseries
def normalize(timeseries_df, path_to_save, title, normalization_type):

    print(timeseries_df.head())

    '''
    This function normalizes the time series based by dividing by 255 (to put the super-pixel recorded values in [0,1]) and then
    either divides by the initial value, giving us a time series starting at 1, or subtracts the initial value, giving us a time series 
    beginning at 0.
    '''

    timeseries = list(timeseries_df['Timeseries'])
    print(len(timeseries))

    # Normalizing the timeseries
    normalized_timeseries = list()

    if normalization_type == 'subtract':
        for i in range(len(timeseries)):
            l = timeseries[i]
            l_norm = (np.array(l)/255)-(l[0]/255)
            normalized_timeseries.append(l_norm)

    elif normalization_type == 'divide':
        for i in range(len(timeseries)):
            l = timeseries[i]
            if l[0] != 0 and (np.max(l) - np.min(l)) != 0:
                l_norm = (np.array(l)-np.min(l))/(np.max(l) - np.min(l))
                normalized_timeseries.append(l_norm)
            else: # If the normal time series normalization doesn't work, we just add a time series of 0s, which will get kicked out in quality control
                l_norm = np.zeros(len(l))
                normalized_timeseries.append(l_norm)

    elif normalization_type == 'single_value':
        for i in range(len(timeseries)):
            l = timeseries[i]
            l_norm = [value/255 for value in l]
            normalized_timeseries.append(l_norm)

            
    else:
        raise ValueError("You must choose a normalization type from 'subtract' or 'divide' or, if it is a single-valed time series, 'single_value'.")

    timeseries_df['Norm_Timeseries'] = normalized_timeseries

    if path_to_save != None:

        plt.figure(figsize=(16,12))
        plt.title(title)
        print(f'We are plotting every 100th timeseries, giving us {len(range(int(np.floor(len(normalized_timeseries)/100))))} out of {len(normalized_timeseries)} timeseries.')
        for i in range(int(np.floor(len(normalized_timeseries)/100))):
            plt.plot(normalized_timeseries[i*100])
        plt.savefig(path_to_save)
        plt.close()

    return timeseries_df

# Exponentially Weighted Moving Average (On the Normalized Timeseries)
def ewma(timeseries_df, timeseries_col, alpha_val, path_to_save, title):

    '''
    This function applies Exponentially Weighted Moving Averaging to the time series to remove some of the sharp changes.
    '''

    ewma_timeseries = []
    timeseries = timeseries_df[timeseries_col]
    for i in range(len(timeseries)):
        ts = timeseries[i]
        ewma_ts = pd.Series(ts).ewm(alpha=alpha_val).mean()
        ewma_timeseries.append(ewma_ts)

    timeseries_df['EWMA_Norm_Timeseries'] = ewma_timeseries


    if path_to_save != None:

        plt.figure(figsize=(16,12))
        plt.title(title)
        print(f'We are plotting every 100th timeseries, giving us {len(range(int(np.floor(len(ewma_timeseries)/100))))} out of {len(ewma_timeseries)} timeseries.')
        for i in range(int(np.floor(len(ewma_timeseries)/100))):
            plt.plot(ewma_timeseries[i*100])
        plt.savefig(path_to_save)
        plt.close()

    return timeseries_df

# Fitting a distribution

## Getting the differences
def difference(lst):
    diff_list = []
    abs_diff_list = []
    for i in range(1, len(lst)):
        abs_diff = np.abs(lst[i] - lst[i-1])
        abs_diff_list.append(abs_diff)
        diff = (lst[i] - lst[i-1])
        diff_list.append(diff)
    return abs_diff_list, diff_list

def get_differences(timeseries_df):
        all_differences = []
        all_abs_differences = []
        timeseries_to_quality_check = timeseries_df['EWMA_Norm_Timeseries']
        for i in range(len(timeseries_to_quality_check)):
            ts = timeseries_to_quality_check[i]
            abs_diff_list, diff_list = difference(ts)
            all_differences += diff_list
            all_abs_differences += abs_diff_list

        return all_differences, all_abs_differences

## Fitting and Plotting a distribution
def fit_and_plot_distribution(data, distribution_to_fit, path_to_save, title):

    # Fit a Gaussian distribution to the data
    best_fit_distribution = distribution_to_fit
    if distribution_to_fit == 'norm':
        best_fit_params = stats.norm.fit(data)
    elif distribution_to_fit == 'expon':
        best_fit_params = stats.expon.fit(data)

    print('Best fit distribution:', best_fit_distribution)
    print('Best fit parameters:', best_fit_params)

    if path_to_save != None:
        # Plot histogram and fitted distribution
        plt.figure(figsize=(10,8))
        plt.title(title)
        plt.hist(data, density=True, alpha=0.5, label='Data', bins = 50)
        x = np.linspace(data.min(), data.max(), 100)
        if distribution_to_fit == 'norm':
            plt.plot(x, stats.norm.pdf(x, *best_fit_params), label=f'Fitted {distribution_to_fit} Distribution')
        elif distribution_to_fit == 'expon':
            plt.plot(x, stats.expon.pdf(x, *best_fit_params), label=f'Fitted {distribution_to_fit} Distribution')
        plt.savefig(path_to_save)
        plt.close()

    return best_fit_params

## Removing noisy timeseries
def create_qc_dict(names, timeseries, labels, agreement, data_dict):

    data_dict['Name'] = names
    data_dict['Timeseries'] = timeseries
    data_dict['Label'] = labels
    data_dict['Vote'] = agreement

    return data_dict

def difference(lst):
    diff_list = []
    for i in range(1, len(lst)):
        diff = np.abs(lst[i] - lst[i-1])
        diff_list.append(diff)
    return diff_list

def is_above_threshold(diff_list, threshold):
    return any(np.abs(val) > threshold for val in diff_list)

def quality_checking(timeseries_df, timeseries_col, threshold, path_to_save, title):

    timeseries_names = timeseries_df['Name']
    timeseries_labels = timeseries_df['Label']
    timeseries_votes = timeseries_df['Vote']

    quality_checked_timeseries = list()
    quality_checked_names = list()
    quality_checked_labels = list()
    quality_checked_votes = list()

    all_differences = []

    quality_checking_timeseries = timeseries_df[timeseries_col]
    for i in range(len(quality_checking_timeseries)):
        ts = quality_checking_timeseries[i]
        diff_list = difference(ts)
        all_differences += diff_list
        # large_change = is_above_threshold(diff_list, two_std_dev)
        large_change = is_above_threshold(diff_list, threshold)
        sum_ts = np.sum(ts)
        if large_change or sum_ts == 0: # If there are large differences or if the values of the ts are all 0 (meaning it has been registered out or something else is going on), we ignore them
            continue
        else:
            quality_checked_timeseries.append(ts)
            quality_checked_names.append(timeseries_names[i])
            quality_checked_labels.append(timeseries_labels[i])
            quality_checked_votes.append(timeseries_votes[i])

    print(f'After removing the low-quality timeseries (which show a large one-step absolute value change above {np.round(threshold, 3)}), we have removed {len(quality_checking_timeseries) - len(quality_checked_timeseries)} timeseries.')

    data_dict = {}
    qc_data_dict = create_qc_dict(quality_checked_names, quality_checked_timeseries, quality_checked_labels, quality_checked_votes, data_dict)
    qc_df = pd.DataFrame(qc_data_dict)

    if path_to_save != None:
    # Visual inspection of timeseries
        plt.figure(figsize=(16,12))
        plt.title(title)
        print(f'We are plotting every 100th timeseries, giving us {len(range(int(np.floor(len(quality_checked_timeseries)/100))))} timeseries.')
        for i in range(int(np.floor(len(quality_checked_timeseries)/100))):
            plt.plot(quality_checked_timeseries[i*100])
        plt.savefig(path_to_save)
        plt.close()

    return qc_df

# Elbow Method
def elbow_method(timeseries, seed, path_to_save, title):

    '''
    This function uses the Elbow Method to determine the best number of clusters. Not currently in use.
    '''

    elbow_data = []

    for n_clusters in range(1,15):

        X_train = np.array(timeseries)

        km = TimeSeriesKMeans(n_clusters=n_clusters, verbose=False, random_state=seed, n_jobs=40)
        y_pred = km.fit_predict(X_train)
        elbow_data.append((n_clusters, km.inertia_))

    if path_to_save != None:
        plt.title(title)
        pd.DataFrame(elbow_data,columns=['Clusters', 'Distance']).plot(title = f'Elbow Method for all Rater(s)', x='Clusters',y='Distance')
        plt.savefig(path_to_save)
        plt.close()

######################
# Clustering Functions
######################

# K-means Clustering Function

# Function information: https://tslearn.readthedocs.io/en/stable/gen_modules/clustering/tslearn.clustering.TimeSeriesKMeans.html

def reorder_clusters_by_slope(centroids):
    """
    Reorder clusters based on the slope of their centroids.
    
    Returns a sorted list of cluster indices:
    - Most negative slope first
    - Flat in the middle
    - Most positive slope last
    """
    # Calculate the slope for each centroid
    slopes = []
    for i, centroid in enumerate(centroids):
        slope = centroid[-1] - centroid[0]  # Change from the first to the last value
        slopes.append((i, slope))  # Store the index and slope

    # Sort clusters by slope
    slopes_sorted = sorted(slopes, key=lambda x: x[1])  # Sort by slope value

    # Extract just the cluster indices in the new order
    reordered_cluster_indices = [i for i, slope in slopes_sorted]
    
    return reordered_cluster_indices

def k_means_train_val_test_w_distances_reordered_by_slope(num_clusters, df_train, df_val, df_test, timeseries_col, random_state, path_to_save, title):
    print(f"Euclidean k-means for {num_clusters} clusters")

    # Print the number of time series in each set
    print(f"Number of time series in the train set: {len(df_train)}")
    print(f"Number of time series in the validation set: {len(df_val)}")
    print(f"Number of time series in the test set: {len(df_test)}")

    km = TimeSeriesKMeans(n_clusters=num_clusters, random_state=random_state, n_jobs=4)

    # Training
    X_train = np.vstack(df_train[timeseries_col].values).astype(np.float32)[:, :, np.newaxis]
    X_val = np.vstack(df_val[timeseries_col].values).astype(np.float32)[:, :, np.newaxis]
    X_test = np.vstack(df_test[timeseries_col].values).astype(np.float32)[:, :, np.newaxis]
    
    y_train = df_train['Vote']
    y_val = df_val['Vote']
    y_test = df_test['Vote']

    # Ensure the labels are in the desired order: None, Low, Med, High
    desired_label_order = ['None', 'Low', 'Med', 'High']
    
    unique_labels = sorted(np.unique(y_val), key=lambda x: desired_label_order.index(x))  # Sort based on the desired order
    km.fit(X_train)
    y_pred_val = km.predict(X_val)

    # Reorder clusters based on slopes (most negative -> flat -> most positive)
    reordered_cluster_indices = reorder_clusters_by_slope(km.cluster_centers_)

    # Define a color map for each unique label (use the sorted unique labels)
    color_map = ['y', 'g', 'b', 'c'][:len(unique_labels)]  # Add more colors if needed
    label_color_dict = {label: color_map[i] for i, label in enumerate(unique_labels)}

    # Adding results to dataframes
    df_train = df_train.copy()
    df_val = df_val.copy()
    df_test = df_test.copy()
    df_train[f'{timeseries_col}_{num_clusters}'] = km.predict(X_train)
    df_val[f'{timeseries_col}_{num_clusters}'] = y_pred_val
    df_test[f'{timeseries_col}_{num_clusters}'] = km.predict(X_test)

    # Adding distances
    for rank, i in enumerate(reordered_cluster_indices):
        df_train[f'Distance_to_Cluster_{rank+1}_in_{num_clusters}_Clusters'] = km.transform(X_train)[:, i]
        df_val[f'Distance_to_Cluster_{rank+1}_in_{num_clusters}_Clusters'] = km.transform(X_val)[:, i]
        df_test[f'Distance_to_Cluster_{rank+1}_in_{num_clusters}_Clusters'] = km.transform(X_test)[:, i]

    # Setting up plotting
    fig, axes = plt.subplots(len(unique_labels) + 1, num_clusters, figsize=(num_clusters * 5, (len(unique_labels) + 1) * 5))
    fig.suptitle(title, y=1.02)

    # Time-series plots
    # Manually defined time points as per your description
    time_points = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 94, 104, 114, 124]
    min_time, max_time = min(time_points), max(time_points)  # Determine the range of time points

    for i, label in enumerate(unique_labels):
        total_timeseries_label = np.sum(y_val == label)
        for rank, yi in enumerate(reordered_cluster_indices):
            cluster_subset = X_val[y_pred_val == yi]
            cluster_label_subset = X_val[(y_pred_val == yi) & (y_val == label)]
            percent_cluster = len(cluster_label_subset) / len(cluster_subset) * 100 if len(cluster_subset) > 0 else 0
            percent_label = (len(cluster_label_subset) / total_timeseries_label) * 100
            ax = axes[i, rank]
            ax.set_title(f"Label: {label} - Cluster: {rank + 1} - Num: {len(cluster_label_subset)} \n Label Wise: {percent_label:.2f}% - Cluster Wise: {percent_cluster:.2f}%")
            
            # Plot each time series using the color of the label, with the manually defined time points
            for xx in cluster_label_subset:
                y_values = xx.ravel()  # Extract the y-values from the time series
                ax.plot(time_points, y_values, color=label_color_dict[label], alpha=.2)
            
            # Plot the cluster center in red
            cluster_center = km.cluster_centers_[yi].ravel()
            ax.plot(time_points, cluster_center, "r-")
            
            # Set x-axis to the range of time_points
            ax.set_xlim(min_time, max_time)  # Adjust the x-axis limits to reflect the time range
            ax.set_ylim(-0.8, 0.8)  # Set y-axis limits (unchanged)

    # Bar chart (bottom row)
    for rank, yi in enumerate(reordered_cluster_indices):
        label_counts = [(y_val[(y_pred_val == yi) & (y_val == label)].shape[0]) for label in desired_label_order]
        total_labels = [np.sum(y_val == label) for label in desired_label_order]  # Total number of time series in each class
        total_in_cluster = np.sum(y_pred_val == yi)  # Total number of time series in the cluster

        # Normalize the counts by dividing by the total number of time series in each class
        normalized_counts = [label_counts[i] / total_labels[i] if total_labels[i] > 0 else 0 for i in range(len(desired_label_order))]

        # Dynamically set the max y-axis limit based on the highest normalized value
        max_normalized_value = max(normalized_counts) if max(normalized_counts) > 0 else 0.01  # Avoid zero division or flat plot

        ax = axes[len(unique_labels), rank]

        # Plot the normalized counts with dynamic y-axis scaling
        bar = ax.bar(desired_label_order, normalized_counts, color=[label_color_dict.get(label, 'gray') for label in desired_label_order])
        ax.set_title(f"Cluster {rank + 1} Normalized Class Distribution")
        ax.set_ylim(0, max_normalized_value + 0.05 * max_normalized_value)  # Scale y-axis dynamically with a small margin
        ax.set_xticks(range(len(desired_label_order)))
        ax.set_xticklabels(desired_label_order)

    # Save the first set of plots
    if path_to_save is not None:
        plt.savefig(path_to_save)
    plt.close()

    # Second plots
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    # No suptitle anymore
    title_map = {
        'None': 'Class: No Agreement',
        'Low': 'Class: Low Agreement',
        'Med': 'Class: Medium Agreement',
        'High': 'Class: High Agreement'
    }

    for i, label in enumerate(unique_labels):
        class_in_clusters = [
            (y_pred_val[(y_pred_val == yi) & (y_val == label)].shape[0])
            for yi in reordered_cluster_indices
        ]
        total_in_class = np.sum(y_val == label)
        normalized_class_in_clusters = [
            count / total_in_class if total_in_class > 0 else 0
            for count in class_in_clusters
        ]

        ax = axes[i]
        ax.bar(
            range(1, num_clusters + 1),
            normalized_class_in_clusters,
            color=label_color_dict.get(label, 'gray')
        )
        
        # Add text instead of title
        ax.text(
            0.02, 0.9,  # x and y in axes fraction
            title_map.get(label, f"Class: {label}"),
            transform=ax.transAxes,
            fontsize=12,
            # fontweight='bold',
            va='top',
            ha='left'
        )

        ax.set_ylim(0, 0.35)
        ax.set_xticks(range(1, num_clusters + 1))
        ax.set_xlabel('Cluster')

        # Only show y-labels on left column
        if i in [0, 2]:
            ax.set_ylabel('Normalized Count')
        else:
            ax.set_ylabel('')

    plt.tight_layout()

    if path_to_save is not None:
        second_plot_path = path_to_save.replace('.png', '_class_distribution_v2.png')
        plt.savefig(second_plot_path)

    # Save associated metadata
    df_plot_data = pd.DataFrame({
        'TrueLabel': y_val,
        'PredCluster': y_pred_val
    })
    df_plot_data.to_csv(path_to_save.replace('.png', '_cluster_labels.csv'), index=False)

    with open(path_to_save.replace('.png', '_cluster_order.json'), 'w') as f:
        json.dump(reordered_cluster_indices.tolist(), f)

    with open(path_to_save.replace('.png', '_label_colors.json'), 'w') as f:
        json.dump(label_color_dict, f)

    plt.close()



    # # Second set of plots: Distribution of each class across clusters
    # fig, axes = plt.subplots(1, len(unique_labels), figsize=(len(unique_labels) * 5, 5))
    # fig.suptitle(f"Class Distribution Across Clusters", y=1.02)

    # for i, label in enumerate(unique_labels):
    #     # Count how many time series of this label are in each cluster
    #     class_in_clusters = [(y_pred_val[(y_pred_val == yi) & (y_val == label)].shape[0]) for yi in reordered_cluster_indices]  
    #     total_in_class = np.sum(y_val == label)  # Total count of this class

    #     # Normalize by dividing by the total number of the class
    #     normalized_class_in_clusters = [count / total_in_class if total_in_class > 0 else 0 for count in class_in_clusters]

    #     ax = axes[i]
    #     ax.bar(range(1, num_clusters + 1), normalized_class_in_clusters, color=label_color_dict.get(label, 'gray'))
    #     ax.set_title(f"Class {label} Distribution")
    #     ax.set_xlabel('Cluster')
    #     ax.set_ylabel('Normalized Count')
    #     ax.set_ylim(0, 0.35)  # Normalize between 0 and 1
    #     ax.set_xticks(range(1, num_clusters + 1))

    # # Save the second set of plots
    # if path_to_save is not None:
    #     second_plot_path = path_to_save.replace('.png', '_class_distribution_v2.png')  # Change the file name
    #     plt.savefig(second_plot_path)
    # plt.close()

    return km.cluster_centers_, df_train, df_val, df_test




def create_k_means_df(k_means_dict):

    '''
    This function records the exemplar clusters from fitting on the TRAIN set, in case we want to use them for something.
    '''

    names = k_means_dict.keys()
    clusters = k_means_dict.values()
    k_means_df = pd.DataFrame({'Name': names, 'Timeseries': clusters})

    return k_means_df

################################
# Statistical Feature Extraction
################################

# Area-Under_Curve
def trapezoidal_rule(timeseries):

    '''
    We are going to implement the trapezoidal rule to estimate the area under the curve. Because the points are evenly spaced with spacing 1,
    we have that delta_x/2=0.5
    '''

    area = 0

    for i in range(len(timeseries)):
        if i == 0 or i == len(timeseries):
            area += timeseries[i]
        else:
            area += timeseries[i]*2

    return area/2

def add_auc_to_dict(df, col_name, auc_col_name):

    timeseries_values = df[col_name]
    auc_vals = []
    for ts in timeseries_values:
        auc_vals.append(trapezoidal_rule(ts))

    df[auc_col_name] = auc_vals

    return df

# Statistical Metrics
def statistical_metrics(df, timeseries_col, max_val_col_name, ttr_col_name, mean_col_name, std_col_name):

    '''
    This function provides statistical metrics, Max Value, Time-To-Rise, Mean, and Standard Deviation for each time series and returns them as
    a dataframe.
    '''

    max_vals = []
    times_to_rise = []
    mean_vals = []
    std_vals = []

    timeseries_values = df[timeseries_col]
    for ts in timeseries_values:
        max_val = np.max(ts)
        time_to_rise = list(ts).index(max_val)
        mean = np.mean(ts)
        std = np.std(ts)
        max_vals.append(max_val)
        times_to_rise.append(time_to_rise)
        mean_vals.append(mean)
        std_vals.append(std)
    
    df[max_val_col_name] = max_vals
    df[ttr_col_name] = times_to_rise
    df[mean_col_name] = mean_vals
    df[std_col_name] = std_vals

    return df

#####################
# Shapelet Extraction
#####################

'''
10/13: Not currently in use
'''

# Getting the labels as classes
def get_hist_labels(y, num_classes):
    y_class = list()
    if num_classes == 3:
        for i in range(len(y)):
            if y[i] in ['Negative', 'CIN1']:
                y_class.append(0)
            elif y[i] in ['CIN2']:
                y_class.append(1)
            elif y[i] in ['CIN3', 'AIS', 'Invasive']:
                y_class.append(2)
    else:
        for i in range(len(y)):
            if y[i] in ['Negative', 'CIN1', 'CIN2']:
                y_class.append(0)
            elif y[i] in ['CIN3', 'AIS', 'Invasive']:
                y_class.append(1)

    return y_class

def get_agreement_labels(y, num_classes):
    y_class = list()
    if num_classes == 3:
        for i in range(len(y)):
            if y[i]  == 'zero':
                y_class.append(0)
            elif y[i] == 'low':
                y_class.append(1)
            elif y[i] == 'high':
                y_class.append(2)
    
    else:
        for i in range(len(y)):
            if y[i] in ['zero', 'low']:
                y_class.append(0)
            elif y[i] == 'high':
                y_class.append(1)

    return y_class

# Learning Shapelets Classification
def distance_to_shapelets(df, distances_col_name, y_type, num_classes):
    # Separate the features and target variable
    X = list(df['Timeseries'])
    y = df['Agreement']
    if y_type == 'agreement':
        y_class = get_agreement_labels(y, num_classes)
    if y_type == 'histology':
        y_class = get_hist_labels(y, num_classes)

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.1, stratify=y_class)

    # Define the XGBoost model
    model = LearningShapelets(n_shapelets_per_size={3: 1})

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y_class)) > 2:
        y_pred = model.predict_proba(X_test)
        # Evaluate the model
        metric_val = roc_auc_score(y_test, y_pred, multi_class='ovr')
    else:
        y_pred = model.predict(X_test)
        # Evaluate the model
        metric_val = roc_auc_score(y_test, y_pred)

    print("AUC Score:", np.round(metric_val, 3))

    distances = model.transform(X)

    df[distances_col_name] = distances

    return df

############
# Running it
############

if __name__ == "__main__":

    ############
    # Arg Parser
    ############

    parser = argparse.ArgumentParser(description='Time series extraction')
    # Directories and paths
    parser.add_argument('-timeseries_dict', '--timeseries_dict', help='Time series dictionary', type=str, default='/scratch90/chris/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_four_class_voting_timeseries.pkl')
    parser.add_argument('-voting_dict', '--voting_dict', help='Time series voting dictionary', type=str, default='/scratch90/chris/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_four_class_voting_timeseries_vote_outcomes.pkl')
    parser.add_argument('-seg_dict', '--seg_dict', help='Segmentation dictionary', type=str, default='/scratch90/chris/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_four_class_voting_segmentations.pkl')
    # Time Series Prep
    parser.add_argument('-norm_type', '--norm_type', help='What kind of normalization to use. Options are subtract, divide, and single_value', type=str, default='subtract')
    parser.add_argument('-qc_cutoff', '--qc_cutoff', help='What cutoff to use for the quality control.', type=str, default='0.1')
    # Saving paths
    parser.add_argument('-graph_output_dir', '--graph_output_dir', help='Where the graphical outputs should go', type=str, default='/scratch90/chris/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Clustering_Outputs/Grid_5_BB_Four_Classes_seed_42/Subtract')
    parser.add_argument('-qc_df_train_save_path', '--qc_df_train_save_path', help='Where to save the Quality-Controlled Training dataframe', type=str, default='/scratch90/chris/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_train_subtract_seed_42.pkl')
    parser.add_argument('-qc_df_val_save_path', '--qc_df_val_save_path', help='Where to save the Quality-Controlled Val dataframe', type=str, default='/scratch90/chris/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_val_subtract_seed_42.pkl')
    parser.add_argument('-qc_df_test_save_path', '--qc_df_test_save_path', help='Where to save the Quality-Controlled Test dataframe', type=str, default='/scratch90/chris/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_test_subtract_seed_42.pkl')
    parser.add_argument('-qc_k_means_save_path', '--qc_k_means_save_path', help='Where to save the K-means clusters', type=str, default='/scratch90/chris/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_clusters_subtract_seed_42.pkl')
    parser.add_argument('-args_json_save_path', '--args_json_save_path', help='Where to save the json of the arguments', type=str, default='/scratch90/chris/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Clustering_Outputs/Grid_5_BB_Four_Classes_seed_42/Subtract/clustering_5_bb_four_class_subtract_args_031624_seed_42.json')
    # Output Naming
    parser.add_argument('-norm_name', '--norm_name', help='Name to give to the normalization graph', type=str, default='Grid_5_BB_Normalized_Subtract')
    parser.add_argument('-ewma_name', '--ewma_name', help='Name to give to the EWMA graph', type=str, default='Grid_5_BB_EWMA_Subtract')
    parser.add_argument('-qc_name', '--qc_name', help='Name to give to the quality controlled graph', type=str, default='Grid_5_BB_Quality_Controlled_Subtract')
    parser.add_argument('-cluster_name', '--cluster_name', help='', type=str, default='Grid_5_BB_Two_Class_Clustering_Val_Results_')

    args, extras = parser.parse_known_args()
    print('Args', args)

    # Save the arguments to a JSON file
    with open(args.args_json_save_path, 'w') as args_file:
        args_dict = vars(args)  # Convert args namespace to a dictionary
        json.dump(args_dict, args_file, indent=4)

    ####################
    # Running Everything
    ####################

    timeseries_only_df = load_pickle(args.timeseries_dict)
    voting_df = load_pickle(args.voting_dict)
    timeseries_df = create_timeseries_df(timeseries_only_df, voting_df)
    # timeseries_df = timeseries_df.head(200000)
    print(f'Time series df before anything {timeseries_df.head()}, and length {len(timeseries_df)}')

    # Cleaning
    path_to_save = None # This will make sure we aren't saving anything
    # path_to_save = args.graph_output_dir + args.norm_name
    title = 'Normalized'
    qc_df = normalize(timeseries_df, path_to_save, title, args.norm_type)
    print(f'Time series df after normalization {qc_df.head()}')

    # path_to_save = args.graph_output_dir + args.ewma_name
    title = 'EWMA Normalized'
    qc_df = ewma(qc_df, 'Norm_Timeseries', 0.5, path_to_save, title)
    print(f'Time series df after EWMA {qc_df.head()}')

    # path_to_save = args.graph_output_dir + args.qc_name
    title = 'Quality Controlled EWMA Normalized'
    qc_df = quality_checking(qc_df, 'EWMA_Norm_Timeseries', float(args.qc_cutoff), path_to_save, title)
    print(f'Time series df after normalization {qc_df.head()}')

    # Split the data into training, validation, and testing sets
    unique_names = list(set([name.split('_')[0] for name in qc_df['Name']]))
    unique_names.sort()

    train_set, test_and_val_set = train_test_split(unique_names, train_size=0.8, random_state=42) # 80% split for training
    val_set, test_set = train_test_split(test_and_val_set, test_size=0.5, random_state=42) # 50% split of the remaining (so, 10%) for val and test
    qc_df_train = qc_df[qc_df['Name'].str.split('_', expand=True).isin(train_set).any(axis=1)]
    qc_df_val = qc_df[qc_df['Name'].str.split('_', expand=True).isin(val_set).any(axis=1)]
    qc_df_test = qc_df[qc_df['Name'].str.split('_', expand=True).isin(test_set).any(axis=1)]

    print(len(train_set), len(val_set), len(test_set))
    
    '''
    1/18: There is an error with qc_df_test. It was originally: 
    qc_df_test = qc_df[qc_df['Name'].str.split('_', expand=True).isin(test_set).any(axis=1)]
    Which essentially makes it train and val combined. However, this not used in training, so we are still ok! Just have to make sure a patient we want
    to run inference on isn't already in the train (or val, for that matter) set!
    '''

    # Saving intermittently
    save_data(qc_df_train, args.qc_df_train_save_path)
    save_data(qc_df_val, args.qc_df_val_save_path)
    save_data(qc_df_test, args.qc_df_test_save_path)

    # Clustering
    cluster_nums = []
    cluster_vals = []
    qc_k_means_data_dict = {'Cluster_Nums': cluster_nums, 'Centers': cluster_vals}
    # for c_nums in [2,3,4,6,8,9,10,12]:
    for c_nums in [10]:
    # for c_nums in [2]:
        path_to_save = os.path.join(args.graph_output_dir, args.cluster_name + str(c_nums) + '_' +  args.norm_type + '.png')
        title = 'Clusters'
        cluster_centers, qc_df_train, qc_df_val, qc_df_test = k_means_train_val_test_w_distances_reordered_by_slope(c_nums, qc_df_train, qc_df_val, qc_df_test, 'Timeseries', 42, path_to_save, title)
        # Saving intermittently
        save_data(qc_df_train, args.qc_df_train_save_path)
        save_data(qc_df_val, args.qc_df_val_save_path)
        save_data(qc_df_test, args.qc_df_test_save_path)
        cluster_centers = cluster_centers.squeeze(-1)
        cluster_nums.append(c_nums)
        cluster_vals.append(cluster_centers)
        qc_k_means_df = pd.DataFrame(qc_k_means_data_dict)
        save_data(qc_k_means_df, args.qc_k_means_save_path)

    # Statistical Features
    qc_df_train = add_auc_to_dict(qc_df_train, 'Timeseries', 'AUC')
    qc_df_val = add_auc_to_dict(qc_df_val, 'Timeseries', 'AUC')
    qc_df_test = add_auc_to_dict(qc_df_test, 'Timeseries', 'AUC')

    qc_df_train = statistical_metrics(qc_df_train, 'Timeseries', 'Max_Val', 'TTR', 'Mean', 'Std')
    qc_df_val = statistical_metrics(qc_df_val, 'Timeseries', 'Max_Val', 'TTR', 'Mean', 'Std')
    qc_df_test = statistical_metrics(qc_df_test, 'Timeseries', 'Max_Val', 'TTR', 'Mean', 'Std')

    '''
    Shapelets are currently not in use. 
    '''
    # # Shapelets
    # # qc_df = distance_to_shapelets(qc_df, 'Dist_Shapelets', 'agreement', 2)

    # Saving
    sys.exit()
    save_data(qc_df_train, args.qc_df_train_save_path)
    save_data(qc_df_val, args.qc_df_val_save_path)
    save_data(qc_df_test, args.qc_df_test_save_path)
    save_data(qc_k_means_df, args.qc_k_means_save_path)