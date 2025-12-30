"""
COLPOSCOPY TIME SERIES: K-Fold Hyperparameter Search
======================================================

WHAT THIS DOES:
---------------
Performs exhaustive hyperparameter search to find the best combination of
cluster distances and statistical features for XGBoost classification.

SEARCH SPACE:
- Cluster numbers: [2, 3, 4, 6, 8, 9, 10, 12]
- Statistical features: [AUC, Max_Val, TTR, Mean, Std]
- All possible combinations tested

VALIDATION:
- 5-fold cross-validation (patient-level splits)
- Trains separate XGBoost model for each fold
- Saves results CSV for each fold

WHY K-FOLD:
-----------
With limited patient data, K-fold CV gives more reliable performance estimates
than a single train/val split. Patient-level folds ensure no data leakage
(all super-pixels from one patient stay together).

OUTPUTS:
--------
- 5 CSV files (one per fold) with AUC scores for each feature combination
- Trained cluster centroids for each fold
- (Optional) Clustering visualization plots

USAGE:
------
python 02_kfold_model_training.py --timeseries_dict <path> --voting_dict <path> \
    --graph_output_dir <output_dir> --val_results <results_dir>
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
import time
import sys

# Time Series
from tslearn.clustering import TimeSeriesKMeans

# Image Manipulation
from PIL import Image
import cv2

# Statistics
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tslearn.shapelets import LearningShapelets

# KFold
from sklearn.model_selection import KFold

## Misc
from itertools import chain, combinations
import cupy as cp

## Standard
import pickle
import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed
import os
import sys
import cupy as cp
import joblib
import sys
import argparse
import json

## Non-NN ML
from itertools import product
from xgboost import XGBClassifier, plot_importance
import xgboost as xgb
from sklearn.metrics import roc_auc_score

## Misc
import shap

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
from tslearn.shapelets import LearningShapelets

## Standard
import pickle
import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed
import os
import sys
import cupy as cp
import argparse

## Non-NN ML
from itertools import product
from xgboost import XGBClassifier
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn import tree
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

## Misc
from itertools import chain, combinations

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
            temp_df = pd.DataFrame({
                'Timeseries': value[:-1],
                'Name': [key + '_' + str(i) for i in range(len(value[:-1]))],
                'Label': [value[-1]]*len(value[:-1]),
                'Vote': dict_of_voting[key]
            })
            timeseries_df = timeseries_df.append(temp_df, ignore_index=True)
        except:
            print(key)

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

def k_means_train_val_w_distances(num_clusters, df_train, df_val, timeseries_col, random_state, path_to_save, title):

    '''
    This function creates clusters based on the TRAINING data and applies those clusters to the VAL aet, while also recording
    the distances to each cluster. All this information is passed along to the dataframes for train/val for later use.
    '''

    print(f"Euclidean k-means for {num_clusters} clusters")
    km = TimeSeriesKMeans(n_clusters=num_clusters, random_state=random_state, n_jobs=-1)

    # Training

    ## Setting up the train, val, and testing data
    X_train = df_train[timeseries_col]
    X_train = np.vstack(X_train.values).astype(np.float32)
    X_train = X_train[:, :, np.newaxis] # tslearn .fit() and .predict() require data of shape (n_ts, sz, d), so we add an extra feature definition
    
    X_val = df_val[timeseries_col]
    X_val = np.vstack(X_val.values).astype(np.float32)
    X_val = X_val[:, :, np.newaxis]

    y_train = df_train['Vote'] # Not in use
    y_val = df_val['Vote']

    ## Changing the label
    # y_test = pd.Series(['low/none' if item == 'low' or item == 'zero' else item for item in y_test])

    ## Fitting on the training data and running inference on the val and test data
    unique_labels = np.unique(y_val)
    print(unique_labels)
    # unique_labels.sort()
    # unique_labels = ['High', 'Med', 'Low', 'None']
    sz = X_train.shape[1] # Just the length of the timeseries
    km.fit(X_train) # Fitting on X_train
    y_train_pred = km.predict(X_train)
    y_pred_val = km.predict(X_val) # Predicting on X_val

    # Adding the results to our dictionary
    df_train = df_train.copy()
    df_val = df_val.copy()
    df_train[f'{timeseries_col}_{num_clusters}'] = y_train_pred
    df_val[f'{timeseries_col}_{num_clusters}'] = y_pred_val

    # Adding the distances to our dictionary

    ## Calculate distances from each time series to each cluster center
    distances_train = km.transform(X_train)
    distances_val = km.transform(X_val)

    ## Add distances as new columns to DataFrames
    for i in range(num_clusters):
        df_train[f'Distance_to_Cluster_{i+1}_in_{num_clusters}_Clusters'] = distances_train[:, i]
        df_val[f'Distance_to_Cluster_{i+1}_in_{num_clusters}_Clusters'] = distances_val[:, i]

    # Plotting
    if len(unique_labels) == 3:
        color_mapping = {
            unique_labels[0]: 'y', 
            unique_labels[1]: 'g',
            unique_labels[2]: 'b'
        }
    elif len(unique_labels) == 4:
        color_mapping = {
            unique_labels[0]: 'y', 
            unique_labels[1]: 'g',
            unique_labels[2]: 'b',
            unique_labels[3]: 'c'
        }
    elif len(unique_labels) == 2:
        color_mapping = {
            unique_labels[0]: 'y',  
            unique_labels[1]: 'g',
        }

    # Create a main plot with subplots
    fig, axes = plt.subplots(len(unique_labels), num_clusters, figsize=(num_clusters * 5, len(unique_labels) * 5))
    fig.suptitle(title, y=1.02)

    for i, label in enumerate(unique_labels):
        label = str(label)
        total_timeseries_label = np.sum(y_val == label)  # All validation timeseries with this label
        for yi in range(num_clusters):
            cluster_subset = X_val[y_pred_val == yi] # All validation timeseries assigned to this cluster
            cluster_label_subset = X_val[(y_pred_val == yi) & (y_val == label)] # All validation timeseries in this cluster of this label
            try:
                percent_cluster = len(cluster_label_subset)/len(cluster_subset) * 100 # Percentage of timeseries in this cluster with this label (column-wise on the clusters)
            except:
                percent_cluster = 0
            num_timeseries = len(cluster_label_subset)
            percent_label = (num_timeseries / total_timeseries_label) * 100  # Percentage of timeseries with this label in this cluster (row-wise on the label)
            ax = axes[i, yi]
            ax.set_title(f"Label: {label} - Cluster: {yi + 1} - Num: {num_timeseries} \n Label Wise: {percent_label:.2f}% - Cluster Wise: {percent_cluster:.2f}%")
            for xx in cluster_label_subset:
                color = color_mapping.get(label, 'k')
                ax.plot(xx.ravel(), color, alpha=.2)
            ax.plot(km.cluster_centers_[yi].ravel(), "r-")
            ax.set_xlim(0, sz)
            ax.set_ylim(-0.8, 0.8)

    # Save the plot if a path is provided
    if path_to_save is not None:
        plt.savefig(path_to_save)
    plt.close()

    return km.cluster_centers_, df_train, df_val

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

# Process Combination
def process_combination(combination):

    '''
    This function takes a set of features and returns just the integer value in that set and then the rest as a list
    '''

    non_clus_feats = []

    for element in combination:
        if isinstance(element, int):
            integer_value = element
        else:
            non_clus_feats.append(element)

    return integer_value, non_clus_feats

def cluster_dist_others(df, num_clusters, other_cols):

    '''
    This function will keep only the columns of in_{num_clusters}_Clusters and any other we add.
    As in, if we want Time-to-Rise and all distances when there are 3 columns, we would say 
    num_clusters is 3 and other_cols is [TTR]. Then, we would have the following columns as features
    ['Distance_to_Cluster_1_in_3_Clusters', 'Distance_to_Cluster_2_in_3_Clusters', 'Distance_to_Cluster_2_in_3_Clusters', 'TTR', 'Vote']

    other_cols is a list of strings for the other column names to include
    '''

    # Getting only the distance columns
    columns_to_keep = [col for col in df.columns if f'in_{num_clusters}_Clusters' in col]
    columns_to_keep.append('Vote')

    for col in other_cols:
        columns_to_keep.append(col)

    # Subset the DataFrame
    subset_df = df[columns_to_keep]

    return subset_df

# Getting the labels as classes

def get_y_labels(y):

    y_class = list()
    y = list(y)
    num_classes = len(np.unique(y))

    if num_classes == 2:
        for i in range(len(y)):
            if y[i] == 'None':
                y_class.append(0)
            elif y[i]  == 'Any':
                y_class.append(1)

    elif num_classes == 3:
        for i in range(len(y)):
            if y[i] == 'None':
                y_class.append(0)
            elif y[i] == 'Low':
                y_class.append(1)
            elif y[i]  == 'High':
                y_class.append(2)

    elif num_classes == 4:
        for i in range(len(y)):
            if y[i] == 'None':
                y_class.append(0)
            elif y[i] == 'Low':
                y_class.append(1)
            elif y[i]  == 'Med':
                y_class.append(2)
            elif y[i]  == 'High':
                y_class.append(3)

    return y_class

# Weight Balancing

def weight_balancing(y_class):

    counts = np.unique(y_class, return_counts=True)[1]
    weights = 1- counts/(np.sum(counts))
    
    return weights

# Data Preparation

def prep_data(df):

    '''
    This function takes a dataframe and returns a training dataframe that is ALL the columns except 'Name' and 'Vote' and a target
    dataframe of the 'Vote'. It is expected to be used after
    '''

    data = df.copy()

    # Separate the features and target variable
    X = data.drop(['Vote'], axis=1)
    y = data['Vote']
    y_class = get_y_labels(y)

    return X, y_class

# Function to train and evaluate a model
def train_and_evaluate_XGBoost(combination, train_df, val_df):
    seed_value = 42
    print(combination)

    # Feature preparation
    cluster_num, other_feats = process_combination(combination) # Getting the cluster numbers and other features

    # Data preparation
    train_subset = cluster_dist_others(train_df, cluster_num, other_feats)
    X_train, y_train = prep_data(train_subset)
    val_subset = cluster_dist_others(val_df, cluster_num, other_feats)
    X_val, y_val = prep_data(val_subset)
    print(len(np.unique(y_val)))

    # # Data preparation with one-hot encoded vectors only
    # one_hots_train = cluster_col_to_one_hot(train_df, cluster_num)
    # train_subset = add_one_hot_to_df_drop_rest(train_df, one_hots_train)
    # X_train, y_train = prep_data(train_subset)
    # print(X_train.columns)

    # one_hots_val = cluster_col_to_one_hot(val_df, cluster_num)
    # val_subset = add_one_hot_to_df_drop_rest(val_df, one_hots_val)
    # X_val, y_val = prep_data(val_subset)
    
    # Convert NumPy arrays to CuPy arrays
    X_train_gpu = cp.array(X_train)
    y_train_gpu = cp.array(y_train)
    X_val_gpu = cp.array(X_val)
    y_val_gpu = cp.array(y_val)

    # Define the XGBoost model
    if len(np.unique(y_train_gpu)) == 2:
        print('We are going to add weighted sampling')
        class_counts = np.bincount(y_train)
        scale_pos_weight = class_counts[0] / class_counts[1]
        # model = XGBClassifier(tree_method = "hist", device = "cuda", random_state=seed_value, nthread=40, scale_pos_weight=scale_pos_weight)
        model = XGBClassifier(tree_method = "hist", device = "cuda", random_state=seed_value, nthread=40)
    else:
        model = XGBClassifier(tree_method = "hist", device = "cuda", random_state=seed_value, nthread=40)  # Use GPU for training. nthread = -1 as default, so we will leave that as is

    # Train the model
    model.fit(X_train_gpu, y_train_gpu)

    # Predictions
    y_pred_probs = model.predict_proba(X_val)
    aucs = {}
    for class_label in np.unique(y_val):
        # if len(np.unique(y_val[:, class_label])) > 1:  # If there's more than one class in the actual labels
        auc_score = roc_auc_score(cp.asnumpy(y_val) == class_label, cp.asnumpy(y_pred_probs[:, class_label]), multi_class='ovr')
        aucs['Class_' + str(class_label)] = auc_score

    # Calculate overall AUC using 'ovr' strategy for multi-class classification
    if len(np.unique(y_val)) > 2:
        overall_auc = roc_auc_score(cp.asnumpy(y_val), cp.asnumpy(y_pred_probs), multi_class='ovr')
    else:
        overall_auc = roc_auc_score(cp.asnumpy(y_val), cp.asnumpy(y_pred_probs[:,1]))
        
    aucs['Overall'] = overall_auc

    features_str = ', '.join(other_feats) if other_feats else 'None'
    return_dict = {'Num Clusters': cluster_num, 'Features': features_str, 'AUC_per_Class': aucs}

    return return_dict, model

############
# Running it
############

if __name__ == "__main__":

    ############
    # Arg Parser
    ############

    parser = argparse.ArgumentParser(description='Time series extraction')
    # Directories and paths
    parser.add_argument('-timeseries_dict', '--timeseries_dict', help='Time series dictionary', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_four_class_voting_timeseries.pkl')
    parser.add_argument('-voting_dict', '--voting_dict', help='Time series voting dictionary', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_four_class_voting_timeseries_vote_outcomes.pkl')
    parser.add_argument('-seg_dict', '--seg_dict', help='Segmentation dictionary', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_four_class_voting_segmentations.pkl')
    # Time Series Prep
    parser.add_argument('-norm_type', '--norm_type', help='What kind of normalization to use. Options are subtract, divide, and single_value', type=str, default='subtract')
    parser.add_argument('-qc_cutoff', '--qc_cutoff', help='What cutoff to use for the quality control.', type=str, default='0.1')
    # Saving paths
    parser.add_argument('-graph_output_dir', '--graph_output_dir', help='Where the graphical outputs should go', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Four_Class_5Fold_Redo/Specific_Feature_Training/')
    parser.add_argument('-args_json_save_path', '--args_json_save_path', help='Where to save the json of the arguments', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Four_Class_5Fold_Redo/Specific_Feature_Training/feature_extraction_args.json')
    parser.add_argument('-val_results', '--val_results', help='Where to save the val results', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Four_Class_5Fold_Redo/Specific_Feature_Training/validation_results')
    # Output Naming
    parser.add_argument('-norm_name', '--norm_name', help='Name to give to the normalization graph', type=str, default='Grid_5_BB_Normalized_Subtract')
    parser.add_argument('-ewma_name', '--ewma_name', help='Name to give to the EWMA graph', type=str, default='Grid_5_BB_EWMA_Subtract')
    parser.add_argument('-qc_name', '--qc_name', help='Name to give to the quality controlled graph', type=str, default='Grid_5_BB_Quality_Controlled_Subtract')
    parser.add_argument('-cluster_name', '--cluster_name', help='', type=str, default='Grid_5_BB_Three_Class_Clustering_Val_Results_')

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
    # timeseries_df = timeseries_df.head(500000)
    print(f'Time series df before anything {timeseries_df.head()}, and length {len(timeseries_df)}')

    # '''
    # Subsetting 
    # '''

    # timeseries_df = timeseries_df.sample(int(len(timeseries_df)/10)).reset_index(drop=True)
    # print(f'Length of subset dataframe: {len(timeseries_df)}')

    # '''
    # End subsetting
    # '''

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

    # KFold
    ## Group data by patient identifier
    unique_names = list(set([name.split('_')[0] for name in qc_df['Name']]))
    unique_names.sort()

    ## Define the number of folds
    k = 5

    ## Initialize the KFold object
    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    ## Split patient identifiers into folds
    patient_split_df = pd.DataFrame(columns=['Fold', 'Train Patients', 'Test Patients'])
    fold_indices = []
    for fold, (train_index, test_index) in enumerate(kf.split(unique_names), 1):
        train_patients = [unique_names[i] for i in train_index]
        test_patients = [unique_names[i] for i in test_index]
        fold_indices.append((train_patients, test_patients))
        # Append fold details to DataFrame
        patient_split_df = patient_split_df.append({'Fold': fold,
                                                    'Train Patients': train_patients,
                                                    'Test Patients': test_patients},
                                                ignore_index=True)
    patient_split_df.to_csv(os.path.join(args.graph_output_dir, 'patient_splits.csv'))

    ## Now fold_indices contains patient identifiers for each fold
    for i, (train_patients, test_patients) in enumerate(fold_indices):
        train_fold = qc_df[qc_df['Name'].apply(lambda x: x.split('_')[0]).isin(train_patients)]
        test_fold = qc_df[qc_df['Name'].apply(lambda x: x.split('_')[0]).isin(test_patients)]
        print(f"Fold {i+1}: Train size: {len(train_fold)}, Test size: {len(test_fold)}")

        # Clustering
        cluster_nums = []
        cluster_vals = []
        qc_k_means_data_dict = {'Cluster_Nums': cluster_nums, 'Centers': cluster_vals}
        for c_nums in [10]:
            cluster_centers, qc_df_train, qc_df_val = k_means_train_val_w_distances(c_nums, train_fold, test_fold, 'Timeseries', None, path_to_save, title)
            cluster_centers = cluster_centers.squeeze(-1)
            cluster_nums.append(c_nums)
            cluster_vals.append(cluster_centers)
            qc_k_means_df = pd.DataFrame(qc_k_means_data_dict)

        '''
        Save the clusterings
        '''

        # Saving the clusterings
        print(cluster_centers)
        # sys.exit()
        path_to_save_clusters = os.path.join(args.graph_output_dir, str(c_nums) + '_' +  args.norm_type + '_' + 'fold_' + str(i) + '.pkl')
        save_data(cluster_centers, path_to_save_clusters)

        # Statistical Features
        qc_df_train = add_auc_to_dict(qc_df_train, 'Timeseries', 'AUC')
        qc_df_val = add_auc_to_dict(qc_df_val, 'Timeseries', 'AUC')

        qc_df_train = statistical_metrics(qc_df_train, 'Timeseries', 'Max_Val', 'TTR', 'Mean', 'Std')
        qc_df_val = statistical_metrics(qc_df_val, 'Timeseries', 'Max_Val', 'TTR', 'Mean', 'Std')

        # Features
        feat_columns = ['AUC', 'Max_Val', 'TTR', 'Mean', 'Std']
        cluster_nums = [0, 10] # We add the 0 so we can see what the featues do BY THEMSELVES, as this will mean
        # no cluster distances are taken into account

        all_combinations = []

        ## Generate all possible subsets of feat_columns
        all_subsets = list(chain.from_iterable(combinations(feat_columns, r) for r in range(len(feat_columns) + 1)))

        ## Iterate through cluster_nums and all_subsets to create unique combinations of ONE cluster from 0 to 12 and any number (even 0) of the features
        for num in cluster_nums:
            for subset in all_subsets:
                combined_set = set(subset)  # Create a new set for each combination
                combined_set.add(num)  # Add the cluster number to the set
                all_combinations.append(combined_set)
        all_combinations.remove({0}) # The combination set {0} means no features AND no cluster distances, i.e., nothing. So, we will get rid of it.
 
        '''
        Specific feature Set
        '''
        all_combinations = [{10, 'Std', 'Mean', 'Max_Val'}]
        '''
        End specific feature set
        '''

        print(f'We have {len(all_combinations)} combinations.')

        # Training and saving the results
        results_df = pd.DataFrame(columns=['Num Clusters', 'Features', 'AUC_per_Class'])
        print(f'Results df in the beginning: {results_df}')

        start = time.time()
        for combination in all_combinations:
        # for feat in feat_columns:
        # for val in cluster_nums:
            # combination = {val}
            return_dict, model = train_and_evaluate_XGBoost(combination, qc_df_train, qc_df_val)
            '''
            Save model here
            '''
            model.save_model(args.graph_output_dir + 'xgboost_model' + str(i) + '.json')
            '''
            End save model
            '''

            # Convert the AUC_per_Class dictionary to a list of values
            auc_per_class_values = list(return_dict['AUC_per_Class'].values())

            # Append the dictionary with modified AUC_per_Class to the DataFrame
            modified_return_dict = {
                'Num Clusters': return_dict['Num Clusters'],
                'Features': return_dict['Features'],
                'AUC_per_Class': auc_per_class_values
            }
            results_df = results_df.append(modified_return_dict, ignore_index=True)
            # results_df = pd.concat([results_df, pd.DataFrame(return_dict, index=[0])], ignore_index=True)
            results_df.to_csv(args.val_results + str(i) + '.csv')
            # print(f'results df after saving: {results_df}')

        end = time.time()
        print(f'Elapsed time {round(end-start, 3)}')