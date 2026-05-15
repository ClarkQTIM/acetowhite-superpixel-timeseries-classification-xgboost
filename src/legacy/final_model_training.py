#########
# Imports
#########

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

###########
# Functions
###########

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

# Feature Processing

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
        if col != 'None':
            columns_to_keep.append(col)

    # Subset the DataFrame
    subset_df = df[columns_to_keep]

    return subset_df

# Getting the labels as classes

def get_y_labels(y):

    y_class = list()
    y = list(y)
    num_classes = len(np.unique(y))
    print(f'Num classes {num_classes} and unique classes {np.unique(y)}')

    if num_classes == 2:
        for i in range(len(y)):
            if y[i] in ['Low', 'None']:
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

# Data Preparation

def prep_data(df):

    '''
    This function takes a dataframe and returns a training dataframe that is ALL the columns except 'Name' and 'Vote' and a target
    dataframe of the 'Vote'.
    '''

    data = df.copy()

    # Separate the features and target variable
    X = data.drop(['Vote'], axis=1)
    y = data['Vote']
    y_class = get_y_labels(y)

    return X, y_class


################
# Classification
################

# XGBoost

# Function to train and evaluate a model
def train_and_evaluate_XGBoost(combination, train_df, val_df, save_path):

    seed_value = 20

    # Feature preparation
    cluster_num, other_feats = process_combination(combination) # Getting the cluster numbers and other features

    # Data preparation
    train_subset = cluster_dist_others(train_df, cluster_num, other_feats)
    X_train, y_train = prep_data(train_subset)
    val_subset = cluster_dist_others(val_df, cluster_num, other_feats)
    X_val, y_val = prep_data(val_subset)

    # # Data preparation with one-hot encoded vectors only
    # one_hots_train = cluster_col_to_one_hot(train_df, cluster_num)
    # train_subset = add_one_hot_to_df_drop_rest(train_df, one_hots_train)
    # X_train, y_train = prep_data(train_subset, 3)
    # print(X_train.columns)

    # one_hots_val = cluster_col_to_one_hot(val_df, cluster_num)
    # val_subset = add_one_hot_to_df_drop_rest(val_df, one_hots_val)
    # X_val, y_val = prep_data(val_subset, 3)

    # Define the XGBoost model
    '''
    Note, we are keeping the XGBoost on the gpu and the data on the cpu ON PURPOSE. Though this results in slower training time, 
    it allows us to keep the column names for our feature importance graphs.
    '''
    model = XGBClassifier(tree_method = "hist", device = "cuda", random_state=seed_value)  # Use GPU for training. nthread = -1 as default, so we will leave that as is

    # Train the model
    # print(X_train.shape, len(y_train))
    model.fit(X_train, y_train)
    model.save_model(os.path.join('/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Models_Outputs/Four_Classes/xgb_grid_5_four_classes_model_seed_testing', 'xgboost_model_seed_20.json'))
    
    # Creating feature importance plots
    for import_type in ['weight', 'cover', 'gain']:
        plot_importance(model, importance_type=import_type)
        plt.savefig(save_path.split('.')[0] + '_' + import_type + '.' + save_path.split('.')[-1], bbox_inches="tight")  # Save the plot to a file
        plt.close()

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

    return return_dict, model, X_train

def shapley_values(train_df, model, path_to_save=None):
    """
    Calculate Shapley values for a machine learning model and save summary statistics, visualizations,
    feature importance ranking, interactions, and Shapley values to a specified path.

    Args:
        train_df (pandas.DataFrame): The dataset for which Shapley values should be calculated.
        model: The machine learning model to explain.
        path_to_save (str): The directory path to save the outputs. If None, the outputs are not saved.
        explainer_type (str): Type of SHAP explainer to use (e.g., 'shap.Explainer', 'shap.TreeExplainer').
        
    Returns:
        shap_values: The calculated Shapley values.
    """
    # Create a SHAP explainer
    explainer = shap.TreeExplainer(model)
    # Calculate Shapley values for your dataset (train_df)
    shap_values = explainer(train_df)
    for val in range(shap_values.shape[-1]): # Running through each of the classes
        for plot_type in ['bar', 'violin']: # Running through 'bar' and 'violin' types, as they show slightly different information
            try:
                shap_values_sub = shap_values[:,:,val] # Subsetting to only look at that class
            except:
                shap_values_sub = shap_values[:,val] # Subsetting to only look at that class
            
            summary_plot = shap.summary_plot(shap_values_sub, train_df, plot_type=plot_type, show=False)

            # Set a custom title using Matplotlib
            plt.title("Summary Plot for Class " + str(val), fontsize=16)

            # Save the figure with the added title
            path_to_save_updated = path_to_save.split('.')[0] + '_class_' + str(val) + '_' + plot_type + '.' + path_to_save.split('.')[-1]
            plt.savefig(path_to_save_updated, bbox_inches="tight")
            plt.close()

# def shapley_values(train_df, model, path_to_save=None, explainer_type='tree'):
#     """
#     Calculate Shapley values for a machine learning model and save summary statistics, visualizations,
#     feature importance ranking, interactions, and Shapley values to a specified path.

#     Args:
#         train_df (pandas.DataFrame): The dataset for which Shapley values should be calculated.
#         model: The machine learning model to explain.
#         path_to_save (str): The directory path to save the outputs. If None, the outputs are not saved.
#         explainer_type (str): Type of SHAP explainer to use (e.g., 'shap.Explainer', 'shap.TreeExplainer').
        
#     Returns:
#         shap_values: The calculated Shapley values.
#     """
#     # Create a SHAP explainer
#     if explainer_type == 'tree':
#         explainer = shap.TreeExplainer(model)
#     else:
#         explainer = shap.Explainer(model, train_df)
        
#     # Calculate Shapley values for your dataset (train_df)
#     shap_values = explainer.shap_values(train_df)

#     num_classes = 1 if isinstance(shap_values, (list,)) else shap_values.shape[0]
#     print(f' Num classes :{num_classes}')
#     for val in range(num_classes):
#         print(val)
#         for plot_type in ['bar', 'violin']:
#             try:
#                 shap_values_sub = shap_values[val]
#             except IndexError:
#                 shap_values_sub = shap_values

#             if len(shap_values_sub.shape) == 1:  # If the Shapley values are a vector
#                 shap_values_sub = shap_values_sub.reshape(-1, 1)  # Reshape it to a matrix

#             if plot_type == 'bar':
#                 shap.summary_plot(shap_values_sub, train_df, plot_type=plot_type, show=False)
#             elif plot_type == 'violin':
#                 shap.summary_plot(shap_values_sub, train_df, plot_type=plot_type, show=False)

#             plt.title("Summary Plot for Class " + str(val), fontsize=16)

#             if path_to_save:
#                 path_to_save_updated = path_to_save.split('.')[0] + '_class_' + str(val) + '_' + plot_type + '.' + path_to_save.split('.')[-1]
#                 plt.savefig(path_to_save_updated, bbox_inches="tight")
#                 plt.close()

#     return shap_values

if __name__ == "__main__":

    ############
    # Arg Parser
    ############

    parser = argparse.ArgumentParser(description='Testing data classification')
    # Datasets
    parser.add_argument('-train_dict', '--train_dict', help='Training dictionary', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_train_subtract_seed_42.pkl')
    parser.add_argument('-test_dict', '--test_dict', help='Testing dictionary', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_test_subtract_seed_42.pkl')
    parser.add_argument('-val_results_csv_path', '--val_results_csv_path', help='Validation training results csv', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Models_Outputs/Four_Classes/xgb_grid_5_four_classes_model_seed_testing/xgb_val_set_grid_5_four_classes_subtract_seed_42_model_seed_20.csv')
    
    # Save paths
    parser.add_argument('-testing_results_save_path', '--testing_results_save_path', help='Where to save the testing training results', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Models_Outputs/Four_Classes/xgb_grid_5_four_classes_model_seed_testing')
    parser.add_argument('-testing_results_name', '--testing_results_name', help='Name to give the testing results', type=str, default='xgb_test_set_grid_5_four_classes_subtract_seed_20')
    args, extras = parser.parse_known_args()
    print('Args', args)

    # Creating save path
    if not os.path.exists(args.testing_results_save_path):
        print(f'Creating the following directory {args.testing_results_save_path}')
        os.makedirs(args.testing_results_save_path)
    else:
        print(f'Save directory {args.testing_results_save_path} already exists.')

    # Save args to a JSON file
    args_dict = vars(args)
    json_file_path = os.path.join(args.testing_results_save_path, 'args.json')
    with open(json_file_path, 'w') as json_file:
        json.dump(args_dict, json_file)

    # Loading in the validation dataset model results
    val_results_df = pd.read_csv(args.val_results_csv_path)

    # Getting the best results
    best_val_results_roc_auc = np.max(val_results_df['Metric'])
    best_val_results_clusters = val_results_df['Num Clusters'][np.argmax(val_results_df['Metric'])]
    best_val_results_features = val_results_df['Features'][np.argmax(val_results_df['Metric'])]
    print(f'Best results are {round(best_val_results_roc_auc, 3)} with the following features: {best_val_results_clusters, best_val_results_features}')

    # Creating combination of those best results
    combination = set(best_val_results_features.split(', '))
    combination.add(int(best_val_results_clusters))

    # If we want to set something specific as our combination
    # combination = {0, 'AUC', 'Max_Val', 'TTR', 'Mean', 'Std'}

    # Training and testing data

    train_df_pkl = '/sddata/projects/Dysis_Timeseries/Data/dictionaries/others_OLD_11_1/slic_1000_bb_qc_three_class_train.pkl'
    train_df = load_pickle(train_df_pkl)

    test_df_pkl = '/sddata/projects/Dysis_Timeseries/Data/dictionaries/others_OLD_11_1/slic_1000_bb_qc_three_class_test.pkl'
    test_df = load_pickle(test_df_pkl)

    train_df = load_pickle(args.train_dict)
    test_df = load_pickle(args.test_dict)

    print(f'There are {len(train_df)} training examples. Here are the columns: {train_df.columns}')
    print(f'There are {len(test_df)} validation examples. Here are the columns: {test_df.columns}')

    # Training and saving the results
    # results_df = pd.DataFrame(columns=['Num Clusters', 'Features', 'AUC_per_Class'])

    return_dict, model, X_train = train_and_evaluate_XGBoost(combination, train_df, test_df, os.path.join(args.testing_results_save_path, args.testing_results_name + '_xgb_feat_importance.png'))
    # results_df = pd.concat([results_df, pd.DataFrame(return_dict, index=[0])], ignore_index=True)
    results_df = pd.DataFrame.from_dict(return_dict, orient='index').transpose()
    results_df.to_csv(os.path.join(args.testing_results_save_path, args.testing_results_name + '.csv'))
    print('Done with training.')
    # sys.exit()

    # Shapley Values
    shapley_values(X_train, model, os.path.join(args.testing_results_save_path, args.testing_results_name + '_shapley_summary.png'))