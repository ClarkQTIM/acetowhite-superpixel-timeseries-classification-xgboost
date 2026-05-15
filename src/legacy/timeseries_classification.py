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

def cluster_col_to_one_hot(df, cluster_col):

    '''
    Takes a cluster column name and creates a one-hot vector for it for all the rows
    '''

    cluster_assignments = df['Timeseries_' + str(cluster_col)]
    num_classes = len(np.unique(cluster_assignments))
    # One-hot encode the classifications
    one_hot_encoded = np.eye(num_classes)[cluster_assignments - 1]

    return one_hot_encoded

def add_one_hot_to_df_drop_rest(df, one_hots):

    '''
    Adds each one-hot column to the dataframe and drops all but the column 'Vote'. Essentially, this function
    returns a dataframe with only one-hot-vectored columns and 'Vote'. So, if we had three clusters, we would
    have three columns for each row (plus 'Vote'), where each entry would be 0 except where the time series was assigned.
    '''

    df_new = pd.DataFrame(df['Vote'])
    for i in range(one_hots.shape[1]):
        df_new[i] = one_hots[:,i]

    return df_new

def create_combinations(cluster_nums, feat_columns):

    '''
    This function takes two lists, one of possible cluster numbers and one of other features, and returns all possible combinations
    of ONE cluster number and other (including none) features.
    '''

    combinations = []
    for cluster_num in cluster_nums:
        for feat_count in range(len(feat_columns) + 1):
            # Generate combinations of feat_columns with length feat_count
            feat_combinations = product(feat_columns, repeat=feat_count)
            for feat_combination in feat_combinations:
                combinations.append((cluster_num, *feat_combination))

    combinations = [set(tup) for tup in combinations]
    combinations = np.unique(combinations)

    return combinations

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

################
# Classification
################

# Decision Tree

def DecisionTree(X_train, X_test, y_train, y_test, path_to_save):


    # Define the XGBoost model
    model = tree.DecisionTreeClassifier(class_weight='balanced')

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y_test)) > 2:
        y_pred_probs = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero', 1: 'Low', 2: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero', 'Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero', 'Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()
        
    else:
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred)

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero/Low', 1: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero/Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero/Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()

    return y_pred
    
# XGBoost

# Function to train and evaluate a model
def train_and_evaluate_XGBoost(combination, train_df, val_df):
    seed_value = 20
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
        model = XGBClassifier(tree_method = "hist", device = "cuda", random_state=seed_value, nthread=40, scale_pos_weight=scale_pos_weight)
        # model = XGBClassifier(tree_method = "hist", device = "cuda", random_state=seed_value, nthread=40)
    else:
        model = XGBClassifier(tree_method = "hist", device = "cuda", random_state=seed_value, nthread=40)  # Use GPU for training. nthread = -1 as default, so we will leave that as is

    # Train the model
    model.fit(X_train_gpu, y_train_gpu)

    # Predictions
    y_pred_probs_gpu = model.predict_proba(X_val_gpu)
    if len(np.unique(y_train_gpu)) == 2:
        metric_val = roc_auc_score(cp.asnumpy(y_val_gpu), cp.asnumpy(y_pred_probs_gpu[:, 1]))
    else:
        metric_val = roc_auc_score(cp.asnumpy(y_val_gpu), cp.asnumpy(y_pred_probs_gpu), multi_class='ovr')

    features_str = ', '.join(other_feats) if other_feats else 'None'
    return_dict = {'Num Clusters': cluster_num, 'Features': features_str, 'Metric': metric_val}

    return return_dict

def XGBoost_Model(X_train, X_test, y_train, y_test, path_to_save):

    '''
    Change this to be more dynamic with confusion matrices
    '''

    # Define the XGBoost model
    model = xgb.XGBClassifier()

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y_test)) > 2:
        y_pred_probs = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero', 1: 'Low', 2: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero', 'Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero', 'Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()
        
    else:
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred)

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero/Low', 1: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero/Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero/Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()

    return y_pred

# Random Forests

def RandomForest(X_train, X_test, y_train, y_test, path_to_save):

    # Define the XGBoost model
    model = RandomForestClassifier(class_weight='balanced')

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y_test)) > 2:
        y_pred_probs = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero', 1: 'Low', 2: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero', 'Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero', 'Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()
        
    else:
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred)

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero/Low', 1: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero/Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero/Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()

    return y_pred
    
# Logistic Regression

def LR(X_train, X_test, y_train, y_test, path_to_save):

    # Normalizing the data
    ## Initialize the StandardScaler
    scaler = StandardScaler()

    ## Fit and transform the training data
    X_train = scaler.fit_transform(X_train)

    ## Transform the testing data using the same scaler
    X_test = scaler.transform(X_test)    

    # Define the XGBoost model
    model = LogisticRegression(class_weight='balanced')

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y_test)) > 2:
        y_pred_probs = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero', 1: 'Low', 2: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero', 'Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero', 'Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()
        
    else:
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred)

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero/Low', 1: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero/Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero/Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()

    return y_pred

# Support Vector Classifier

def SVC(X_train, X_test, y_train, y_test, path_to_save):

    # Normalizing the data
    ## Initialize the StandardScaler
    scaler = StandardScaler()

    ## Fit and transform the training data
    X_train = scaler.fit_transform(X_train)

    ## Transform the testing data using the same scaler
    X_test = scaler.transform(X_test)    

    # Define the XGBoost model
    model = svm.SVC(probability=True, class_weight='balanced')

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y_test)) > 2:
        y_pred_probs = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero', 1: 'Low', 2: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero', 'Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero', 'Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()
        
    else:
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred)

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero/Low', 1: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero/Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero/Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()

    return y_pred
    
# KNN

def KNN(X_train, X_test, y_train, y_test, path_to_save):

    # Define the XGBoost model
    model = KNeighborsClassifier()

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y_test)) > 2:
        y_pred_probs = model.predict_proba(X_test)
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero', 1: 'Low', 2: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero', 'Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero', 'Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()
        
    else:
        y_pred = model.predict(X_test)
        metric_val = roc_auc_score(y_test, y_pred)

        # Calculate and plot the confusion matrix
        # Relabel the class labels
        label_mapping = {0: 'Zero/Low', 1: 'High'}
        y_test_relabeled = [label_mapping[label] for label in y_test]
        y_pred_relabeled = [label_mapping[label] for label in y_pred]
        cm = confusion_matrix(y_test_relabeled, y_pred_relabeled, labels=['Zero/Low', 'High'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Zero/Low', 'High'])
        disp.plot(cmap=plt.cm.Blues)

        plt.title(f"Confusion Matrix with ROC_AUC Score {np.round(metric_val, 3)}")
        plt.savefig(path_to_save)
        plt.close()

    return y_pred

############
# Running it
############

if __name__ == "__main__":

    ############
    # Arg Parser
    ############

    parser = argparse.ArgumentParser(description='Time series classification')
    # Datasets
    parser.add_argument('-train_dict', '--train_dict', help='Training dictionary', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_train_subtract_seed_42.pkl')
    parser.add_argument('-val_dict', '--val_dict', help='Validation dictionary', type=str, default='/sddata/projects/Dysis_Timeseries/Data/dictionaries/rerunning_splits/four_classes/grid_5_bb/grid_5_bb_qc_four_class_val_subtract_seed_42.pkl')
    # Save paths
    parser.add_argument('-val_results_save_path', '--val_results_save_path', help='Where to save the validation results', type=str, default='/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Timeseries_Models_Outputs/Four_Classes/xgb_grid_5_four_classes_model_seed_testing/xgb_val_set_grid_5_four_classes_subtract_seed_42_model_seed_20.csv')
    
    args, extras = parser.parse_known_args()
    print('Args', args)

    ####################
    # Running Everything
    ####################

    train_df = load_pickle(args.train_dict)
    val_df = load_pickle(args.val_dict)

    print(f'There are {len(train_df)} training examples. Here are the columns: {train_df.columns}')
    print(f'There are {len(val_df)} validation examples. Here are the columns: {val_df.columns}')

    # Features
    feat_columns = ['AUC', 'Max_Val', 'TTR', 'Mean', 'Std']
    cluster_nums = [0, 2, 3, 4, 6, 8, 9, 10, 12] # We add the 0 so we can see what the featues do BY THEMSELVES, as this will mean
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

    print(f'We have {len(all_combinations)} combinations.')

    # Training and saving the results
    results_df = pd.DataFrame(columns=['Num Clusters', 'Features', 'Metric'])

    start = time.time()
    for combination in all_combinations:
    # for feat in feat_columns:
    # for val in cluster_nums:
        # combination = {val}
        return_dict = train_and_evaluate_XGBoost(combination, train_df, val_df)
        results_df = pd.concat([results_df, pd.DataFrame(return_dict, index=[0])], ignore_index=True)
        results_df.to_csv(args.val_results_save_path)
    end = time.time()
    print(f'Elapsed time {round(end-start, 3)}')

    # # Use joblib to parallelize the for-loop. Note, this is SLOWER because it is taking a long time to spin up extra cores with the large dataframes
    # num_workers = -1  # Set the number of parallel workers

    # delayed_calls = [delayed(train_and_evaluate_XGBoost)(combination, train_df, val_df) for combination in all_combinations[:5]]
    # results_delayed = Parallel(n_jobs=num_workers)(delayed_calls)
    # print(results_delayed)
    # results_df = pd.DataFrame(results_delayed)
    # print(results_df)