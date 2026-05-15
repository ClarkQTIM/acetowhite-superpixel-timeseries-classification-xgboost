'''
This is the .py version of the notebook Image_Classification.py
10/11: Not in use for some time
'''

#########
# Imports
#########

## Standard
import pickle
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

## Non-NN ML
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

###########
# Functions
###########

# Loading in the data
def load_pickle(path_to_load):
    input_file = Path(path_to_load)
    with open(input_file, 'rb') as input_fd:
        data = pickle.load(input_fd)

    return data

def subsetting_df(image_name, full_df):

    return full_df[full_df['Name'].str.contains(image_name)] # Subsetting the dataframe for only the image we want

def feature_organization(subset_df, timeseries_col):

    # Getting the numerical values
    sub_df_without_name = subset_df.copy()
    label = list(set(sub_df_without_name['Label']))[0]
    numeric_df = sub_df_without_name[['AUC', 'Max_Val', 'TTR', 'Mean', 'Std']]

    # Getting the one-hot encoding
    timeseries_df = sub_df_without_name[timeseries_col]
    unique_clusters = list(np.unique(timeseries_df, return_counts=True)[0])
    cluster_counts = list(np.unique(timeseries_df, return_counts=True)[1])
    '''
    Note here that because an image's timeseries might not reach all the clusters, we are going to have to be careful with constructing the one-hot.
    We are going to essentially do it by hand.
    '''
    index_of_most_common_cluster_assignment = np.argmax(cluster_counts)
    most_common_cluster_assignment = unique_clusters[index_of_most_common_cluster_assignment]
    one_hot_vector = np.eye(12)[most_common_cluster_assignment]

    return list(one_hot_vector)+ list(numeric_df.quantile(0.75)), label

def create_image_level_features(df):

    # Getting all the image names
    all_names = list(set([name.split('_')[0] for name in df['Name']]))

    # Preparing our lists we will populate
    Cat_1 = []
    Cat_2 = []
    Cat_3 = []
    Cat_4 = []
    Cat_5 = []
    Cat_6 = []
    Cat_7 = []
    Cat_8 = []
    Cat_9 = []
    Cat_10 = []
    # Cat_11 = []
    # Cat_12 = []
    AUCs = []
    Max_Vals = []
    TTRs = []
    Means = []
    Stds = []
    labels = []

    # Populating our lists
    for name in all_names:

        # Getting the information about that patient
        subset_df = subsetting_df(name, df)
        feats, label = feature_organization(subset_df, 'Timeseries_4_Default')

        # Appending everything
        Cat_1.append(feats[0])
        Cat_2.append(feats[1])
        Cat_3.append(feats[2])
        Cat_4.append(feats[3])
        Cat_5.append(feats[4])
        Cat_6.append(feats[5])
        Cat_7.append(feats[6])
        Cat_8.append(feats[7])
        Cat_9.append(feats[8])
        Cat_10.append(feats[9])
        # Cat_11.append(feats[10])
        # Cat_12.append(feats[11])
        AUCs.append(feats[12])
        Max_Vals.append(feats[13])
        TTRs.append(feats[14])
        Means.append(feats[15])
        Stds.append(feats[16])
        labels.append(label)

    # Creating our dataframe
    # image_feat_dict = {'Name':all_names, 'Label': labels, 'Cat_1': Cat_1, 'Cat_2':Cat_2, 'Cat_3':Cat_3,
    #                    'Cat_4':Cat_4, 'Cat_5':Cat_5, 'Cat_6':Cat_6, 'Cat_7':Cat_7, 'Cat_8':Cat_8, 'Cat_9':Cat_9,
    #                    'Cat_10':Cat_10, 'Cat_11':Cat_11, 'Cat_12':Cat_12, 'AUC':AUCs, 'Max_Val':Max_Vals, 'TTR':TTRs, 
    #                    'Mean':Means, 'Std':Stds}
    image_feat_dict = {'Name':all_names, 'Label': labels, 'Cat_1': Cat_1, 'Cat_2':Cat_2, 'Cat_3':Cat_3, 'Cat_4':Cat_4,
                        'Cat_5':Cat_5, 'Cat_6':Cat_6, 'Cat_7':Cat_7, 'Cat_8':Cat_8, 'Cat_9':Cat_9, 'Cat_10':Cat_10,
                        'AUC':AUCs, 'Max_Val':Max_Vals, 'TTR':TTRs, 'Mean':Means, 'Std':Stds}

    image_feat_df = pd.DataFrame(image_feat_dict)

    return image_feat_df

# Getting the labels as classes

def get_y_labels(y):
    y_class = list()
    for i in range(len(y)):
        if y[i] in ['Negative', 'CIN1', 'CIN2']:
            y_class.append(0)
        elif y[i] in ['CIN3', 'AIS', 'Invasive']:
            y_class.append(1)

    return y_class

# Weight Balancing

def weight_balancing(y_class):

    counts = np.unique(y_class, return_counts=True)[1]
    weights = 1- counts/(np.sum(counts))
    
    return weights

# Data Preparation

def prep_data(df):

    data = df.copy()

    # Separate the features and target variable
    X = data.drop(['Name', 'Label'], axis=1)
    y = data['Label']
    y_class = get_y_labels(y)

    return X, y_class

################
# Classification
################

# Decision Tree

def DecisionTree(X,y, print_final_score):

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(np.array(X), np.array(y), stratify=y, test_size=0.1)
    # print(X_train)

    # Define the XGBoost model
    model = tree.DecisionTreeClassifier(class_weight='balanced')

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y)) > 2:
        y_pred = model.predict_proba(X_test)
    else:
        y_pred = model.predict(X_test)

    # Evaluate the model
    metric_val = roc_auc_score(y_test, y_pred)

    if print_final_score:
        print("AUC Score:", np.round(metric_val, 3))
    else:
        return metric_val
    
# Running Statistical Analysis on the Outcome

## K-Fold function
def DecisionTree_KFold(X, y, k_fold):
        
    clf = tree.DecisionTreeClassifier(class_weight='balanced')

    if len(np.unique(y)) >2:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold, method='predict_proba')

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv, multi_class='ovr')

    else:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold)

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv)


    return auc_score_cv

## Monte Carlo Function
def run_mc_and_kfold_mc_decision_tree(df, path_to_save):

    # MC
    ## Data
    X, y_class = prep_data(df)
    ## Running the parallel function
    num_iterations = 10000
    auc_vals = Parallel(n_jobs=-1)(delayed(DecisionTree)(X,y_class, False) for _ in range(num_iterations))

    # K-Fold Validation
    ## Running the function
    k_fold = 10
    k_fold_auc_vals = Parallel(n_jobs=-1)(delayed(DecisionTree_KFold)(X,y_class, k_fold) for _ in range(num_iterations))

    # Plotting
    plt.figure(figsize=(10,8))
    plt.hist(auc_vals, bins = 50, label = 'MC')
    plt.hist(k_fold_auc_vals, bins = 50, label = r'{:.0f}-Fold Validation'.format(k_fold))
    plt.legend()
    title = r'%d MC Iterations AUC: $\mu$ = %.2f, $\sigma$ = %.2f, $\mu_{%d}$ = %.2f, $\sigma_{%d}$= %.2f' % (num_iterations, np.mean(auc_vals), np.std(auc_vals), k_fold, np.mean(k_fold_auc_vals), k_fold, np.std(k_fold_auc_vals))
    plt.title(title)
    plt.savefig(path_to_save)
    plt.close()

# XGBoost

def XGBoost_Model(X,y, print_final_score):

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y)

    # Define the XGBoost model
    model = xgb.XGBClassifier()

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y)) > 2:
        y_pred = model.predict_proba(X_test)
    else:
        y_pred = model.predict(X_test)

    # Evaluate the model
    metric = roc_auc_score(y_test, y_pred, multi_class='ovr')
    if print_final_score:
        print("AUC Score:", np.round(metric, 3))
    else:
        return metric
    
## K-Fold function
def XGBoost_KFold(X, y, k_fold):

    # Define the XGBoost model
    clf = xgb.XGBClassifier()

    if len(np.unique(y)) >2:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold, method='predict_proba')

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv, multi_class='ovr')

    else:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold)

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv)

    return auc_score_cv

## Monte Carlo Function
def run_mc_and_kfold_mc_xgboost(df, path_to_save):

    # MC
    ## Data
    X, y_class = prep_data(df)
    ## Running the parallel function
    num_iterations = 10000
    auc_vals = Parallel(n_jobs=40)(delayed(XGBoost_Model)(X,y_class, False) for _ in range(num_iterations))

    # K-Fold Validation
    ## Running the function
    k_fold = 10
    k_fold_auc_vals = Parallel(n_jobs=40)(delayed(XGBoost_KFold)(X,y_class,k_fold) for _ in range(num_iterations))

    # Plotting
    plt.figure(figsize=(10,8))
    plt.hist(auc_vals, bins = 50, label = 'MC')
    plt.hist(k_fold_auc_vals, bins = 50, label = r'{:.0f}-Fold Validation'.format(k_fold))
    plt.legend()
    title = r'%d MC Iterations AUC: $\mu$ = %.2f, $\sigma$ = %.2f, $\mu_{%d}$ = %.2f, $\sigma_{%d}$= %.2f' % (num_iterations, np.mean(auc_vals), np.std(auc_vals), k_fold, np.mean(k_fold_auc_vals), k_fold, np.std(k_fold_auc_vals))
    plt.title(title)
    plt.savefig(path_to_save)
    plt.close()

# Random Forests

def RandomForest(X,y, print_final_score):

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y)

    # Define the XGBoost model
    model = RandomForestClassifier(class_weight='balanced')

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y)) > 2:
        y_pred = model.predict_proba(X_test)
    else:
        y_pred = model.predict(X_test)

    # Evaluate the model
    metric = roc_auc_score(y_test, y_pred, multi_class='ovr')
    if print_final_score:
        print("AUC Score:", np.round(metric, 3))
    else:
        return metric
    
## K-Fold function
def RandomForest_KFold(X, y, k_fold):

    # Define the XGBoost model
    clf = RandomForestClassifier(class_weight='balanced')

    if len(np.unique(y)) >2:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold, method='predict_proba')

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv, multi_class='ovr')

    else:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold)

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv)

    return auc_score_cv

## Monte Carlo Function
def run_mc_and_kfold_mc_randomforest(df, path_to_save):

    # MC
    ## Data
    X, y_class = prep_data(df)
    ## Running the parallel function
    num_iterations = 10000
    auc_vals = Parallel(n_jobs=40)(delayed(RandomForest)(X,y_class, False) for _ in range(num_iterations))

    # K-Fold Validation
    ## Running the function
    k_fold = 10
    k_fold_auc_vals = Parallel(n_jobs=40)(delayed(RandomForest_KFold)(X,y_class,k_fold) for _ in range(num_iterations))

    # Plotting
    plt.figure(figsize=(10,8))
    plt.hist(auc_vals, bins = 50, label = 'MC')
    plt.hist(k_fold_auc_vals, bins = 50, label = r'{:.0f}-Fold Validation'.format(k_fold))
    plt.legend()
    title = r'%d MC Iterations AUC: $\mu$ = %.2f, $\sigma$ = %.2f, $\mu_{%d}$ = %.2f, $\sigma_{%d}$= %.2f' % (num_iterations, np.mean(auc_vals), np.std(auc_vals), k_fold, np.mean(k_fold_auc_vals), k_fold, np.std(k_fold_auc_vals))
    plt.title(title)
    plt.savefig(path_to_save)
    plt.close()

# Logistic Regression

def LR(X,y, print_final_score):

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y)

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
    if len(np.unique(y)) > 2:
        y_pred = model.predict_proba(X_test)
    else:
        y_pred = model.predict(X_test)

    # Evaluate the model
    metric = roc_auc_score(y_test, y_pred, multi_class='ovr')
    if print_final_score:
        print("AUC Score:", np.round(metric, 3))
    else:
        return metric 

## K-Fold function
def LR_KFold(X, y, k_fold):

    # Normalizing the data
    ## Initialize the StandardScaler
    scaler = StandardScaler()

    ## Fit and transform the training data
    X = scaler.fit_transform(X)

    # Define the XGBoost model
    clf = LogisticRegression(class_weight='balanced')

    if len(np.unique(y)) >2:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold, method='predict_proba')

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv, multi_class='ovr')

    else:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold)

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv)

    return auc_score_cv

## Monte Carlo Function
def run_mc_and_kfold_mc_lr(df, path_to_save):

    # MC
    ## Data
    X, y_class = prep_data(df)
    ## Running the parallel function
    num_iterations = 10000
    auc_vals = Parallel(n_jobs=40)(delayed(LR)(X,y_class, False) for _ in range(num_iterations))

    # K-Fold Validation
    ## Running the function
    k_fold = 10
    k_fold_auc_vals = Parallel(n_jobs=40)(delayed(LR_KFold)(X,y_class,k_fold) for _ in range(num_iterations))

    # Plotting
    plt.figure(figsize=(10,8))
    plt.hist(auc_vals, bins = 50, label = 'MC')
    plt.hist(k_fold_auc_vals, bins = 50, label = r'{:.0f}-Fold Validation'.format(k_fold))
    plt.legend()
    title = r'%d MC Iterations AUC: $\mu$ = %.2f, $\sigma$ = %.2f, $\mu_{%d}$ = %.2f, $\sigma_{%d}$= %.2f' % (num_iterations, np.mean(auc_vals), np.std(auc_vals), k_fold, np.mean(k_fold_auc_vals), k_fold, np.std(k_fold_auc_vals))
    plt.title(title)
    plt.savefig(path_to_save)
    plt.close()

# Support Vector Classifier

def SVC(X,y, print_final_score):

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y)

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
    if len(np.unique(y)) > 2:
        y_pred = model.predict_proba(X_test)
    else:
        y_pred = model.predict(X_test)

    # Evaluate the model
    metric = roc_auc_score(y_test, y_pred, multi_class='ovr')
    if print_final_score:
        print("AUC Score:", np.round(metric, 3))
    else:
        return metric
    
## K-Fold function
def SVC_KFold(X, y, k_fold):

    # Normalizing the data
    ## Initialize the StandardScaler
    scaler = StandardScaler()

    ## Fit and transform the training data
    X = scaler.fit_transform(X)

    # Define the XGBoost model
    clf = svm.SVC(probability=True, class_weight='balanced')

    if len(np.unique(y)) >2:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold, method='predict_proba')

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv, multi_class='ovr')

    else:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold)

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv)

    return auc_score_cv

## Monte Carlo Function
def run_mc_and_kfold_mc_svc(df, path_to_save):

    # MC
    ## Data
    X, y_class = prep_data(df)
    ## Running the parallel function
    num_iterations = 10000
    auc_vals = Parallel(n_jobs=40)(delayed(SVC)(X,y_class, False) for _ in range(num_iterations))

    # K-Fold Validation
    ## Running the function
    k_fold = 10
    k_fold_auc_vals = Parallel(n_jobs=40)(delayed(SVC_KFold)(X,y_class,k_fold) for _ in range(num_iterations))

    # Plotting
    plt.figure(figsize=(10,8))
    plt.hist(auc_vals, bins = 50, label = 'MC')
    plt.hist(k_fold_auc_vals, bins = 50, label = r'{:.0f}-Fold Validation'.format(k_fold))
    plt.legend()
    title = r'%d MC Iterations AUC: $\mu$ = %.2f, $\sigma$ = %.2f, $\mu_{%d}$ = %.2f, $\sigma_{%d}$= %.2f' % (num_iterations, np.mean(auc_vals), np.std(auc_vals), k_fold, np.mean(k_fold_auc_vals), k_fold, np.std(k_fold_auc_vals))
    plt.title(title)
    plt.savefig(path_to_save)
    plt.close()

# KNN

def KNN(X,y, print_final_score):

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y)

    # Define the XGBoost model
    model = KNeighborsClassifier()

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the testing set
    if len(np.unique(y)) > 2:
        y_pred = model.predict_proba(X_test)
    else:
        y_pred = model.predict(X_test)

    # Evaluate the model
    metric = roc_auc_score(y_test, y_pred, multi_class='ovr')
    if print_final_score:
        print("AUC Score:", np.round(metric, 3))
    else:
        return metric
    
# Running Statistical Analysis on the Outcome

## K-Fold function
def KNN_KFold(X, y, k_fold):

    # Normalizing the data
    ## Initialize the StandardScaler
    scaler = StandardScaler()

    ## Fit and transform the training data
    X = scaler.fit_transform(X)

    # Define the XGBoost model
    clf = KNeighborsClassifier()

    if len(np.unique(y)) >2:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold, method='predict_proba')

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv, multi_class='ovr')

    else:
        # Get predicted probabilities for each fold using cross_val_predict
        y_probs_cv = cross_val_predict(clf, X, y, cv=k_fold)

        # Calculate the AUC using the true labels and predicted probabilities (y_probs_cv)
        auc_score_cv = roc_auc_score(y, y_probs_cv)

    return auc_score_cv

## Monte Carlo Function
def run_mc_and_kfold_mc_knn(df, path_to_save):

    # MC
    ## Data
    X, y_class = prep_data(df)
    ## Running the parallel function
    num_iterations = 10000
    auc_vals = Parallel(n_jobs=40)(delayed(KNN)(X,y_class, False) for _ in range(num_iterations))

    # K-Fold Validation
    ## Running the function
    k_fold = 10
    k_fold_auc_vals = Parallel(n_jobs=40)(delayed(KNN_KFold)(X,y_class,k_fold) for _ in range(num_iterations))

    # Plotting
    plt.figure(figsize=(10,8))
    plt.hist(auc_vals, bins = 50, label = 'MC')
    plt.hist(k_fold_auc_vals, bins = 50, label = r'{:.0f}-Fold Validation'.format(k_fold))
    plt.legend()
    title = r'%d MC Iterations AUC: $\mu$ = %.2f, $\sigma$ = %.2f, $\mu_{%d}$ = %.2f, $\sigma_{%d}$= %.2f' % (num_iterations, np.mean(auc_vals), np.std(auc_vals), k_fold, np.mean(k_fold_auc_vals), k_fold, np.std(k_fold_auc_vals))
    plt.title(title)
    plt.savefig(path_to_save)
    plt.close()

if __name__ == "__main__":

    for i in range(0,5):
        num_agreement = i+1
        print(f'Agreement {num_agreement}')
        qc_df_paths = ['/projects/Dysis_Timeseries/csvs_dictionaries/quality_controlled_1.pkl', '/projects/Dysis_Timeseries/csvs_dictionaries/quality_controlled_2.pkl',
                       '/projects/Dysis_Timeseries/csvs_dictionaries/quality_controlled_3.pkl', '/projects/Dysis_Timeseries/csvs_dictionaries/quality_controlled_4.pkl',
                       '/projects/Dysis_Timeseries/csvs_dictionaries/quality_controlled_5.pkl']
        
        # Loading in the data
        qc_df = load_pickle(qc_df_paths[i])
        qc_image_feat_df = create_image_level_features(qc_df)

        # Monte Carlo
        ## Decision Tree
        print('Decision Tree')
        path_to_save = '/projects/Dysis_Timeseries/Timeseries_Outputs/Models/Two_Class_10C_Decision_Tree' + str(num_agreement) + '.png'
        run_mc_and_kfold_mc_decision_tree(qc_image_feat_df, path_to_save)

        ## Random Forest
        print('Random Forest')
        path_to_save = '/projects/Dysis_Timeseries/Timeseries_Outputs/Models/Two_Class_10C_Random_Forest_' + str(num_agreement) + '.png'
        run_mc_and_kfold_mc_randomforest(qc_image_feat_df, path_to_save)

        ## XGBoost
        print('XGBoost')
        path_to_save = '/projects/Dysis_Timeseries/Timeseries_Outputs/Models/Two_Class_10C_XGBoost_' + str(num_agreement) + '.png'
        run_mc_and_kfold_mc_xgboost(qc_image_feat_df, path_to_save)

        ## Logistic Regression
        print('Logisitc Regression')
        path_to_save = '/projects/Dysis_Timeseries/Timeseries_Outputs/Models/Two_Class_10C_Logistic_Regression_' + str(num_agreement) + '.png'
        run_mc_and_kfold_mc_lr(qc_image_feat_df, path_to_save)

        ## Support Vector Classifier
        print('Support Vector Classifier')
        path_to_save = '/projects/Dysis_Timeseries/Timeseries_Outputs/Models/Two_Class_10C_Support_Vector_Classifier_' + str(num_agreement) + '.png'
        run_mc_and_kfold_mc_svc(qc_image_feat_df, path_to_save)

        ## K Nearest Neighbors
        print('K Nearest Neighbors')
        path_to_save = '/projects/Dysis_Timeseries/Timeseries_Outputs/Models/Two_Class_K_12C_Nearest_Neighbors_' + str(num_agreement) + '.png'
        run_mc_and_kfold_mc_knn(qc_image_feat_df, path_to_save)