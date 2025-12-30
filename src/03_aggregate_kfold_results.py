"""
COLPOSCOPY TIME SERIES: Aggregate K-Fold Results
=================================================

WHAT THIS DOES:
---------------
Averages AUC scores across all 5 folds to identify the best feature combination
for final model training.

PROCESS:
1. Load all 5 K-fold result CSVs
2. For each feature combination, average AUC across folds
3. Compute mean class-wise AUC and overall AUC
4. Identify best-performing feature set
5. Save aggregated results

WHY THIS MATTERS:
-----------------
Averaging across folds gives a robust estimate of model performance and
reduces the risk of selecting features that only work well on one split.

OUTPUTS:
--------
- averaged_results.csv: Mean AUC for each feature combination
- Best feature combination highlighted (highest overall AUC)

USAGE:
------
python 03_aggregate_kfold_results.py
"""

#########
# Imports
#########

import pandas as pd
import numpy as np
import os
import sys


####################
# Running everything
####################

if __name__== '__main__':

    # Directory with the kfold csvs
    directory_with_k_fold = '/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Three_Class_5Fold'
    csvs_in_directory = [os.path.join(directory_with_k_fold, item) for item in os.listdir(directory_with_k_fold) if item.endswith('.csv')]

    # Getting all out csvs
    dataframes = []
    for csv in csvs_in_directory:
        dataframes.append(pd.read_csv(csv))

    # Initialize an empty DataFrame to store the final results
    # final_df = pd.DataFrame(columns=['Num Clusters', 'Features', 'Class_0_AUC', 'Class_1_AUC', 'Class_2_AUC', 'Class_3_AUC', 'Overall'])
    num_classes = len(eval(dataframes[0].iloc[0]['AUC_per_Class']))
    column_names = ['Num Clusters', 'Features'] + [f'Class_{i}_AUC' for i in range(num_classes-1)] + ['Overall']
    final_df = pd.DataFrame(columns=column_names)
    print(final_df)

    # Iterate over each row of the DataFrames and compute average metrics
    for index, row in dataframes[0].iterrows():
        num_clusters = row['Num Clusters']
        metric = row['Features']
        auc_values = np.array(eval(row['AUC_per_Class'])).astype(float)

        for df in dataframes[1:]:
            proper_row = df.iloc[index]
            auc_valuez = np.array(eval(proper_row["AUC_per_Class"])).astype(float)
            auc_values += auc_valuez  # Add AUC values element-wise

        auc_values = auc_values/len(dataframes)

        # Append the row with the average AUC values to the final DataFrame
        final_df = final_df.append({'Num Clusters': num_clusters, 'Features': metric, 
                                    'Class_0_AUC': auc_values[0],
                                    'Class_1_AUC': auc_values[1],
                                    'Class_2_AUC': auc_values[2],
                                    # 'Class_3_AUC': auc_values[3],
                                    'Overall': auc_values[-1]}, 
                                ignore_index=True)

    # Convert the "Overall" column to numeric
    final_df['Overall'] = final_df['Overall'].astype(float)

    # Find the row with the largest overall AUC
    best_row = final_df.loc[final_df['Overall'].idxmax()]

    # Append the row with the largest overall AUC to the DataFrame
    final_df = final_df.append(best_row, ignore_index=True)

    # Optionally, you can sort the DataFrame by the "Overall" column to keep the rows in descending order of overall AUC
    final_df = final_df.sort_values(by='Overall', ascending=False)

    # Optionally, you can reset the index of the DataFrame
    final_df.reset_index(drop=True, inplace=True)

    # Saving
    final_df.to_csv('/sddata/projects/Dysis_Timeseries/Timeseries_Modeling/Three_Class_5Fold/averaged_results.csv', index=False)
