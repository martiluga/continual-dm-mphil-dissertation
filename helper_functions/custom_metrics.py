# importing necessary modules
import argparse
import pandas as pd
import numpy as np
import os
from data_parser import get_clean_df


# defining metrics functions
def mean_df(df, float_prec = 4):
    mean_val = float(round(df.to_numpy().mean(), float_prec))
    return mean_val

# from a results folder, get metrics from relevant files
def get_files_dict(results_path: str):
    files_dict = {}
    for fn in os.listdir(results_path):
        path = os.path.join(results_path, fn)
        # to avoid reading filenames that are not files
        if not os.path.isfile(path) or fn.startswith('.'):
            continue
        if 'bin' in fn:
            continue
        files_dict[fn] = get_clean_df(path, sep='\t')
    return files_dict

# given a dictionary with files, build contexts
def build_context_metrics(ctxs_df):
    contexts = ['all']
    unique_ctxs = np.unique(ctxs_df).tolist()
    contexts.extend(unique_ctxs)
    print('Unique ctxs:', contexts)
    metrics = {str(ctx): {} for ctx in contexts}
    return metrics

# getting a dictionary with all metrics
def get_metrics_dict(results_path: str):
    files_dict = get_files_dict(results_path)
    files = files_dict.keys()

    if 'acc' in files:
        acc_df = files_dict['acc']

    if 'ctxs' in files:
        ctxs_df = files_dict['ctxs']
        metrics = build_context_metrics(ctxs_df)
    
        for ctx in metrics.keys():
            if ctx != 'all':
                # get positions where context
                filter = np.where(ctxs_df == int(ctx))[0]
                filtered_acc_df = acc_df.iloc[filter]
                metrics[ctx]['mean_acc'] = mean_df(filtered_acc_df)
            else:
                metrics[ctx]['mean_acc'] = mean_df(acc_df)
    return metrics


# getting input folder
def parse_metrics_args():
    #TODO: later on, add checks for these arguments
    parser = argparse.ArgumentParser(description="Parse command arguments")
    parser.add_argument("--d", required=True, type=str, help="Path to results folder -- should be`_results` followed by name.")
    return parser.parse_args()

if "__main__":
    metrics_args = parse_metrics_args()
    results_folder = os.path.basename(metrics_args.d)
    results_path = os.path.join(os.getcwd(), results_folder)
    metrics_dict = get_metrics_dict(results_path=results_path)
    print(metrics_dict)