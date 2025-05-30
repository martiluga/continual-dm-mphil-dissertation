# importing necessary modules
import argparse
import pandas as pd
import numpy as np
import os
from data_parser import get_clean_df


# defining metrics functions
def average_acc(acc):
    return 1

# from a results folder, get metrics from relevant files
def get_files_dict(results_path: str, files_dict={}):
    files = os.listdir(results_folder)
    for file in files:
        if 'bin' not in file:
            files_dict[file] = get_clean_df(results_path+file)
    return files_dict

def get_metrics_dict(results_path: str):
    files_dict = get_files_dict(results_path)


# getting input folder
def parse_metrics_args():
    #TODO: later on, add checks for these arguments
    parser = argparse.ArgumentParser(description="Parse command arguments")
    parser.add_argument("--d", required=True, type=str, help="Path to results folder -- should be`_results` followed by name.")

if "__main__":
    metrics_args = parse_metrics_args()
    results_folder = os.path.basename(metrics_args.d)
    results_path = os.path.join(os.getcwd(), results_folder)
    metrics_dict = get_metrics_dict(results_folder=results_path)