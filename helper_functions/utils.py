# code that performs hyperparameter tuning
# idea is to call the command line so that it runs train.ml on several parameters
# setup some json function that contains current set of parameters

# importing necessary modules
import os
import shutil
import sys
from typing import Union
from argparse import Namespace
import json
import datetime
import uuid
import pandas as pd

# defining functions
def get_parent_dir():
    # assumes this file is inside a folder within the project
    project_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
    sys.path.append(project_dir)

# return losses
def return_losses(df_info):
    arr_losses = df_info.to_numpy()[:, 1]
    return arr_losses


# return losses
def return_accs(df_info):
    arr_losses = df_info.to_numpy()[:, 2]
    return arr_losses

# function that creates a new folder and deletes if it existed
def make_folder(folder_name: str):
    folder_path = os.path.join(os.getcwd(), folder_name)
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path)
    return folder_path

# function that creates a new folder and deletes if it existed
def make_folder_existing(folder_name: str):
    folder_path = os.path.join(os.getcwd(), folder_name)
    if os.path.exists(folder_path):
        return folder_path
    else:
        os.makedirs(folder_path)
    return folder_path

# unique id folder
def make_folder_unique(base_folder: str):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex[:6]
    folder = f"{base_folder}_{timestamp}_{unique_id}"
    folder_path = make_folder(folder)
    return folder_path

# save parameters to json
def save_to_json(args, folder_path: str):
    json_path = os.path.join(folder_path, "input_params.json")
    if isinstance(args, Namespace):
        args = vars(args)
    with open(json_path, 'w') as f:
        json.dump(args, f, indent=2)
    print(f"Saved parameters to {json_path}")

# remove unwanted things for printing
def clean_line(line):
    line = line.replace('(', ' ').replace(')', ' ').strip().split()
    return line

# given two dataframes, add new columns to existing
def add_new_cols(df_prev, df_new):
    prev_columns = list(df_prev.columns)
    new_only_cols = [col for col in df_new.columns if col not in prev_columns]
    final_columns = prev_columns + new_only_cols

    for col in final_columns:
        if col not in df_prev.columns:
            df_prev[col] = pd.NA
        if col not in df_new.columns:
            df_new[col] = pd.NA

    df_prev = df_prev[final_columns]
    df_new = df_new[final_columns]

    return pd.concat([df_prev, df_new], ignore_index=True)

# load json to existing excel
def load_json_to_df(excel_path: str, json_path: str, save_to_excel = True):
    with open(json_path, 'r', encoding='utf-8', errors='replace') as jf:
        data = json.load(jf)

    if isinstance(data, dict):
        records = [data]
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError("JSON file must contain an object or a list of objects")

    df_new = pd.DataFrame(records)
    df_prev= pd.read_excel(excel_path, engine='openpyxl')
    df = add_new_cols(df_prev, df_new)

    if save_to_excel:
        df.to_excel(excel_path, index=False, engine='openpyxl')
    return df