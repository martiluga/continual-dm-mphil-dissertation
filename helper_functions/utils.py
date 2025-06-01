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

# defining functions
def get_parent_dir():
    # assumes this file is inside a folder within the project
    project_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
    sys.path.append(project_dir)

# function that creates a new folder and deletes if it existed
def make_folder(folder_name: str):
    folder_path = os.path.join(os.getcwd(), folder_name)
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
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
    line = line.replace('(', '').replace(')', '').strip().split()
    return line