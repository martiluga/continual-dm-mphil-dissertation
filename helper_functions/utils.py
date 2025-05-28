# code that performs hyperparameter tuning
# idea is to call the command line so that it runs train.ml on several parameters
# setup some json function that contains current set of parameters
# perhaps i can connect it to wandb project ?

# importing necessary modules
import subprocess
import argparse
import os
import shutil
import sys
from typing import Union
from argparse import Namespace
import json
import wandb


# defining functions
def get_parent_dir():
    # assumes this file is inside a folder within the project
    project_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
    sys.path.append(project_dir)

# build dune command with arguments provided as input
def build_dune_args_cmd(args: Union[Namespace, dict]):
    add_args = []
    # so we can also add dictionaries here
    if not isinstance(args, dict):
        args = vars(args)
    for arg_name, arg_val in args.items():
        if arg_val is not None:
            add_args.append(f'-{arg_name}')
            add_args.append(str(arg_val))
    return add_args

# run the specified dune project
def run_dune_project(args: Union[Namespace, dict], project='src/train.exe'):
    project_dir = get_parent_dir()
    try:
        subprocess.run(['dune', 'build'], check=True, cwd=project_dir)
        dune_cmd = ['dune', 'exec', project, '--']
        add_args = build_dune_args_cmd(args)
        dune_cmd.extend(add_args)
        print('dune cmd:', dune_cmd)
        subprocess.run(dune_cmd, check=True, cwd=project_dir, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"Command failed: {e}")

# parse arguments
def parse_duneproj_args():
    # TODO: Add checks for these arguments later
    parser = argparse.ArgumentParser(description="Parse command arguments")
    parser.add_argument("--d", required=True, type=str, help="Path to results folder -- should be`_results` followed by name.")
    parser.add_argument("--batch_size", required=False, type=int, help="Batch size -- defaults to 256 otherwise.")
    parser.add_argument("--dim", required=False, type=int, help="Number of hidden dimensions.")
    parser.add_argument("--t_max", required=False, type=int, help="Maximum timestep.")
    parser.add_argument("--stickiness", required=False, type=float, help="Stickiness of each context -- should be between 0 and 1.")
    parser.add_argument("--stay_at_least", required=False, type=int, help="Minimum number of timesteps to keep a context.")
    parser.add_argument("--reg", required=False, type=float, help="Regularization term; should be between 0 and 1.")
    parser.add_argument("--n_ctxs", required=False, type=int, help="Number of contexts trained on.")
    parser.add_argument("--seed", required=False, type=int, help="Seed used for initialization of random modules.")
    parser.add_argument("--version", required=False, type=str, help="Should be `cued` or `uncued` version of the task.")
    parser.add_argument("--lr_sofo", required=False, type=float, help="This will be the value of the learning rate for the SOFO configuration.")
    parser.add_argument("--max_iter", required=False, type=int, help="Maximum number of training iterations.")
    return parser.parse_args()

# function that creates a new folder and deletes if it existed
def make_folder(folder_name: str):
    folder_path = os.path.join(os.getcwd(), folder_name)
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path)
    print('Created results folder:', folder_path)
    return folder_path

def save_to_json(args, folder_path: str):
    json_path = os.path.join(folder_path, "input_params.json")
    if isinstance(args, Namespace):
        args = vars(args)
    with open(json_path, 'w') as f:
        json.dump(args, f, indent=2)
    print(f"Saved parameters to {json_path}")

# defines wandb run and saves params file as config
def use_wandb(args, folder_path):
    run = wandb.init(
        project="continual-dm",
        config=vars(args),
        name=os.path.basename(folder_path),
        dir=folder_path
    )
    return run

# TODO: dynamically load metrics to wandb - not configured yet
def wandb_log_metrics(run, results_folder):
    metrics_path = os.path.join(results_folder, "info")
    with open(metrics_path) as f:
        for line in f:
            k, loss, acc, skipped = line.strip().split()
            run.log({
                "loss": float(loss),
                "acc": float(acc),
                "skipped": int(skipped)
            }, step=int(k))

# artifacts are loaded after the entire process is ran
# TODO: make these load dynamically too
def wandb_log_artifacts(run, results_folder):
    art = wandb.Artifact(
        name=os.path.basename(results_folder),
        type="ocaml-results",
        description="All OCaml outputs: checkpoints, diagnostics, logs."
    )
    art.add_dir(results_folder)
    run.log_artifact(art)
    run.finish()

# main script function
if __name__ == "__main__":
    dune_args = parse_duneproj_args()
    results_folder = dune_args.d
    folder_path = make_folder(results_folder)
    save_to_json(dune_args, folder_path)
    
    # log run into wandb
    run = use_wandb(dune_args, folder_path)
    run_dune_project(dune_args)
    wandb_log_artifacts(run, folder_path)