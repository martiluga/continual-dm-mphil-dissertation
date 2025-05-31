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
from custom_metrics import get_metrics_train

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
def run_dune_project(args: Union[Namespace, dict], results_path: str, run=None, project='src/train.exe'):
    project_dir = get_parent_dir()
    try:
        subprocess.run(['dune', 'build'], check=True, cwd=project_dir)
        dune_cmd = ['dune', 'exec', project, '--']
        add_args = build_dune_args_cmd(args)
        dune_cmd.extend(add_args)
        print('dune cmd:', dune_cmd)
        with subprocess.Popen(dune_cmd,
            cwd=project_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        ) as proc:
            for line in proc.stdout:
                # print to command window
                print(line, end='')
                # every time a new loss is computed, complementary files are saved
                if run is not None:
                    # TODO: Add this as summary metrics or sth perhaps later
                    #run.log({"ocaml_output": line.strip()})
                    wandb_log_train_metrics(run, line)
                    #TODO: Change later on if I want to log all metrics
                    wandb_log_custom_metrics(run, results_path)
            proc.wait()
    except subprocess.CalledProcessError as e:
        print(f"Command failed: {e}")

# function that creates a new folder and deletes if it existed
def make_folder(folder_name: str):
    folder_path = os.path.join(os.getcwd(), folder_name)
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    os.makedirs(folder_path)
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
    # TODO: Change so other metrics can be logged every k%log_every for instance
    run.define_metric('*', step_metric='k')
    return run

# remove unwanted things for printing
def clean_line(line):
    line = line.replace('(', '').replace(')', '').strip().split()
    return line

# dynamically load metrics to wandb - not configured yet
def wandb_log_train_metrics(run, line):
    try:
        if 'loss' in line:
            new_line = clean_line(line)
            k, loss, acc = [new_line[1], new_line[3], new_line[5]]
            run.log({
                "k": int(k),
                "loss": float(loss),
                "acc": float(acc),
            })
        if 'skipped' in line:
            new_line = clean_line(line)
            skipped = new_line[1]
            run.log({
                "skipped": int(skipped)
            })        
        return True
    except (ValueError, IndexError):
        print('Error happened in wandb_log_metrics.')
        # If line doesn't contain metrics, log it as output
        run.log({"ocaml_output": line.strip()})
    return False

# artifacts are loaded after the entire process is ran
def wandb_log_artifacts(run, results_folder):
    art = wandb.Artifact(
        name=os.path.basename(results_folder),
        type="ocaml-results",
        description="All OCaml outputs: checkpoints, diagnostics, logs."
    )
    art.add_dir(results_folder)
    run.log_artifact(art)

# get custom metrics from folder
#TODO: log metrics only every x iteration
def wandb_log_custom_metrics(run, results_path: str, metrics_list=['mean']):
        metrics_dict = get_metrics_train(results_path, metric_types=metrics_list)
        # if metrics dictionary is not empty
        if metrics_dict:
            flat_metrics = {}
            for ctx, metrics in metrics_dict.items():
                for key, val in metrics.items():
                    flat_metrics[f"{ctx}.{key}"] = val
            run.log(flat_metrics)

# parse arguments
def parse_duneproj_args():
    # TODO: Add checks for these arguments later
    parser = argparse.ArgumentParser(description="Parse command arguments")
    parser.add_argument("--d", required=True, type=str, help="Path to results folder -- should be`_results` followed by name.")
    parser.add_argument("--batch_size", default=256, required=False, type=int, help="Batch size -- defaults to 256 otherwise.")
    parser.add_argument("--dim", default=64, required=False, type=int, help="Number of hidden dimensions.")
    parser.add_argument("--t_max", default=400, required=False, type=int, help="Maximum timestep.")
    parser.add_argument("--stickiness", default=0.92, required=False, type=float, help="Stickiness of each context -- should be between 0 and 1.")
    parser.add_argument("--stay_at_least", default=20, required=False, type=int, help="Minimum number of timesteps to keep a context.")
    parser.add_argument("--reg", default=0.001, required=False, type=float, help="Regularization term; should be between 0 and 1.")
    parser.add_argument("--n_ctxs", default=2, required=False, type=int, help="Number of contexts trained on.")
    parser.add_argument("--seed", default=42, required=False, type=int, help="Seed used for initialization of random modules.")
    parser.add_argument("--version", default='uncued', required=False, type=str, help="Should be `cued` or `uncued` version of the task.")
    parser.add_argument("--lr_sofo", default = 0.0001, required=False, type=float, help="This will be the value of the learning rate for the SOFO configuration.")
    parser.add_argument("--max_iter", default = 1000, required=False, type=int, help="Maximum number of training iterations.")
    parser.add_argument("--log_every", default = 10, required=False, type=int, help="Number of iterations to log acc, ctxs and.")
    return parser.parse_args()

# main script function
if __name__ == "__main__":
    dune_args = parse_duneproj_args()
    results_folder = dune_args.d
    folder_path = make_folder(results_folder)
    save_to_json(dune_args, folder_path)
    
    # log run into wandb
    run = use_wandb(dune_args, folder_path)
    try:
        run_dune_project(dune_args, run=run, results_path=folder_path)
    except KeyboardInterrupt:
        print("Run interrupted by user (Ctrl+C).")
    finally:
        # save data
        wandb_log_artifacts(run, folder_path)
        #wandb_log_custom_metrics(run, folder_path)
        # finish run
        run.finish()