# importing necessary modules
import subprocess
import argparse
import os
from typing import Union
from argparse import Namespace
import wandb
import signal
from .custom_metrics import get_metrics_results
from .utils import get_parent_dir, save_to_json, make_folder_unique, clean_line, make_folder
from .auto_plots import generate_plots

# defining functions
# build dune command with arguments provided as input
def build_dune_args_cmd(args: Union[Namespace, dict]):
    add_args = []
    # so we can also add dictionaries here
    if not isinstance(args, dict):
        args = vars(args)
    for arg_name, arg_val in args.items():
        if arg_name == "git_commit":
            continue  # do not pass git commit to the executable
        if arg_val is None:
            continue
        if isinstance(arg_val, bool):
            if arg_val:
                add_args.append(f"-{arg_name}")
                add_args.append("true" if arg_val else "false")
            continue
        add_args.append(f'-{arg_name}')
        add_args.append(str(arg_val))
    return add_args

# run the specified dune project
def run_dune_project(args: Union[Namespace, dict], run=None, project='src/run.exe'):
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
            universal_newlines=True,
            preexec_fn=os.setsid
        ) as proc:
            try:
                for line in proc.stdout:
                    # print to command window
                    print(line, end='')
                    # every time a new loss is computed, complementary files are saved
                    if run is not None:
                        # TODO: Add this as summary metrics or sth perhaps later
                        #run.log({"ocaml_output": line.strip()})
                        wandb_log_train_metrics(run, line)      
            except KeyboardInterrupt:
                # forward to ocaml group so its handler can save weights
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)  
                raise
            finally:          
                proc.wait()
    except subprocess.CalledProcessError as e:
        print(f"Command failed: {e}")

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

# dynamically load metrics to wandb - not configured yet
def wandb_log_train_metrics(run, line):
    new_line = clean_line(line)
    try:
        if 'loss' in line:
            k, loss, acc, bce_loss, skipped = [new_line[1], new_line[3], new_line[5], new_line[7], new_line[9]]
            run.log({
                "k": int(k),
                "loss": float(loss),
                "acc": float(acc),
                "bce_loss": float(bce_loss),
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
def wandb_log_summary_metrics(run, results_path: str, metrics_list = None):
        if metrics_list is None:
            # default metrics to be computed
            metrics_list = ['mean', 'median', 'std', 'min', 'max', 'start', 'end']

        # TODO: now it is only logging acc, but it could incorporate emma too !
        metrics_dict = get_metrics_results(results_path, metric_types=metrics_list, metric_cols=['acc'])
        flat_metrics = {}
        def flatten(d, parent_key=''):
            for k, v in d.items():
                key = f"{parent_key}.{k}" if parent_key else k
                if isinstance(v, dict):
                    flatten(v, key)
                else:
                    flat_metrics[key] = str(v)
        flatten(metrics_dict)
        run.summary.update(flat_metrics)

# get version of git commit
def get_git_commit_sha():
    try:
        return (
            subprocess
            .check_output(['git','rev-parse','HEAD'], cwd=get_parent_dir(), text=True)
            .strip()
        )
    except subprocess.CalledProcessError:
        return "unknown"

# parse arguments
def parse_duneproj_args(remaining_argv):
    parser = argparse.ArgumentParser(description="Parse command arguments")
    # TODO: Add checks for these arguments later
    parser.add_argument("--d", required=False, default='_results', type=str, help="Path to results folder -- should be`_results` followed by name.")
    parser.add_argument("--batch_size", default=256, required=False, type=int, help="Batch size -- defaults to 256 otherwise.")
    parser.add_argument("--dim", default=64, required=False, type=int, help="Number of hidden dimensions.")
    parser.add_argument("--t_max", default=400, required=False, type=int, help="Maximum timestep.")
    parser.add_argument("--stickiness", default=0.92, required=False, type=float, help="Stickiness of each context -- should be between 0 and 1.")
    parser.add_argument("--stay_at_least", default=20, required=False, type=int, help="Minimum number of timesteps to keep a context.")
    parser.add_argument("--reg", default=0.001, required=False, type=float, help="Regularization term; should be between 0 and 1.")
    parser.add_argument("--n_ctxs", default=2, required=False, type=int, help="Number of contexts trained on.")
    parser.add_argument("--seed", default=42, required=False, type=int, help="Seed used for initialization of random modules.")
    parser.add_argument("--version_flag", default='uncued', required=False, type=str, help="Should be `cued` or `uncued` version of the task.")
    parser.add_argument("--lr_sofo", default = 0.0001, required=False, type=float, help="This will be the value of the learning rate for the SOFO configuration.")
    parser.add_argument("--max_iter", default = 1000, required=False, type=int, help="Maximum number of training iterations.")
    parser.add_argument("--log_every", default = 10, required=False, type=int, help="Number of iterations to log acc, ctxs and.")
    parser.add_argument("--in_dim", default=4, required=False, type=int, help="Number of input dimensions -- might change depending on task (cued vs uncued).")
    #parser.add_argument("--simulate", action="store_true", help="If provided, run in simulation mode.")
    parser.add_argument("--reuse", default=None, required=False, type=str, help="Whether or not to use a previous configuration.")
    parser.add_argument("--o", required=False, default=None, type=str, help="Path to simulation results folder -- followed by name.")
    parser.add_argument("--task_flag", required=False, default="unstructured", type=str, help="Type of task to be ran: unstructured, boiling frog, savings or recovery.")
    parser.add_argument("--tev", required=False, default=None, type=int, help="Time of evoked stimulus.")
    parser.add_argument("--tneg", required=False, default=None, type=int, help="Time of negative stimulus.")
    parser.add_argument("--angle_step", required=False, default=None, type=float, help="Angular step to be taken per trial timestep.")
    parser.add_argument("--steps_max", required=False, default=None, type=int, help="Number of steps to be during gradual effect.")
    parser.add_argument("--run_flag", required=False, default="train", type=str, help="Type of run to be done -- either train or sim.")
    parser.add_argument("--boundary_flag", required=False, default="complex", type=str, help="Simple or complex version of boundary type sampling.")
    parser.add_argument("--transition_flag", required=False, default=None, type=str, help="Direct or gradual version of boiling frog.")
    parser.add_argument("--logits_flag", required=False, default="in_out", type=str, help="Whether in_out or only_in boundaries should be considered.")
    parser.add_argument("--feedback_flag", required=False, default='r_one_hot', help="Feedback can be either r, dr, ur, r_one_hot or udr. Default is r.")
    parser.add_argument("--fb_dim", required=False, default=2, help="Feedback dimensions. Default is 1.")
    parser.add_argument("--dr_flag", required=False, default='baseline', help="Type of dr to be computed: options are baseline or expected.")
    parser.add_argument("--non_linearity_flag", required=False, default='tanh', help="Type of non-linearity to be computed: it can be either relu or tanh, with relu as default.")
    parser.add_argument("--n_cycles", type=int, required=False, default=None, help="Number of cycles to repeat savings.")
    parser.add_argument("--add_channel", action="store_true", help="If provided, feed channels to input.")
    parser.add_argument("--no_plastic", dest="no_plastic", action="store_true")
    parser.add_argument("--reinit_weights", dest="reinit_weights", action="store_true", help="Reinitialize weights if this flag is set.")
    parser.add_argument("--rotation_flag", type=str, required=False, default=None, help="Whether rotation in boiling frog is opposite or equivalent to that of output boundaries..")
    parser.add_argument("--loss_flag", type=str, required=False, default="logits_output", help="Type of loss to be computed: default will be logits_output.")
    parser.add_argument("--add_a_offset", dest="add_a_offset", action="store_true", help="Add offset if this flag is set.")
    parser.add_argument("--add_noise", dest="add_noise", action="store_true")
    parser.add_argument("--plastic_dim", type=int, required=False, default=32, help="Plastic dimensions for V2 of RNN.")
    parser.add_argument("--circle_dim", type=int, required=False, default=2, help="Dimensions to sample data from.")
    parser.add_argument("--random_input_weights", dest="random_input_weights", action="store_true", help="random_input_weights if this flag is set.")
    parser.add_argument("--random_rec_weights", dest="random_rec_weights", action="store_true", help="random_rec_weights if this flag is set.")
    parser.add_argument("--random_fb_weights", dest="random_fb_weights", action="store_true", help="random_fb_weights if this flag is set.")
    parser.add_argument("--random_bias", dest="random_bias", action="store_true", help="random_bias if this flag is set.")
    parser.add_argument("--use_fb", dest="use_fb", default=True, action="store_true", help="use_fb if this flag is set.")
    parser.add_argument("--use_stim", dest="use_stim", default=True, action="store_true", help="use_stim if this flag is set.")
    parser.add_argument("--use_rec", dest="use_rec", default=True, action="store_true", help="use_rec if this flag is set.")
    parser.add_argument("--use_bias", dest="use_bias", default=True, action="store_true", help="use_bias if this flag is set.")
    return parser.parse_args(remaining_argv)

# parse arguments that we do not want to add to dune project run
def parse_script_args():
    parser = argparse.ArgumentParser(description="Parse command arguments")
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false", help="Disable logging to W&B.")
    parser.set_defaults(use_wandb=True)
    return parser.parse_known_args()

# run training
def define_training(dune_args):
    results_folder = dune_args.d
    folder_path = make_folder_unique(results_folder)
    # change dune arguments to new folder path
    dune_args.d = folder_path
    dune_args.run_id = os.path.basename(folder_path)
    return folder_path, dune_args

# run simulation
def define_simulation(dune_args):
    results_folder = dune_args.d
    simulation_path = make_folder_unique(base_folder=results_folder+'/_simulation')
    dune_args.o = simulation_path
    dune_args.run_id = os.path.basename(simulation_path)
    return simulation_path, dune_args

# type of run: training or simulation
def run_type(dune_args):
    if dune_args.run_flag == 'sim':
        print('Starting simulation ...')
        folder_path, dune_args = define_simulation(dune_args)
    else:
        print('Started training ...')
        folder_path, dune_args = define_training(dune_args)
    return folder_path, dune_args    
    
# main script function
if __name__ == "__main__":
    (script_args, remaining_argv) = parse_script_args()
    dune_args = parse_duneproj_args(remaining_argv)
    folder_path, dune_args = run_type(dune_args)
    dune_args.git_commit = get_git_commit_sha()
    save_to_json(dune_args, folder_path)

    # log run into wandb
    if script_args.use_wandb:
        run = use_wandb(dune_args, folder_path)
    else:
        run = None
    
    # run project
    try:
        run_dune_project(dune_args, run)
    except KeyboardInterrupt:
        print("Run interrupted by user (Ctrl+C).")
    finally:
        if run is not None:
            # save data
            #wandb_log_artifacts(run, folder_path)
            #wandb_log_summary_metrics(run, folder_path)
            run.finish()