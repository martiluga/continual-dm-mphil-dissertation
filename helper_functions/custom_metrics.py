# importing necessary modules
import argparse
import pandas as pd
import numpy as np
import os
from data_parser import get_clean_df

# defining metrics
def compute_metric(df, metric_type, float_prec=4):
    if metric_type == 'mean':
        val = float(round(df.to_numpy().mean(), float_prec))
    if metric_type == 'std':
        val = float(round(df.to_numpy().std(), float_prec))
    elif metric_type == 'median':
        val = float(round(np.median(df.to_numpy()), float_prec))
    elif metric_type == 'min':
        val = float(round(df.to_numpy().min(), float_prec))
    elif metric_type == 'max':
        val = float(round(df.to_numpy().max(), float_prec))
    return val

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
    # building context-specific metrics
    ctx_metrics = {str(ctx): {} for ctx in contexts}
    return ctx_metrics

# get filtered df by context if needed
def get_filtered_ctx_df(df, ctxs_df, ctx):
    if ctx == 'all':
        ctx_df = df
    else:
        filter = np.where(ctxs_df == int(ctx))[0]
        ctx_df = df.iloc[filter]
    return ctx_df

# getting a dictionary with all metrics
def get_metrics_train(results_path: str, metric_types=['mean'], metric_names=['acc']):
    files_dict = get_files_dict(results_path)
    files = files_dict.keys()

    if 'ctxs' not in files:
        print("Missing 'ctxs' file. Cannot compute metrics.")
        return None

    #  first of all, get ctxs
    ctxs_df = files_dict['ctxs']
    ctx_metrics = build_context_metrics(ctxs_df)

    for metric_name in metric_names:
        if metric_name not in files:
            continue
        df = files_dict[metric_name]

        for ctx in ctx_metrics.keys():
            filtered_df = get_filtered_ctx_df(df, ctxs_df, ctx)

            for metric_type in metric_types:
                key = f'{metric_name}_{metric_type}'
                ctx_metrics[ctx][key] = compute_metric(filtered_df, metric_type)
    return ctx_metrics

# get timestep of context transition
def get_ctx_transition(df, from_ctx, to_ctx):
    ctxs = df['ctxs'].to_numpy()
    transitions = np.where((ctxs[:-1] == from_ctx) & (ctxs[1:] == to_ctx))[0]
    return transitions[0] + 1 if transitions.size > 0 else None

#TODO: adjust all of these metrics so they are better defined
# get R matrix to compute BWT, FWT
def get_R_matrix(df, simulation_type):
    if simulation_type == 'savings':
        R = np.zeros((2, 2))
        from_ctx = df['ctxs'][0]
        to_ctx = abs(1-from_ctx)
        transitionsfrom_to = get_ctx_transition(df, from_ctx, to_ctx)
        # performance of context after first exposure (before introducing perturbation)
        R[0,1] = df['acc'].iloc[transitionsfrom_to-1]
        # performance at end of episode (after perturbation was introduced)
        R[1,1] = df['acc'].iloc[-1]
        print(R)
    else:
        R = None
    return R

def get_backward_transfer(R):
    return None

def get_forward_transfer(R):
    return None

# get metrics for simulation
def get_metrics_simulation(results_path: str, simulation_type='savings'):
    files = os.listdir(results_path)
    if 'acc' and 'ctxs' in files:
        df = combine_dfs(results_path, ['acc', 'ctxs'], '\t')
        R = get_R_matrix(df, simulation_type)
        # TODO: change this completely -- also, I should be getting a dictionary !
        savings = R[0,1]-R[1,1]
        return savings
    else:
        print('Missing acc or ctxs files in the folder '+results_path)
        print('Could not compute simulation metrics.')
        return None

# combine datasets
def combine_dfs(input_folder, col_headers, sep):
    df_list = []
    for col in col_headers:
        df = get_clean_df(input_folder+'/'+col, sep=sep)
        df.columns = [col]
        df_list.append(df)
    df_all = pd.concat(df_list, axis=1)
    return df_all

# getting input folder
def parse_metrics_args():
    #TODO: later on, add checks for these arguments
    parser = argparse.ArgumentParser(description="Parse command arguments")
    parser.add_argument("--d", required=True, type=str, help="Path to results folder -- should be`_results` followed by name.")
    parser.add_argument("--metric_types", nargs='+', default=['mean'], type=str, help="Metric types to compute")
    return parser.parse_args()

if __name__ == "__main__":
    metrics_args = parse_metrics_args()
    results_folder = os.path.basename(metrics_args.d)
    results_path = os.path.join(os.getcwd(), results_folder)
    metrics_train = get_metrics_train(results_path=results_path, metric_types=metrics_args.metric_types)
    metrics_sim = get_metrics_simulation(results_path=results_path, simulation_type='savings')