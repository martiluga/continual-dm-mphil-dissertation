# importing necessary modules
import argparse
import pandas as pd
import numpy as np
import os
from .data_parser import get_clean_df, combine_dfs
import math

# defining metrics
def round_to_precision(val, float_prec=4):
    val = float(round(val, float_prec))
    return val

# get floor position of median
def get_median_floor_position(series):
    n = len(series)
    position = 0.5 * (n - 1)
    floor_pos = math.floor(position)
    return floor_pos

# compute a metric and return its location
def compute_metric(series, metric_type, float_prec=4):
    values = series.to_numpy()
    if metric_type == 'mean':
        val = round_to_precision(values.mean(), float_prec)
        loc = None
    elif metric_type == 'std':
        val = round_to_precision(values.std(), float_prec)
        loc = None
    elif metric_type == 'median':
        val = round_to_precision(np.median(values), float_prec)
        loc = get_median_floor_position(series)
    elif metric_type == 'min':
        val = round_to_precision(values.min(), float_prec)
        loc = series.idxmin()
    elif metric_type == 'max':
        val = round_to_precision(values.max(), float_prec)
        loc = series.idxmax()
    elif metric_type == 'start':
        val = round_to_precision(values[0], float_prec)
        loc = series.index[0]
    elif metric_type == 'end':
        val = round_to_precision(values[-1], float_prec)
        loc = series.index[-1]
    else:
        raise ValueError(f"Unknown metric type: {metric_type}")
    return {'value': val, 'loc': loc}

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

# get first and last accuracy for each context
def get_segment_boundaries(df):
    ctxs = df['ctxs'].to_numpy()
    change_points = np.where(np.diff(ctxs) != 0)[0] + 1
    segment_starts = np.insert(change_points, 0, 0)
    segment_ends = np.append(change_points - 1, len(ctxs) - 1)

    segments = {}
    for i, (start, end) in enumerate(zip(segment_starts, segment_ends)):
        value = int(ctxs[start])
        segments[i] = {'ctx': value, 'start': int(start), 'end': int(end)}
    return segments

# given a dataframe and fields of start and end acc, access column and retrieve metrics for segment
def summary_metrics(df, start, end, metric_types: list, metric_cols: list):
    result = {}

    for metric in metric_cols:
        metric_segment = df[metric].iloc[start:end+1]
        if metric_segment.empty:
            result[metric] = {}
            continue

        result[metric] = {}
        for metric_type in metric_types:
            result[metric][metric_type] = compute_metric(metric_segment, metric_type)

    return result

# get metrics for simulation
def get_metrics_results(results_path: str, metric_types:list, metric_cols: list):
    files = os.listdir(results_path)

    if 'acc' in files and 'ctxs' in files:
        combine_cols = metric_cols + ['ctxs']
        df = combine_dfs(results_path, combine_cols, sep='\t')
        start = df.index[0]
        end = df.index[-1]
        # by default, we will compute all metric types
        metrics_output = {
            'global': summary_metrics(df, start, end, metric_cols=metric_cols, metric_types=metric_types)
        }
        segments = get_segment_boundaries(df)
        for key, segment in segments.items():
            start = segment['start']
            end = segment['end']
            segment['metrics'] = summary_metrics(df, start, end, metric_cols=metric_cols, metric_types=metric_types)

        # include segments
        metrics_output['segments'] = segments
        print(metrics_output)
        return metrics_output
    else:
        print(f"Missing 'acc' or 'ctxs' files in the folder: {results_path}")
        print("Could not compute simulation metrics.")
        return None
    
# save metrics in csv
# TODO: Save more cleanly so there is mean, ... for each metric
def save_metrics(metrics_dict, folder, output_name = 'metrics.csv'):
    df = pd.DataFrame(metrics_dict)
    df.to_csv(folder+'/'+output_name)

# getting input folder
def parse_metrics_args():
    #TODO: later on, add checks for these arguments
    parser = argparse.ArgumentParser(description="Parse command arguments")
    parser.add_argument("--d", required=True, type=str, help="Path to results folder -- should be`_results` followed by name.")
    parser.add_argument("--metric_types", nargs='+', default=['mean', 'median', 'std', 'min', 'max', 'start', 'end'], type=str, help="Metric types to compute.")
    parser.add_argument("--metric_cols", nargs='+', default=['acc', 'ema_acc', 'first_grad_acc', 'second_grad_acc'], type=str, help="Metric columns to consider.")
    parser.add_argument("--save_metrics", required=False, type=bool, default=True, help="Whether to save in a .csv file all the metrics computed.")
    return parser.parse_args()

if __name__ == "__main__":
    metrics_args = parse_metrics_args()
    results_folder = os.path.basename(metrics_args.d)
    results_path = os.path.join(os.getcwd(), results_folder)
    metrics = get_metrics_results(results_path=results_path, metric_types=metrics_args.metric_types, metric_cols=metrics_args.metric_cols)
    if metrics_args.save_metrics:
        save_metrics(metrics, results_folder)