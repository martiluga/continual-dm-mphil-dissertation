# import packages
import pandas as  pd
import argparse
import numpy as np
import os

# defining functions to work with
# get a clean dataframe from the original output ocaml files
def get_clean_df(input_file, sep):
    df = pd.read_csv(input_file, header=None, sep=sep, engine="python")
    # only if it contains extra tab
    if len(df.columns) > 1:
        df = df.iloc[:, :-1]
    return df

# get angles between two coordinates in a dataframe with x, y
def get_angles(df, batch_size=256):
    x, y = get_2d_coords(df, batch_size)
    angles = np.arctan2(y, x)
    angles = angles.reshape(-1, batch_size)
    return angles

# function that gets x y coordinates of movement dataframe
def get_2d_coords(movement_df, batch_size=256, batch_idx=None):
    data = movement_df.to_numpy()
    reshaped = data.reshape(-1, batch_size, 2)
    x = reshaped[:, :, 0]
    y = reshaped[:, :, 1]

    # only if having to select batch
    if batch_idx is not None:
        x = x[:, batch_idx]
        y = y[:, batch_idx]
    return x, y

# given a series, add exponential moving average to the dataset
# TODO: figure out what best ema is!
def compute_ema(target_values, span = 30):
    ema = pd.Series(target_values).ewm(span=span, adjust=False).mean().to_numpy()
    return ema

# returns a numpy array with first gradient
def compute_first_grad(target_values):
    first_grad = np.gradient(target_values)
    return first_grad

# compute second derivative
def compute_second_grad(target_values):
    second_grad = np.gradient(compute_first_grad(target_values))
    return second_grad

# given a type of computation, transform target values into desired array
# TODO: make this cleaner so ema is computed before maybe
def get_computation(target_values, computation_type):
    if computation_type=='ema':
        arr = compute_ema(target_values)
    elif computation_type == 'first_grad':
        arr = compute_first_grad(compute_ema(target_values))
    elif computation_type == 'second_grad':
        arr = compute_second_grad (compute_ema(target_values))
    else:
        raise ValueError (f"Unknown computation type: {computation_type}")
    return arr

# save dataframe
def save_df(df, input_folder, col_name:str):
    filename_save = input_folder+'/'+col_name
    df.to_csv(filename_save, index=False, header=None)
    print('saved df as', filename_save)

# convert pandas series into dataframe
def array_to_pd(arr):
    df = pd.DataFrame(arr)
    return df

# combine datasets
def combine_dfs(input_folder, col_headers, sep):
    df_list = []
    files = os.listdir(input_folder)
    for col in col_headers:
        if col not in files:
            raise ValueError (f'Error ! Could find {col} within existing filenames of folder {input_folder}.')
        df = get_clean_df(input_folder+'/'+col, sep=sep)
        df.columns = [col]
        df_list.append(df)
    df_all = pd.concat(df_list, axis=1)
    return df_all

# TODO: might be beneficial to get the first and second grad comps from EMA !
# given a dataframe with column names, it returns novel metrics on the column name specified
def save_novel_computations(df, col_name, computations, folder):
    for computation_type in computations:
        arr = get_computation(df[col_name], computation_type)
        new_df = array_to_pd(arr)
        # delete first element because it is parsed to 0
        #new_df = new_df.iloc[:, :]
        print(new_df.iloc[0,:])
        save_df(new_df, folder, computation_type+'_acc')
    return

# argument parser
def parse_data_args():
    parser = argparse.ArgumentParser(description="Parse input file to a workable file format")
    parser.add_argument('--d', type=str, help="Path to input folder")
    parser.add_argument("--input_file", required=False, type=str, help="Path to input data file")
    parser.add_argument("--sep", required=False, default='\t', type=str, help="Type of separator used in the file")
    parser.add_argument("--col_names", nargs='+', default=['acc'], help="Specify column name of dataframe on which to perform computations.")
    parser.add_argument("--add_computations", nargs='+', default=['ema', 'first_grad', 'second_grad'], help="Specify type of computation to be added to the data.")
    return parser.parse_args()

# main script function
if __name__ == "__main__":
    args = parse_data_args()
    df_acc_ctxs = combine_dfs(args.d, col_headers=['acc', 'ctxs'], sep='\t')
    #df = get_clean_df(args.d+'/'+'ema_acc', sep='\t')
    #print(len(df.columns))
    for col_name in args.col_names:
        print(col_name)
        # TODO: Change this so perhaps first and second grad computations are from EMA !
        save_novel_computations(df_acc_ctxs, col_name, args.add_computations, folder=args.d)
    #print (df_all.head)