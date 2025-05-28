# import packages
import pandas as  pd
import argparse

# defining functions to work with
def parse_data_args():
    parser = argparse.ArgumentParser(description="Parse input file to a workable file format")
    parser.add_argument("input_file", type=str, help="Path to input data file")
    parser.add_argument("--sep", required=True, type=str, help="Type of separator used in the file")
    return parser.parse_args()

def get_clean_df(input_file, sep):
    df = pd.read_csv(input_file, header=None, sep=sep, engine="python")
    # all files contain an extra final tab -- delete
    df = df.iloc[:, :-1]
    return df

# main script function
if __name__ == "__main__":
    args = parse_data_args()
    df = get_clean_df(args.input_file, sep=args.sep)
    print (df.head)