# import packages
import pandas as  pd
import argparse

# defining functions to work with
def parse_args():
    parser = argparse.ArgumentParser(description="Parse input file to a workable file format")
    parser.add_argument("input_file", required=True, type=str, help="Path to input data file")
    return parser.parse_args()


# main script function
def __name__ == "__main__":
    args = parse_args()
    df = pd.read_csv(args.input_file, header=None)
    print (df.head)