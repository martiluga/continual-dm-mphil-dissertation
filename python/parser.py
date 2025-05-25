# import packages
import pandas as  pd
import argparse

# defining functions to work with
def parse_args():
    parser = argparse.ArgumentParser(description="Parse input file to a workable file format")
    parser.add_argument("input_file", type=str, help="Path to input data file")
    parser.add_argument("--sep", required=True, type=str, help="Type of separator used in the file")
    return parser.parse_args()


# main script function
if __name__ == "__main__":
    args = parse_args()
    df = pd.read_csv(args.input_file, header=None, sep=args.sep, engine="python")
    print (df.head)