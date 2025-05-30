# add here metrics to be gathered and saved into wandb as well

def return_1():
    return 1

def get_metrics_dict():
    dict = {}
    dict['hey'] = return_1()
    return dict