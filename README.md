# Declaration of Resources
This repository was initially created by Professor Guillaume Hennequin -- this code represents an extended version with all parameter setups required to run simulations and training setups specified in the dissertation. This code also connects different runs to wandb projects by running using python. The code also includes notebooks that contain experiments and all the plotting functions used for the MPhil dissertation. 

Code. Part of the code for this thesis was written in Python using libraries including Numpy \citep{harris2020array}, scikit-learn \citep{scikit-learn} and pandas \citep{mckinney2010data}.  The remaining part of the code was written in OCaml \citep{leroy3ocaml} starting from the existing repository initially developed by Guillaume Hennequin at \url{https://github.com/hennequin-lab/continual-dm.git}, utilizing the Second Order Forward Mode Optimizer (SOFO) from \citet{yu2024second}, publicly available at \url{https://github.com/hennequin-lab/SOFO.git}, and libraries including Owl \citep{wang2018owlgeneralpurposenumericallibrary}, OCaml-Torch available at \url{https://github.com/LaurentMazare/ocaml-torch.git} and Base, a standard OCaml library developed by Jane Street, available at \url{https://github.com/janestreet/base.git}.

Conceptualisation. This work builds upon the work of Guillaume Hennequin, who started the repository in which SOFO was employed for a continual learning task setup. Helpful discussions with Professor Yashar Ahmadian helped me refine some ideas and reach some of the conclusions presented in this work.

# Some instructions for running
### Compilation / execution so it connects to wandb project (add "--" flags as needed")

```sh
python -m helper_functions.run --run_flag=train --lr_sofo=0.00001 --loss_flag=logits --task_flag=recovery --plastic_dim=2 --reg=0.001 --no-wandb --t_max=300 --run_flag=sim --d=_results_4aug/_results_20250802_122826_2553e5 --task_flag=unstructured --t_max=1800 --stay_at_least=1800

```


