# MTGCL: Multi-Task Graph Contrastive Learning for Identifying Cancer Driver Genes from Multi-omics Data

MTGCL proposes a novel graph convolutional layer structure, effectively integrating graph structure topology information and node features information, and employs a semi-supervised graph contrastive learning task as a regularizer within a multi-task learning paradigm. 

## Requirements
The project is written in Python 3.7 and all experiments were conducted on the Ubuntu server with an Intel Xeon CPU (2.4GHz, 128G RAM) and an Nvidia RTX 3090 GPU (24G GPU RAM). For the faster training process, training on a GPU is necessary, but a standard computer without GPU also works (consuming much more training time). 
We recommend the hardware configuration as follows:

- CPU RAM >= 16G
- GPU RAM >= 12G

All implementations of MTGCL and the GNN-based baselines were based on PyTorch and PyTorch Geometric. MTGCL requires the following dependencies:

- python == 3.7.1
- numpy == 1.20.2
- pandas == 1.2.5
- scikit-learn == 0.24.2
- scipy == 1.7.0
- pytorch == 1.7.1
- torch-geometric == 1.7.2


## Reproducibility
The scripts of `main.py` can reproduce the comparison results, which can be done by the following commands, taking the CPDB network as an example, the hyperparameters corresponding to each method can be set in the utils script:
``` 
python main.py -cancer "CPDB" -model "MTGCL" -e 1900 -lr 0.001 -dropout 0.5 -dropout_edge 0.5 -pe1 0.1 -pe2 0.3 -pf1 0.1 -pf2 0.5 -t 0.5 -lamuta 0.7 -cv 5 -num 10
```
The parameter "-cancer" can take a range of values including pan-cancer "CPDB", "STRING", "PathNet", and specific-type cancers such as "BRCA", "LIHC", "COAD", "PRAD", "UCEC". The comparison methods and baseline methods can be changed by modifying the parameter "-model", and adjusting the corresponding hyperparameters according to  Supplementary A5. The datasets  are also provided in the "./data/data_paper" folder.

To verify the impact of mutation type-related features on the performance of cancer driver genes identification, this can be achieved by adjusting the value of "mtf_type". The hyperparameters corresponding to each situation can be set in the utils script:
``` 
python main.py -cancer "CPDB" -model "MTGCL" -mtf_type "Missense" -e 1900 -lr 0.001 -dropout 0.5 -dropout_edge 0.5 -pe1 0.1 -pe2 0.3 -pf1 0.1 -pf2 0.5 -t 0.5 -lamuta 0.7 -cv 5 -num 10
```
The value of “mtf_type” can be ['Silent', 'Missense', 'LOF', 'Splicing', 'Polyphen2_score', 'Compound'], corresponding to different mutation categories, and the feature attributes corresponding to each category are as follows:

        -'Silent': {'Silent/kb'}
        -'Missense': {'TotMissense', 'Missense/kb', 'Missense/silent', 'Missense/benign', 'Missense/tot', 'MissenseEntr',
                     'HiMisFreq'}
        -'LOF': {'TotLOF', 'LOF/kb', 'LOF/silent', 'LOF/benign', 'LOF/tot', 'FSEntr', 'HiFSFreq',
                'NonsenseEntr', 'HiNonsenseFreq'}
        -'Splicing': {'TotSplicing', 'Splicing/silent', 'Splicing/benign', 'Splicing/tot', 'SplicEntr', 'HiSplicFreq'}
        -'Polyphen2_score': {'Hifi/Lofi', 'Hifi/benign', 'avgPolyphen2', 'Mifi/kb', 'Damaging/kb',
                            'Damaging/benign', 'Damaging/Lofi', 'TotMifi'}
        -'Compound': {'Compound/benign', 'Compound/kB', 'Nonstop/kb', 'Inframe/kb', 'Complex/kb'}
    



## MTGCL memory controls

Extract `data.zip` in the repository root before training. Only load trusted
datasets, as the original training script reads pickled Python objects.

`--block-size` controls how many anchor rows are compared with all nodes at
once (default 1024). Reduce it if GPU memory is limited. Each block retains
the full candidate set. Backpropagation recomputes block scores, trading
compute for memory. Pairwise work remains quadratic in the number of nodes.
Input splits, default training settings and parameter names are unchanged.
Floating-point reductions can differ from the dense implementation.

**Compatibility note.** The original code takes the first coordinate of
nonzero entries in the XOR of the training mask and transposed positive mask.
For shapes (N,) and (N, 1) before transposition, the XOR has shape (1, N).
This selects node 0 repeatedly for the second group. This branch preserves
that behavior for reproducibility. Changing the indices would change the
objective and requires separate scientific evaluation.

Run `python -m unittest -v test_sgcl` to compare losses and gradients with a
dense reference on synthetic inputs, including both positive mask layouts.
Tests were run with Python 3.10, PyTorch 2.5.1 and PyG 2.6.1.
