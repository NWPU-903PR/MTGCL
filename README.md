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

### Training mask correction

This branch builds three SGCL anchor groups once per fold. The positive
mask must be a subset of the training mask. Both masks are flattened before
selecting training positives, training negatives and all remaining nodes.
For column-shaped positive masks, the old transposed XOR selected row zero
repeatedly. This changes the objective on the bundled CPDB and PathNet
pan-cancer splits. For the previous indexing see commit `8c4b1c8`.
Retrain to apply the correction to predictions.

All 400 bundled splits passed disjointness and coverage checks. Negative
indices changed on all 50 CPDB pan-cancer and 50 PathNet splits, and on
none of the STRING or five cancer-specific splits. These checks do not
establish a change in predictive accuracy.

Run `python -m unittest -v test_sgcl` for node identities, invalid masks,
and loss and gradient comparisons against a dense reference. The tests
also exercise checkpointing on PyTorch 1.7.1 with PyG 1.7.2.

## CPDB pan-cancer benchmark

This implementation normalizes each sampled graph once and shares the
cross-view similarity matrix across both contrastive directions. No edges
or candidate nodes are subsampled by these optimizations.

For the corrected model with the first five folds and the benchmark memory
setting, use the original CLI after extracting trusted data.

```bash
python main.py -cancer CPDB -model MTGCL -num 1 -cv 5 -e 1900 -sd 12345 --block-size 16384
```

The benchmark used the first stored repeat only, seed 12345 once per arm,
the same five splits in order, Adam at 0.001, and 1900 updates per fold.
A common driver read the bundled numeric arrays, called the model and
evaluated held-out nodes after the final update. The original arm used
`model_SGL.py` at `8e7aedac`. The engineering control used this branch with
the old negative indices injected via the groups argument. The corrected
arm used the default training groups. CPU and CUDA RNG digests matched
between arms at the first step and every ten steps. Floating-point reduction
order and CUDA scatter operations can still change training trajectories.

| Implementation | Mean AUROC | Mean trapezoidal AUPR | Step (ms) | Peak allocated (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.908521 | 0.832397 | 157.52 | 6341 |
| Optimized, legacy indices | 0.908282 | 0.831719 | 84.74 | 3224 |
| Optimized, corrected indices | 0.907959 | 0.831857 | 81.82 | 3224 |

The three training runs used separate RTX 3090 GPUs with PyTorch 2.2.0,
CUDA 12.1, PyG 2.5.3 and scikit-learn 1.7.2. To control for differences in
thermal throttling, step time and memory were measured separately on a
single RTX 3090 using fold 1 and all six execution orders. Each run used
five warm-up and twenty timed training steps including backward and Adam.
Times are medians of run medians. Memory is the maximum PyTorch allocation.
The 16384-row setting fits the entire CPDB matrix. Smaller blocks trade
speed for memory. One five-fold run cannot establish equivalence or a
predictive improvement. These numbers describe this benchmark only.
