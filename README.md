<div align="center">

<img src="figures/revar_header_logo.png" width="150" alt="ReVar logo">

<h1>Rethinking Semi-Supervised Imbalanced Node Classification from Bias-Variance Decomposition</h1>

<p>
  <a href="https://divinyan.com/ReVar/"><img src="https://img.shields.io/badge/Project-Page-2f80ed" alt="Project Page"></a>
  <a href="https://openreview.net/forum?id=0gvtoxhvMY"><img src="https://img.shields.io/badge/Paper-NeurIPS%202023-b31b1b" alt="NeurIPS 2023 Paper"></a>
  <a href="https://arxiv.org/abs/2310.18765"><img src="https://img.shields.io/badge/arXiv-2310.18765-b31b1b" alt="arXiv"></a>
  <a href="https://nips.cc/media/neurips-2023/Slides/73050.pdf"><img src="https://img.shields.io/badge/Slides-NeurIPS%202023-4c72b0" alt="Slides"></a>
  <a href="https://neurips.cc/media/PosterPDFs/NeurIPS%202023/73050.png?t=1702115401.9719656"><img src="https://img.shields.io/badge/Poster-NeurIPS%202023-dd8452" alt="Poster"></a>
</p>

<p>
  The official PyTorch implementation of the NeurIPS 2023 paper
  <em>Rethinking Semi-Supervised Imbalanced Node Classification from Bias-Variance Decomposition</em>.
</p>

<p>
  Liang Yan, Gengchen Wei<br>
  Chen Yang, Shengzhong Zhang, Zengfeng Huang
</p>

<p>
  <strong>The Thirty-seventh Annual Conference on Neural Information Processing Systems (NeurIPS), 2023</strong>
</p>

<p>
  <strong>Correction notice</strong><br>
  We rechecked the numerical results in the camera-ready version of our NeurIPS 2023 paper
  and found transcription errors in the GraphSMOTE row of Table 4.
  We have submitted a corrected manuscript to arXiv. For the final results, please refer to
  <a href="https://arxiv.org/abs/2310.18765">the latest arXiv version</a>.
</p>

<p>
  <a href="mailto:yanliangfdu@gmail.com">
    <img src="https://readme-typing-svg.demolab.com?font=Inter&amp;weight=700&amp;size=18&amp;pause=1200&amp;color=C56A4A&amp;center=true&amp;vCenter=true&amp;width=860&amp;lines=Real-time+Q%26A+%E2%80%A2+code+contributions+%E2%80%A2+pull+requests;contact%3A+yanliangfdu%40gmail.com" alt="Real-time Q&amp;A, code contributions, pull requests, and contact">
  </a>
</p>

</div>

---

## 1. Overview

ReVar establishes a theoretical connection between class imbalance and model variance in graph neural networks. It uses graph augmentation to estimate variance and introduces a regularization term to reduce the effect of imbalance on semi-supervised node classification.

<p align="center">
  <img src="figures/variance_imbalance.png" width="48%" alt="Variance under class imbalance">
  <img src="figures/revar.png" width="48%" alt="ReVar framework">
</p>

## 2. Environment

The reported environment uses Python 3.8, PyTorch 1.12.1, CUDA 11.3, and PyTorch Geometric:

```bash
conda create --name revar python=3.8.13
conda activate revar

conda install \
  pytorch==1.12.1 \
  torchvision==0.13.1 \
  torchaudio==0.12.1 \
  cudatoolkit=11.3 \
  -c pytorch

pip install torch_geometric
pip install https://data.pyg.org/whl/torch-1.12.0%2Bcu113/pyg_lib-0.3.1%2Bpt112cu113-cp38-cp38-linux_x86_64.whl
pip install https://data.pyg.org/whl/torch-1.12.0%2Bcu113/torch_cluster-1.6.0%2Bpt112cu113-cp38-cp38-linux_x86_64.whl
pip install https://data.pyg.org/whl/torch-1.12.0%2Bcu113/torch_scatter-2.1.0%2Bpt112cu113-cp38-cp38-linux_x86_64.whl
pip install https://data.pyg.org/whl/torch-1.12.0%2Bcu113/torch_sparse-0.6.16%2Bpt112cu113-cp38-cp38-linux_x86_64.whl
pip install https://data.pyg.org/whl/torch-1.12.0%2Bcu113/torch_spline_conv-1.2.1%2Bpt112cu113-cp38-cp38-linux_x86_64.whl
```

## 3. Baselines

Baseline implementations and hyperparameter configurations:

- **Re-Weight, PC Softmax, BalancedSoftmax, TAM:** see [TAM](https://github.com/Jaeyun-Song/TAM).
- **GraphSMOTE:** see [GraphSMOTE](https://github.com/TianxiangZhao/GraphSmote).
- **ReNode:** see [ReNode](https://github.com/victorchen96/ReNode).
- **GraphENS:** see [GraphENS](https://github.com/JoonHyung-Park/GraphENS).

We strictly follow the hyperparameter settings reported in the corresponding papers.

## 4. Training Hyperparameters

Pass the dataset, encoder and imbalance ratio explicitly to both entry points, for example `--dataset CiteSeer --net GAT --imb_ratio 10`. Class centroids and supervised contrastive learning are enabled by default. Use `--no-classcenter` or `--no-supervised` to disable them.

### Optional data splits

Both options are off by default and apply to `main.py` and `sweep.py`.

- `--skip-long-tail` keeps the first imbalanced training split for Cora, CiteSeer and PubMed. It skips the subsequent removal of low-degree training nodes and their incident edges. At `--imb_ratio 10`, the training sets then contain 86, 66 and 42 nodes, respectively, compared with 54, 45 and 28 by default.
- `--resample-splits` uses the zero-based repetition index as the PyTorch seed when splitting Computers-semi, Computers-random and CS-random. By default these splits reset the PyTorch seed to 0 on every repetition.

Record these flags with any new results. Run `python -m unittest discover -s tests` to check the split and metric logic on small graphs without downloading datasets.

### 4.1 CiteSeer-Semi (imbalance ratio = 10)

- **CiteSeer-GAT**

```bash
python main.py \
  --dataset CiteSeer \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GAT \
  --layers 2 \
  --dim 128 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.001 \
  --decay 0.01 \
  --tau 0.21 \
  --thres 0.7 \
  --lam 0.25 \
  --lam2 3 \
  --df_1 0.5 \
  --df_2 0.4 \
  --de_1 0.45 \
  --de_2 0.4 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **CiteSeer-GCN**

```bash
python main.py \
  --dataset CiteSeer \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GCN \
  --layers 4 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.005 \
  --decay 0.01 \
  --tau 0.13 \
  --thres 0.6 \
  --lam 0.25 \
  --lam2 2.85 \
  --df_1 0.4 \
  --df_2 0.2 \
  --de_1 0.65 \
  --de_2 0.35 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **CiteSeer-SAGE**

```bash
python main.py \
  --dataset CiteSeer \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net SAGE \
  --layers 2 \
  --dim 256 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0005 \
  --decay 0.01 \
  --tau 0.08 \
  --thres 0.6 \
  --lam 0.25 \
  --lam2 1.25 \
  --df_1 0.7 \
  --df_2 0.15 \
  --de_1 0.65 \
  --de_2 0.15 \
  --classcenter \
  --supervised \
  --project rvgnn
```

### 4.2 Computers-Semi (imbalance ratio = 10)

- **Computers-GAT**

```bash
python main.py \
  --dataset Computers-semi \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GAT \
  --layers 3 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0005 \
  --decay 0.01 \
  --tau 0.21 \
  --thres 0.99 \
  --lam 0.35 \
  --lam2 1.5 \
  --df_1 0.7 \
  --df_2 0.15 \
  --de_1 0.45 \
  --de_2 0.35 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **Computers-GCN**

```bash
python main.py \
  --dataset Computers-semi \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GCN \
  --layers 3 \
  --dim 256 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0001 \
  --decay 0.01 \
  --tau 0.26 \
  --thres 0.66 \
  --lam 0.35 \
  --lam2 3 \
  --df_1 0.4 \
  --df_2 0.1 \
  --de_1 0.7 \
  --de_2 0.2 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **Computers-SAGE**

```bash
python main.py \
  --dataset Computers-semi \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net SAGE \
  --layers 4 \
  --dim 64 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0005 \
  --decay 0.01 \
  --tau 0.08 \
  --thres 0.66 \
  --lam 0.5 \
  --lam2 3 \
  --df_1 0.6 \
  --df_2 0.15 \
  --de_1 0.4 \
  --de_2 0.1 \
  --classcenter \
  --supervised \
  --project rvgnn
```

### 4.3 Cora-Semi (imbalance ratio = 10)

- **Cora-GAT**

```bash
python main.py \
  --dataset Cora \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GAT \
  --layers 3 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.01 \
  --decay 0.01 \
  --tau 0.08 \
  --thres 0.99 \
  --lam 3 \
  --lam2 0.35 \
  --df_1 0.6 \
  --df_2 0.3 \
  --de_1 0.55 \
  --de_2 0.1 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **Cora-GCN**

```bash
python main.py \
  --dataset Cora \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GCN \
  --layers 4 \
  --dim 128 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.01 \
  --decay 0.01 \
  --tau 0.16 \
  --thres 0.9 \
  --lam 0.5 \
  --lam2 0.35 \
  --df_1 0.65 \
  --df_2 0.45 \
  --de_1 0.45 \
  --de_2 0.3 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **Cora-SAGE**

```bash
python main.py \
  --dataset Cora \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net SAGE \
  --layers 3 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0005 \
  --decay 0.01 \
  --tau 0.05 \
  --thres 0.8 \
  --lam 0.25 \
  --lam2 0.5 \
  --df_1 0.7 \
  --df_2 0.4 \
  --de_1 0.6 \
  --de_2 0.1 \
  --classcenter \
  --supervised \
  --project rvgnn
```

### 4.4 PubMed-Semi (imbalance ratio = 10)

- **PubMed-GAT**

```bash
python main.py \
  --dataset PubMed \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GAT \
  --layers 3 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.1 \
  --decay 0.01 \
  --tau 0.23 \
  --thres 0.9 \
  --lam 2.15 \
  --lam2 1.5 \
  --df_1 0.4 \
  --df_2 0.45 \
  --de_1 0.65 \
  --de_2 0.4 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **PubMed-GCN**

```bash
python main.py \
  --dataset PubMed \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net GCN \
  --layers 2 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.1 \
  --decay 0.01 \
  --tau 0.13 \
  --thres 0.93 \
  --lam 3 \
  --lam2 3 \
  --df_1 0.4 \
  --df_2 0.1 \
  --de_1 0.65 \
  --de_2 0.15 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **PubMed-SAGE**

```bash
python main.py \
  --dataset PubMed \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 10.0 \
  --net SAGE \
  --layers 2 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.1 \
  --decay 0.01 \
  --tau 0.16 \
  --thres 0.96 \
  --lam 2.65 \
  --lam2 3 \
  --df_1 0.4 \
  --df_2 0.45 \
  --de_1 0.5 \
  --de_2 0.15 \
  --classcenter \
  --supervised \
  --project rvgnn
```

### 4.5 Computers-Random

- **Computers-GAT**

```bash
python main.py \
  --dataset Computers-random \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 1.0 \
  --net GAT \
  --layers 4 \
  --dim 128 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.001 \
  --decay 0.01 \
  --tau 0.23 \
  --thres 0.6 \
  --lam 0.35 \
  --lam2 1.25 \
  --df_1 0.45 \
  --df_2 0.1 \
  --de_1 0.5 \
  --de_2 0.45 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **Computers-GCN**

```bash
python main.py \
  --dataset Computers-random \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 1.0 \
  --net GCN \
  --layers 2 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0005 \
  --decay 0.01 \
  --tau 0.23 \
  --thres 0.83 \
  --lam 3 \
  --lam2 2.85 \
  --df_1 0.7 \
  --df_2 0.1 \
  --de_1 0.65 \
  --de_2 0.15 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **Computers-SAGE**

```bash
python main.py \
  --dataset Computers-random \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 1.0 \
  --net SAGE \
  --layers 4 \
  --dim 128 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0005 \
  --decay 0.01 \
  --tau 0.23 \
  --thres 0.99 \
  --lam 1 \
  --lam2 1 \
  --df_1 0.4 \
  --df_2 0.15 \
  --de_1 0.4 \
  --de_2 0.2 \
  --classcenter \
  --supervised \
  --project rvgnn
```

### 4.6 CS-Random

- **CS-GAT**

```bash
python main.py \
  --dataset CS-random \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 1.0 \
  --net GAT \
  --layers 2 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.0001 \
  --decay 0.01 \
  --tau 0.05 \
  --thres 0.63 \
  --lam 2 \
  --lam2 0.5 \
  --df_1 0.7 \
  --df_2 0.4 \
  --de_1 0.55 \
  --de_2 0.2 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **CS-GCN**

```bash
python main.py \
  --dataset CS-random \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 1.0 \
  --net GCN \
  --layers 2 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.001 \
  --decay 0.01 \
  --tau 0.16 \
  --thres 0.7 \
  --lam 0.85 \
  --lam2 0.5 \
  --df_1 0.7 \
  --df_2 0.2 \
  --de_1 0.45 \
  --de_2 0.3 \
  --classcenter \
  --supervised \
  --project rvgnn
```

- **CS-SAGE**

```bash
python main.py \
  --dataset CS-random \
  --datadir /tmp/data \
  --repetitions 5 \
  --imb_ratio 1.0 \
  --net SAGE \
  --layers 4 \
  --dim 512 \
  --n_head 8 \
  --chebgcn_para 2 \
  --epochs 2000 \
  --patience 200 \
  --lr 0.001 \
  --decay 0.01 \
  --tau 0.13 \
  --thres 0.6 \
  --lam 1.5 \
  --lam2 0.5 \
  --df_1 0.45 \
  --df_2 0.2 \
  --de_1 0.7 \
  --de_2 0.4 \
  --classcenter \
  --supervised \
  --project rvgnn
```

## 5. Hardware

All algorithms and models are implemented in Python and PyTorch Geometric. The experiments were conducted on a server equipped with an NVIDIA GeForce RTX 3090 GPU (24 GB) and an Intel Xeon Silver 4210R CPU @ 2.40 GHz.

## 6. Acknowledgement

This work is supported by the National Natural Science Foundation of China under Grants U2241212 and 62276066. We thank Jaeyun Song for organizing the baseline implementations in the [TAM framework](https://github.com/Jaeyun-Song/TAM).

## 7. Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{yan2023rethinking,
  title     = {Rethinking Semi-Supervised Imbalanced Node Classification from Bias-Variance Decomposition},
  author    = {Divin Yan and Gengchen Wei and Chen Yang and Shengzhong Zhang and Zengfeng Huang},
  booktitle = {Thirty-seventh Conference on Neural Information Processing Systems},
  year      = {2023},
  url       = {https://openreview.net/forum?id=0gvtoxhvMY}
}
```
