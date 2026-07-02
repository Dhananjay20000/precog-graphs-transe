# PreCog Recruitment Task 2026 – Graphs

# Knowledge Graph Embeddings on FB15k-237
### Implementations of TransE and DistMult

## Project Overview

This repository contains my submission for the **PreCog Recruitment Task 2026 (Graphs Theme)**.

The project focuses on implementing **Knowledge Graph Embedding (KGE)** models for **Link Prediction** using the **FB15k-237** dataset.

Implemented models:

- ✅ TransE (Main Task)
- ✅ DistMult (Bonus Task)

The implementations were developed using **PyTorch**, **PyTorch Geometric**, and **Google Colab**.

---

# Problem Statement

Knowledge graphs represent information as triples:

```
(Head Entity, Relation, Tail Entity)
```

Example:

- (Paris, CapitalOf, France)
- (Steve Jobs, FounderOf, Apple)

The objective of **link prediction** is to infer missing entities or relations from incomplete triples.

---

# Dataset

Dataset used:

**FB15k-237**

Loaded using **PyTorch Geometric**.

## Dataset Statistics

| Property | Count |
|-----------|-------:|
| Entities | 14,541 |
| Relations | 237 |
| Training Triples | 272,115 |
| Validation Triples | 17,535 |
| Test Triples | 20,466 |

---

# Models Implemented

## 1. TransE

TransE models relations as translations in the embedding space.

\[
h + r \approx t
\]

Distance function:

\[
d(h,r,t)=||h+r-t||_2
\]

Training uses:

- Margin Ranking Loss
- Negative Sampling
- SGD Optimizer

---

## 2. DistMult (Bonus)

DistMult represents relations using a bilinear scoring function.

Score function:

\[
f(h,r,t)=\sum_i h_i r_i t_i
\]

Characteristics:

- Bilinear embedding model
- Efficient training
- Suitable for symmetric relations

---

# Experimental Setup

| Parameter | Value |
|-----------|------:|
| Embedding Dimension | 50 |
| Optimizer | SGD |
| Learning Rate | 0.01 |
| Epochs | 10 |
| Batch Size | 128 |
| Margin (TransE) | 1.0 |

---

# Results

## TransE

### Validation

| Metric | Score |
|---------|------:|
| MRR | 0.2460 |
| MR | 600.18 |
| Hits@1 | 0.1798 |
| Hits@10 | 0.3819 |

### Test

| Metric | Score |
|---------|------:|
| MRR | 0.2384 |
| MR | 616.91 |
| Hits@1 | 0.1724 |
| Hits@10 | 0.3724 |

---

## DistMult (Bonus)

### Validation

| Metric | Score |
|---------|------:|
| MRR | 0.1164 |
| MR | 2782.88 |
| Hits@1 | 0.0747 |
| Hits@10 | 0.2008 |

### Test

| Metric | Score |
|---------|------:|
| MRR | 0.1158 |
| MR | 2747.08 |
| Hits@1 | 0.0743 |
| Hits@10 | 0.2009 |

---

# Repository Structure

```
precog-graphs-transe/
│
├── images/
│   ├── dataset_statistics.png
│   ├── training_loss.png
│   └── distmult_training_loss.png
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_DistMult.ipynb
│
├── report/
│   └── Precog_Report.pdf
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/Dhananjay20000/precog-graphs-transe.git
```

Move into the project directory

```bash
cd precog-graphs-transe
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

## TransE

Open

```
notebooks/01_eda.ipynb
```

Run all notebook cells.

---

## DistMult

Open

```
notebooks/02_DistMult.ipynb
```

Run all notebook cells.

---

# Visualizations

The repository includes:

### Dataset Statistics

```
images/dataset_statistics.png
```

Displays:

- Number of entities
- Number of relations
- Training triples
- Validation triples
- Test triples

---

### TransE Training Loss

```
images/training_loss.png
```

Shows the TransE loss curve over training epochs.

---

### DistMult Training Loss

```
images/distmult_training_loss.png
```

Shows the DistMult training loss over training epochs.

---

# Libraries Used

- Python 3
- PyTorch
- PyTorch Geometric
- NumPy
- Matplotlib
- NetworkX
- Scikit-learn
- tqdm

---

# Future Improvements

Potential future work includes:

- Hyperparameter tuning
- Filtered evaluation
- Larger embedding dimensions
- Longer training
- RotatE
- ComplEx
- ConvE
- R-GCN

---

# References

1. Bordes et al. (2013). *Translating Embeddings for Modeling Multi-relational Data.*

2. Yang et al. (2015). *Embedding Entities and Relations for Learning and Inference in Knowledge Bases.*

3. PyTorch Documentation  
https://pytorch.org/

4. PyTorch Geometric Documentation  
https://pytorch-geometric.readthedocs.io/

5. FB15k-237 Dataset  
https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding

6. Google Colab  
https://colab.research.google.com/

---

# Author

**Dhananjay Chougule**

PreCog Recruitment Task 2026 – Graphs