# PreCog Recruitment Task 2026 – Graphs

# Knowledge Graph Embeddings using TransE on FB15k-237

## Project Overview

This repository contains my submission for the **PreCog Recruitment Task 2026 (Graphs Theme)**.

The objective of this project is to implement the **TransE (Translating Embeddings)** model for **Knowledge Graph Link Prediction** using the **FB15k-237** dataset.

The project was implemented using **PyTorch** and **PyTorch Geometric**, and trained in **Google Colab**.

---

# Problem Statement

Knowledge graphs represent facts as triples:

(Head Entity, Relation, Tail Entity)

Example:

* (Paris, CapitalOf, France)
* (Steve Jobs, FounderOf, Apple)

The objective of link prediction is to infer missing entities or relationships in a knowledge graph.

TransE represents entities and relations as vectors such that:

**h + r ≈ t**

where:

* h = Head entity
* r = Relation
* t = Tail entity

---

# Dataset

**Dataset:** FB15k-237

The dataset was loaded using PyTorch Geometric.

Dataset Statistics

| Property           |   Count |
| ------------------ | ------: |
| Entities           |  14,541 |
| Relations          |     237 |
| Training Triples   | 272,115 |
| Validation Triples |  17,535 |
| Test Triples       |  20,466 |

---

# Model

The implemented model is **TransE**, which learns embeddings for entities and relations by minimizing the distance

d(h,r,t) = ||h + r − t||₂

Training uses

* Margin Ranking Loss
* Negative Sampling
* SGD Optimizer

---

# Experimental Setup

| Parameter           | Value |
| ------------------- | ----- |
| Embedding Dimension | 50    |
| Optimizer           | SGD   |
| Learning Rate       | 0.01  |
| Epochs              | 10    |
| Batch Size          | 128   |
| Margin              | 1.0   |

---

# Results

## Validation

| Metric  |  Score |
| ------- | -----: |
| MRR     | 0.2532 |
| MR      | 387.16 |
| Hits@1  | 0.1831 |
| Hits@10 | 0.4001 |

## Test

| Metric  |  Score |
| ------- | -----: |
| MRR     | 0.2466 |
| MR      | 397.23 |
| Hits@1  | 0.1763 |
| Hits@10 | 0.3914 |

---

# Repository Structure

```
precog-graphs-transe/
│
├── images/
│   ├── dataset_statistics.png
│   └── training_loss.png
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── report/
│   └── report.pdf
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/precog-graphs-transe.git
```

Move into the project directory

```bash
cd precog-graphs-transe
```

Install the dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

Open the notebook

```
notebooks/01_eda.ipynb
```

Run all notebook cells sequentially.

The notebook includes:

* Dataset loading
* Dataset visualization
* TransE implementation
* Model training
* Evaluation
* Training loss visualization

---

# Visualizations

## Dataset Statistics

The repository contains a bar chart summarizing the number of entities, relations, and triples in the FB15k-237 dataset.

Image:

```
images/dataset_statistics.png
```

---

## Training Loss

The repository also contains the training loss curve over 10 epochs.

Image:

```
images/training_loss.png
```

---

# Libraries Used

* Python 3
* PyTorch
* PyTorch Geometric
* NumPy
* Matplotlib
* Scikit-learn

---

# Future Improvements

Possible future work includes:

* Hyperparameter tuning
* Longer training
* Filtered evaluation
* TransH
* RotatE
* ComplEx
* DistMult

---

# References

1. Bordes, A., Usunier, N., Garcia-Duran, A., Weston, J., & Yakhnenko, O. (2013). *Translating Embeddings for Modeling Multi-relational Data*. NeurIPS.

2. PyTorch Documentation
   https://pytorch.org/

3. PyTorch Geometric Documentation
   https://pytorch-geometric.readthedocs.io/

4. FB15k-237 Dataset
   https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding

5. Google Colab
   https://colab.research.google.com/

---

# Author

**Dhananjay Chougule**

PreCog Recruitment Task 2026 – Graphs
