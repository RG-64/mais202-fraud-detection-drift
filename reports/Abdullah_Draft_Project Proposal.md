# Project Proposal (Deliverable 1)

Team:  8
Track:  10

## 1. Problem Statement

Three or four sentences: what you predict, from what information, which
decision the score feeds and who acts on it.

## 2. Data and Splitting

As the data points are related to time, the validation set is a latter fraction of the training pool that includes all data points past a specific time cutoff. This cutoff is chosen such that the validation set is 20 percent of the training pool, and the training set is 80 percent. The data is then deduplicated such that any identical data points appearing in both sets are removed from the training set and kept in the validation set. (How do we choose the proportions? and better name for training pool?)

The test data (deployment months 3 to 7) is kept in a separate deployment dict from load_track10, and is never used for training or validation which use only train_pool (months 0 to 2).

Leakage checks: (Should I elaborate on why these make sense ? )
1. Checks that there are no duplicate data points present in both the training and validation sets. 
2. Checks that all data points in the training set are before (in terms of time) those in the validation set. 

## 3. Exploratory Data Analysis

Plot 1: Class Distribution. The overwhelming majority of applications are legitimate. Out of nearly 400,000 applications in the training pool, only 3,896 are fraudulent (~0.98%).

Plot 2: Fraud Rate by Age Group: There is a strong positive correlation between the proportion of fraudulent applications and the associated applicant age. An application with a higher applicant age is more likely to be fraudulent.

Two plots with a sentence or two under each: class balance, and one way
fraud differs from legitimate activity.

## 4. Features or Representation

Three features (`src/features.py`), each with why it should help and why it
can't see the future. Text tracks: how a raw input becomes model input.

## 5. Evaluation Metric

Your track's metric is in `src/metrics.py` and `pytest tests/test_metrics.py`
passes. The all-legitimate baseline's metric and its accuracy on your
validation set, side by side, and what the gap says.

## 6. Cost of Errors

The costs in `src/decision.py`, each with a sentence behind it.

## 7. Mentor Feedback

What was raised in the first mentor session and what changed, or why it
didn't.

