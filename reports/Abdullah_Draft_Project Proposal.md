# Project Proposal (Deliverable 1)

Team:  8
Track:  10

## 1. Problem Statement

Three or four sentences: what you predict, from what information, which
decision the score feeds and who acts on it.

## 2. Data and Splitting

The dataset

The validation set comes only from the training pool (months 0 to 2), so all tuning and model choices use just that data. The deployment months (3 to 7) are never loaded for training or exploration and are scored only at D3, one month at a time.

Leakage checks:
1. Checks that there are no duplicate data points present in both the training and validation sets. 
2. Checks that all data points in the training set are before (in terms of time) those in the validation set. 
(Should I elaborate on why these make sense ? )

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

