# Project Proposal (Deliverable 1)

Team:  8

Track:  10

## 1. Problem Statement

Each time someone applies for a bank account, our model assigns a fraud score based on the application's features.

Applications with the highest scores are sent to a fraud analyst for manual review, with the cutoff set such that 5% of genuine applications in the training set are flagged.

Every month, a monitor checks whether the share of fraud detected by the model (recall) has changed significantly, and if so, recommends that the model be retrained on the new data.

The goal is to ensure that the model adjusts to changing fraud patterns and remains capable of identifying most fraudulent applications, while avoiding excessive retraining.

## 2. Data and Splitting

As the data points are related to time, the validation set is a latter fraction of the training pool that includes all data points past a specific time cutoff. This cutoff is chosen such that the validation set is 20 percent of the training pool, and the training set is 80 percent. The data is then deduplicated such that any identical data points appearing in both sets are removed from the training set and kept in the validation set.

The test data (deployment months 3 to 7) is kept in a separate deployment dict from load_track10, and is never used for training or validation which use only train_pool (months 0 to 2).

Leakage checks:
1. Checks that there are no duplicate data points present in both the training and validation sets, so that they are not "memorised" from the training set.
2. Checks that all data points in the training set are before (in terms of time) those in the validation set, so that future data is not relied on.

## 3. Exploratory Data Analysis

Plot 1: Class Distribution. The overwhelming majority of applications are legitimate. Out of nearly 400,000 applications in the training pool, only 3,896 are fraudulent (~0.98%).

Plot 2: Fraud Rate by Age Group: There is a strong positive correlation between the proportion of fraudulent applications and the associated applicant age. An application with a higher applicant age is more likely to be fraudulent.

## 4. Features

The following initial three starter features were added. Each feature is computed only from the fields of a single application, so that no future data is used.

1. credit_limit_to_income is the requested credit limit divided by the applicant’s income. A large limit request relative to income may be riskier, and the ratio is likely to be more relevant to fraud patterns than either field on its own.

2. address_history_missing is 1 if the length of the applicant’s current-address history is missing (coded -1 in the data), otherwise 0. A missing address history may be a sign of a thin or fabricated identity, and the flag stops a model from treating -1 as a real length of time.

3. recent_velocity_spike is the application rate over the last 6 hours divided by the rate over the last 4 weeks. A value close to 1 is indicative of normal activity, while a value well above 1 indicates a recent burst, which can signal coordinated fraud attempts that neither raw rate shows alone.

## 5. Evaluation Metric

Our headline metric is recall at a 5% false positive rate. That is, the share of fraudulent applications flagged when the threshold is set such that (if possible) 5% of legitimate applications are also flagged. It is implemented in src/metrics.py (threshold_at_fpr and recall_at_fpr), and pitied tests/test_metrics.py passes, including the edge cases of tied scores and slices with no fraud.

We scored the provided all-legitimate baseline, which gives every application a score of 0, on our validation set:

Recall at 5% FPR:	0.000
Accuracy: 0.991

The baseline’s recall is exactly 0 because all scores are tied. Ties are flagged together or not at all, and flagging everything would mean a 100% FPR, so the threshold is set above every score and nothing is flagged.
A fraction of the missed-drift cost plus the investigation, e.g. half of (fraud, keep) + $200
Because none of the fraudulent applications are flagged (as shown by recall = 0), the accuracy is equal to 1 - fraud rate. The accuracy is high because there is a very low fraud rate, so predicting "legitimate" every time is correct almost every time but provides no value as a metric for fraud detection. Thus, recall at a fixed FPR is the more useful metric because it measures how much fraud is flagged under a fixed cost to legitimate consumers.

## 6. Cost of Errors

We have not finalised this yet.

We have to estimate monetary costs for each of the following decisions/situations, to be used for setting our decision thresholds in the future:

1. (legit, keep) -> The monitor decides to keep the current model (no retrain) and there is no significant drift in the model score -> cost = 0
2. (legit, alert) -> The monitor alerts analysts to review the performance of the current model but does not automatically retrain. Upon review, analysts find no significant increase in fraud and do not choose to retrain. -> cost is the hours spent * hourly rate of the analysts who review the data (how much?)
3. (legit, retrain) -> The monitor incorrectly decides to retrain even though the model was still effective -> cost = cost of retrain (how much?)
4. (fraud, keep) -> The monitor incorrectly decides to keep the current model even though there is significant drift -> cost = cost of missed fraud to the bank (how do we evaluate this numerically?)
5. (fraud, alert) -> The monitor correctly detects drift and alerts analysts but does not automatically decide to retrain -> cost = a fraction of the missed-drift cost + number 2 + cost of retrain (?)
6. (fraud, retrain) -> The monitor correctly finds drift and decides to retrain -> cost = cost of retrain - number 4 (?)
## 7. Mentor Feedback

We should have a sample data from each month that the model was not trained on that get reevaluated after each month to see the evolution of the prediction consistency of the model as time passes. This will make sure that even if fraud patterns change and the model is retrained, it can still detect the same type of fraud as previous months with the same or better accuracy.
