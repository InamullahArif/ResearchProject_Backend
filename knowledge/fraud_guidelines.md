# Fraud decision guidelines

This document explains what the system's decisions mean and what a fraud analyst should do with each one.

## How the system decides
1. The supervised machine learning model (gradient boosting) estimates the probability that the transaction is fraud.
2. The anomaly detector gives a separate score for how unusual the transaction looks.
3. These are combined into one risk score between 0 and 1.
4. The risk score is compared with two thresholds to choose one of three decisions: Accept, Monitor or Alert.

A risk score is not proof of fraud. It is a signal that helps an analyst decide where to look first.

## The three decisions

### Accept (low risk)
The transaction looks like the customer's normal behaviour.
What to do: let the payment go through. No action is needed.

### Monitor (medium risk)
Some signals are unusual, but not strong enough to block the payment.
What to do: let the payment go through, but place it in the review queue. An analyst should check it when capacity allows, and look for patterns if the same customer has several monitored transactions.
Why this band exists: in the research behind this system, 61% of credit card fraud that was missed by the alert threshold fell into the monitor band, so reviewing it catches fraud that a single yes/no threshold would miss.

### Alert (high risk)
The transaction strongly resembles known fraud.
What to do: hold or block the payment and investigate promptly. Contact the customer through a trusted channel to confirm whether they made the payment.
In the research, 92.3% of alerted credit card transactions were genuine fraud.

## Common warning signs
- Many transactions in a short time (high velocity).
- An amount much larger than the customer usually spends.
- Payments to a receiving account that has never received money before. In the PaySim data, 63% of fraudulent transactions went to a receiving account with no earlier transactions, compared with 14% of legitimate ones.
- Activity at unusual hours or through an unusual device or channel for that customer.

## Fairness and caution
- Never treat a customer as a fraudster based on the score alone; always review the evidence.
- Unusual is not the same as fraudulent. Customers sometimes make large or unusual payments for genuine reasons, such as holidays or big purchases.
- Explanations should describe which features raised the risk, not make assumptions about the customer.
