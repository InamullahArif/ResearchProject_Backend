# Feature guide: what each model input means

This guide explains, in plain English, the features the fraud detection model uses to score a transaction. Each feature is calculated only from the customer's own earlier transactions, so the model never sees the future.

## Velocity features (how fast the customer is transacting)

### rolling_tx_count_1h
The number of transactions this customer has made in the last 1 hour, including this one.
Why it matters: fraudsters often make many payments quickly before a stolen card or account is blocked. A sudden burst of transactions is a common warning sign.
High value means: unusually many payments in a short time.

### rolling_amount_sum_1h
The total amount this customer has spent in the last 1 hour.
Why it matters: a large total in a short time can mean someone is draining an account.

### rolling_tx_count_24h
The number of transactions this customer has made in the last 24 hours.
Why it matters: shows whether today's activity is much busier than normal.

### rolling_amount_sum_24h
The total amount this customer has spent in the last 24 hours.

### time_since_prev_tx
Seconds since this customer's previous transaction. A value of -1 means this is the customer's first transaction.
Why it matters: very short gaps between payments can indicate automated or fraudulent activity. A first-ever transaction has no history to compare against.

## Amount deviation features (is this amount normal for this customer?)

### amount_zscore_24h
How far this amount is from the customer's average amount over the last 24 hours, measured in standard deviations.
Why it matters: an amount far above what the customer normally spends is a common sign of fraud.
Example: a value of 3 means the amount is about three standard deviations above the customer's recent average, which is very unusual.

### amount_deviation_user_mean
How far this amount is from the customer's long-term average across all their earlier transactions, measured in standard deviations.
Why it matters: compares this payment with the customer's whole history, not just the last day.

### rolling_amount_mean_5tx and rolling_amount_mean_10tx
The customer's average amount over their previous 5 and 10 transactions.
Why it matters: gives the model a picture of what a "normal" payment looks like for this customer.

## Time features (when the transaction happened)

### hour
The hour of the day (0 to 23).
Why it matters: fraud is often more common at unusual hours, such as late at night.

### day_of_week
The day of the week (0 = Monday, 6 = Sunday).

### is_weekend
1 if the transaction happened on Saturday or Sunday, otherwise 0.

## Transaction details

### amount
The value of the transaction.

### merchant, category, device_type, channel
Where and how the payment was made: the shop, the type of purchase, the device used, and the payment channel (for example online or in store). Unusual combinations for a customer can be a warning sign.

## Anomaly score
A separate score from the anomaly detectors (Isolation Forest and autoencoder) that measures how unusual the transaction looks compared with normal transactions. It does not use fraud labels. In the research behind this system, anomaly scores did not improve detection once a strong supervised model was used, so the supervised model's probability carries most of the weight.

## How to read SHAP values
For each transaction, SHAP shows how much each feature pushed the fraud score up or down.
- A positive SHAP value means the feature made the transaction look MORE like fraud.
- A negative SHAP value means the feature made the transaction look LESS like fraud.
- The larger the number (ignoring the sign), the stronger the effect.
