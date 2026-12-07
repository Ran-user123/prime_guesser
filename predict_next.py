"""Train a model on the dataset, then predict primality for numbers
beyond the dataset range (the 'next' numbers).

Run on your own hardware:
    python3 predict_next.py prime_dataset.csv
"""
import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


summary_rows = []

def miller_rabin(n, rounds=20):
    """Ground-truth primality check (for comparison only)."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    import random
    for _ in range(rounds):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True

def main(csv_path, amount_to_guess):
    counter = 0
    counter2 = 0
    counter3 = 0
    primes_in_set = 0
    df = pd.read_csv(csv_path)
    feature_cols = ["bit_length", "digits", "is_odd", "mod3", "mod5", "mod7", "mod11"]
    X = df[feature_cols]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Predict for numbers BEYOND the dataset range (the 'next' numbers)
    max_seen = df["number"].max()
    candidates = list(range(max_seen + 1, max_seen + amount_to_guess))  # next 100 numbers
    new_rows = pd.DataFrame([{
        "number": n,
        "bit_length": n.bit_length(),
        "digits": len(str(n)),
        "is_odd": int(n % 2 == 1),
        "mod3": n % 3,
        "mod5": n % 5,
        "mod7": n % 7,
        "mod11": n % 11,
    } for n in candidates])

    predictions = model.predict(new_rows[feature_cols])

    primes_correct = 0   # true primes predicted True
    composites_correct = 0  # true composites predicted False
    false_negatives = 0  # true primes predicted False
    false_positives = 0  # true composites predicted True

    for n, pred in zip(candidates, predictions):
        truth = miller_rabin(n)
        if truth:
            primes_in_set += 1
            if pred:
                primes_correct += 1
            else:
                false_negatives += 1
        else:
            if pred == truth:
                composites_correct += 1
            else:
                false_positives += 1
        counter3 += 1

    percentage = (primes_correct / primes_in_set) * 100
    summary_rows.append({
        "percentage_right": percentage,
        "number_trained": max_seen,
        "primes_in_set": primes_in_set,
        "primes_correct": primes_correct,     # <- "primes got right"
        "composites_correct": composites_correct,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "total_guess": counter3,
    })

def check_accuracy(csv_path, count):
    summary_rows.clear()  # FIX: reset so each iteration's results are independent

    to_test = [101,201,301,401,501,1001,2001,10001,100001,1000001]

    for i in to_test:
        main(csv_path,i)
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df)

    # FIX: create the results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    summary_df.to_csv(f"results/result_{count}.csv", index=False)

    return summary_df["percentage_right"].mean(), summary_df["primes_in_set"], summary_df["primes_correct"]