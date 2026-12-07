import pandas as pd
import generate_dataset
import predict_next
import matplotlib.pyplot as plt



means = []



numbers_to_train_on = [10,20,50,100,1000,5000]

for i in numbers_to_train_on:
    generate_dataset.main(i)
    mean,primes_in_each,primes_in_each_correct = predict_next.check_accuracy(f"prime_dataset_{i}.csv",i)
    print(f"__________________________________________Model Trained on {i} numbers")
    print(f"On Average, the model trained on {i} numbers successfully predicted {mean}% of primes")
    print(f"""
          Full Results:
          Predict primes in 100: {primes_in_each_correct[0]}/{primes_in_each[0]}
          Predict primes in 200: {primes_in_each_correct[1]}/{primes_in_each[1]}
          Predict primes in 300: {primes_in_each_correct[2]}/{primes_in_each[2]}
          Predict primes in 400: {primes_in_each_correct[3]}/{primes_in_each[3]}
          Predict primes in 500: {primes_in_each_correct[4]}/{primes_in_each[4]}
          Predict primes in 1000: {primes_in_each_correct[5]}/{primes_in_each[5]}
          Predict primes in 2000: {primes_in_each_correct[6]}/{primes_in_each[6]}
          Predict primes in 10000: {primes_in_each_correct[7]}/{primes_in_each[7]}
          Predict primes in 100,000: {primes_in_each_correct[8]}/{primes_in_each[8]}
          Predict primes in 100,000,000: {primes_in_each_correct[9]}/{primes_in_each[9]}
          """)
    print("__________________________________________________\n")
    
    means.append({"Mean":mean, "Number":i})
    



df = pd.DataFrame(means)

df = pd.DataFrame(means)

fig, ax = plt.subplots(figsize=(10, 6))

# Plot at evenly spaced positions instead of raw numbers
x = range(len(df))
bars = ax.bar(x, df["Mean"], width=0.6, color="#4C72B0",
              edgecolor="black", linewidth=1.2)

# Label the x-axis with the actual training sizes
ax.set_xticks(x)
ax.set_xticklabels([str(n) for n in df["Number"]])

# Show exact values above each bar
for bar, mean in zip(bars, df["Mean"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{mean}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax.set_xlabel("Numbers trained on")
ax.set_ylabel("Mean % of primes predicted correctly")
ax.set_title("Model Accuracy vs. Training Dataset Size", fontsize=14, fontweight="bold")
ax.set_ylim(0, 100)  # accuracy is a percentage, cap the axis at 100

# Cleaner look: remove top/right borders, add subtle gridlines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
fig.savefig("accuracy_chart.png", dpi=200)
plt.show()