import pandas as pd
import generate_dataset
import predict_next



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
    
    means.append(mean)
    
    