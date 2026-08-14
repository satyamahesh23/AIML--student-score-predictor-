# DAY 1 PROJECT: Student Exam Score Predictor (Linear Regression)
#pipeline 
#     1. Get data
#     2. Split data (train vs test)
#     3. Choose a model
#     4. Train (fit) the model
#     5. Make predictions
#     6. Evaluate how good the predictions are
#     7. Visualize results


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)
hours_studied = np.random.uniform(1, 10, 50) 
noise=np.random.normal(0,5,50)
exam_scores = 5 * hours_studied + 20 + noise

data = pd.DataFrame({
    "Hours_Studied": hours_studied,
    "Exam_Score": exam_scores
})
 
print("First 5 rows of our dataset:")
print(data)     

     # .head() shows just the first 5 rows so we

 # Here X = hours studied, y = exam score.

x=data[["Hours_Studied"]] ## shape: (50, 1) -> 50 rows, 1 column
y = data["Exam_Score"]        # shape: (50,)   -> 50 rows (1D is fine for y)

x_train, x_test, y_train, y_test=train_test_split(x,y,
  test_size=0.2,
                                                  random_state=42                    
                           )
print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")
model=LinearRegression()
model.fit(x_train,y_train)
# After fitting, the model has learned these two numbers:
print(f"\nLearned slope (coefficient):  {model.coef_[0]:.2f}")
print(f"Learned intercept:             {model.intercept_:.2f}")

y_pred = model.predict(X_test)  # ask the trained model to predict scores
                                 # for the test hours it has never seen
mae = mean_absolute_error(y_test, y_pred)      
mse = mean_squared_error(y_test, y_pred)   
r2 = r2_score(y_test, y_pred)
print(f"\n--- Model Evaluation on Test Data ---")
print(f"Mean Absolute Error (MAE): {mae:.2f}  (avg points off)")
print(f"Mean Squared Error  (MSE): {mse:.2f}")
print(f"R-squared           (R2): {r2:.2f}  (closer to 1 = better)")         
plt.figure(figsize=(8, 6))            # create a figure, size in inches
 
# Plot ALL the original data points (training + test) as blue dots
plt.scatter(X, y, color="steelblue", label="Actual data (all students)")
 
# Plot the model's predicted line across the full range of hours,
# so we can see the straight line it learned.
hours_range = np.linspace(X["Hours_Studied"].min(), X["Hours_Studied"].max(), 100).reshape(-1, 1)
predicted_line = model.predict(hours_range)
plt.plot(hours_range, predicted_line, color="red", linewidth=2, label="Model's learned line")
 
# Highlight the test points specifically, so we can see how close the
# red line came to the real test answers.
plt.scatter(X_test, y_test, color="green", marker="x", s=100, label="Test points (unseen data)")
 
plt.title("Study Hours vs Exam Score - Linear Regression")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.legend()
plt.grid(alpha=0.3)   # light grid lines, easier to read values off the chart
 
output_path = "/mnt/user-data/outputs/day1_score_prediction_plot.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to: {output_path}")
 
 
# -----------------------------------------------------------------------
# STEP 8: USE THE MODEL ON A BRAND NEW, REAL-WORLD EXAMPLE
# -----------------------------------------------------------------------

new_hours = pd.DataFrame({"Hours_Studied": [6.5]})  # a new student who
                                                      # studied 6.5 hours
predicted_score = model.predict(new_hours)[0]
print(f"\nPrediction: A student who studies 6.5 hours is predicted to score "
      f"{predicted_score:.1f} on the exam.")
 