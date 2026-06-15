import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import joblib
import os

# Ensure the training data exists
if not os.path.exists("dataset.csv"):
    print("Error: dataset.csv not found in training directory!")
else:
    data = pd.read_csv("dataset.csv")

    # Features: Independent variables extracted during processing
    x = data.drop(columns='final_score')
        
    
    
    # Target: The dependent variable to be predicted
    y = data["final_score"]
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

    # Model Initialization and Training
    model = LinearRegression()
    model.fit(x_train, y_train)

    training_data_accuracy = model.predict(x_train)
    accuracy = r2_score(training_data_accuracy,y_train)
    print("Accuracy on training:",accuracy)
    testing_data_accuracy = model.predict(x_test)
    accuracy = r2_score(testing_data_accuracy,y_test)
    print("Accuracy on testing:",accuracy)


    # Save the trained model parameters to the backend
    os.makedirs("../backend", exist_ok=True)
    joblib.dump(model, "../backend/confidence_model.pkl")

    print("✅ ML Model trained via Linear Regression and saved to ../backend/")