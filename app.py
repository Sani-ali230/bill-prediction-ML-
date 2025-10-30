import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox

# Dataset
units = np.array([
    120,135,150,200,250,300,330,310,270,220,180,140,
    130,145,165,210,270,320,350,330,285,235,190,150,
    140,155,175,225,285,340,370,350,300,250,205,160
])
bill = np.array([
    1600,1800,2000,2600,3200,3800,4200,3900,3400,2800,2300,1850,
    1750,1950,2150,2700,3400,4000,4400,4100,3600,2950,2450,2000,
    1900,2100,2300,2900,3600,4300,4700,4400,3800,3200,2650,2100
])

X = units.reshape(-1,1)
y = bill

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.30,random_state=42)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test) * 100
print(f"Model Accuracy: {accuracy:.2f}%")

# GUI App
root = tk.Tk()
root.title("Electricity Bill Predictor")
root.geometry("380x300")

label = tk.Label(root, text="Enter Units Consumed", font=("Arial",14))
label.pack(pady=10)

entry = tk.Entry(root, font=("Arial",14))
entry.pack(pady=10)

result = tk.Label(root, text="", font=("Arial",14))
result.pack(pady=10)

def predict():
    try:
        u = float(entry.get())
        b = model.predict([[u]])[0]
        result.config(text=f"Estimated Bill: Rs {b:.2f}", fg="green")
    except:
        messagebox.showerror("Error","Enter valid number")

def show_graph():
    plt.scatter(X,y,color="blue",label="Actual Data")
    plt.plot(X, model.predict(X),label="Prediction Line")
    plt.xlabel("Units")
    plt.ylabel("Bill (Rs)")
    plt.title("Electricity Bill Prediction Model")
    plt.legend()
    plt.show()

tk.Button(root,text="Predict Bill",command=predict,bg="yellow").pack(pady=10)
tk.Button(root,text="Show Graph",command=show_graph,bg="lightblue").pack(pady=5)

root.mainloop()
