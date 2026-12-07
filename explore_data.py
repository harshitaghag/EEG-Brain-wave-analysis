import pandas as pd

data = pd.read_csv("sstudent_engagement_dataset.csv")

print(data.head())
print(data.shape)
print(data.info())
print(data["Engagement_Label"].unique())

data["Engagement_Level"] = data["Engagement_Label"].map({0: "Low", 1: "Medium", 2: "High"})
print(data[["Engagement_Label", "Engagement_Level"]].head())

print(data.describe())
print(data["Engagement_Level"].mode())
print(data["Learning_Content_Type"].mode())
print(data["Difficulty_Level"].mode())
print(data["Difficulty_Level"].unique())
print(data["Learning_Content_Type"].unique())

print(data.groupby("Learning_Content_Type")["Engagement_Label"].mean())
print(data.groupby("Difficulty_Level")["Engagement_Label"].mean())

import matplotlib.pyplot as plt

content_means = data.groupby("Learning_Content_Type")["Engagement_Label"].mean()

plt.bar(content_means.index, content_means.values, color=["skyblue", "salmon", "lightgreen"])
plt.xlabel("Learning Content Type")
plt.ylabel("Average Engagement Score (0=Low, 2=High)")
plt.title("Average Engagement by Content Type")
plt.savefig("engagement_by_content.png")
plt.show()

difficulty_means = data.groupby("Difficulty_Level")["Engagement_Label"].mean()

plt.figure()
plt.bar(difficulty_means.index, difficulty_means.values, color=["lightgreen", "gold", "tomato"])
plt.xlabel("Difficulty Level")
plt.ylabel("Average Engagement Score (0=Low, 2=High)")
plt.title("Average Engagement by Difficulty Level")
plt.savefig("engagement_by_difficulty.png")
plt.show()

plt.figure()
data.groupby("Engagement_Level")[["Alpha_PSD", "Beta_PSD", "Theta_PSD"]].mean().plot(kind="bar")
plt.xlabel("Engagement Level")
plt.ylabel("Average Power (PSD)")
plt.title("Brainwave Power by Engagement Level")
plt.savefig("brainwaves_by_engagement.png")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

features = ["Delta_PSD", "Theta_PSD", "Alpha_PSD", "Beta_PSD", "Gamma_PSD",
            "Pupil_Dilation", "Blink_Rate", "Fixation_Duration", "Saccade_Velocity"]

X = data[features]
y = data["Engagement_Label"]

data_encoded = pd.get_dummies(data, columns=["Learning_Content_Type", "Difficulty_Level"])

features = ["Delta_PSD", "Theta_PSD", "Alpha_PSD", "Beta_PSD", "Gamma_PSD",
            "Pupil_Dilation", "Blink_Rate", "Fixation_Duration", "Saccade_Velocity",
            "Learning_Content_Type_Text", "Learning_Content_Type_Video", "Learning_Content_Type_Interactive",
            "Difficulty_Level_Easy", "Difficulty_Level_Medium", "Difficulty_Level_Hard"]

X = data_encoded[features]
y = data_encoded["Engagement_Label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))



importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print(importances)

plt.figure()
importances.plot(kind="barh")
plt.xlabel("Importance")
plt.title("Feature Importance for Predicting Engagement")
plt.gca().invert_yaxis()
plt.savefig("feature_importance.png")
plt.show()


#Interactive Element
import tkinter as tk
from tkinter import ttk
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load data 
data = pd.read_csv("sstudent_engagement_dataset.csv")
data["Engagement_Level"] = data["Engagement_Label"].map({0: "Low", 1: "Medium", 2: "High"})

root = tk.Tk()
root.title("Student Engagement — Interactive Explorer")
root.geometry("750x650")
root.configure(bg="#2D1B69")

title = tk.Label(root, text="Predicting Student Engagement from EEG Signals",
                  font=("Arial", 14, "bold"), bg="#2D1B69", fg="white")
title.pack(pady=15)

# Form
form_frame = tk.Frame(root, bg="#2D1B69")
form_frame.pack(pady=10)

label = tk.Label(form_frame, text="Group engagement by:", bg="#2D1B69", fg="white", font=("Arial", 11))
label.pack(side=tk.LEFT, padx=5)

options = ["Learning_Content_Type", "Difficulty_Level", "Engagement_Level", "Feature Importance (ML Model)"]
choice = ttk.Combobox(form_frame, values=options, state="readonly", width=28)
choice.set(options[0])
choice.pack(side=tk.LEFT, padx=5)

# Chart area
fig, ax = plt.subplots(figsize=(6, 4.5))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=15)

def show_feature_importance():
    data_encoded = pd.get_dummies(data, columns=["Learning_Content_Type", "Difficulty_Level"])
    features = ["Delta_PSD", "Theta_PSD", "Alpha_PSD", "Beta_PSD", "Gamma_PSD",
                "Pupil_Dilation", "Blink_Rate", "Fixation_Duration", "Saccade_Velocity",
                "Learning_Content_Type_Text", "Learning_Content_Type_Video", "Learning_Content_Type_Interactive",
                "Difficulty_Level_Easy", "Difficulty_Level_Medium", "Difficulty_Level_Hard"]

    X = data_encoded[features]
    y = data_encoded["Engagement_Label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
    ax.barh(importances.index, importances.values, color="#8878C3")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance for Predicting Engagement")

def update_chart():
    column = choice.get()
    ax.clear()

    if column == "Feature Importance (ML Model)":
        show_feature_importance()
    elif column == "Engagement_Level":
        means = data.groupby(column)[["Alpha_PSD", "Beta_PSD", "Theta_PSD"]].mean()
        means.plot(kind="bar", ax=ax)
        ax.set_ylabel("Average Brainwave Power (PSD)")
        ax.set_title("Brainwave Power by Engagement Level")
        ax.set_xlabel(column.replace("_", " "))
    else:
        means = data.groupby(column)["Engagement_Label"].mean()
        ax.bar(means.index, means.values, color=["skyblue", "salmon", "lightgreen"])
        ax.set_ylabel("Average Engagement Score (0=Low, 2=High)")
        ax.set_title(f"Average Engagement by {column.replace('_', ' ')}")
        ax.set_xlabel(column.replace("_", " "))

    fig.tight_layout()
    canvas.draw()

button = tk.Button(form_frame, text="Show Graph", bg="#F4A950", fg="#2D1B69",
                    font=("Arial", 10, "bold"), command=update_chart)
button.pack(side=tk.LEFT, padx=10)

# Show the first chart automatically
update_chart()

root.mainloop()

