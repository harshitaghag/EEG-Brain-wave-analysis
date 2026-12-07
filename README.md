# EEG-Brain-wave-analysis
Predicting Student Engagement from EEG Brain Signals


Project Overview

This project bridges cognitive neuroscience and data science to analyze and classify student attention levels (Low, Medium, High) using Electroencephalogram (EEG) brainwave bands and eye-tracking data. It includes exploratory data analysis, a Random Forest machine learning pipeline, and an interactive desktop GUI built with Python.

Dataset & Features

• Source: Kaggle Student Engagement Dataset (3,000 samples across 300 students).
• Physiological Signals: Delta, Theta, Alpha, Beta, and Gamma Power Spectral Density (PSD), plus eye-tracking metrics (pupil dilation, blink rate, fixation duration, saccade velocity).
• Task Context: Learning content type (Text, Video, Interactive) and difficulty level (Easy, Medium, Hard).

Key Findings

• Task Context vs. Physiology: Content format and task difficulty showed minimal effect on average engagement scores (clustering tightly around 1.0 / Medium).
• Machine Learning Classification: A Random Forest Classifier (100 trees, 80/20 train-test split) achieved 31.8% accuracy across three balanced classes—a theory-consistent result showing that static per-sample snapshots are insufficient to capture dynamic, fluctuating internal cognitive states.
• Feature Importance: Physiological measures (EEG bands and eye-tracking) contributed ~10% each to model decisions, whereas content type and difficulty contributed only ~1–1.5%.

Tools & Libraries Used

• Language: Python
• Data Analysis & Visualization: Pandas, NumPy, Matplotlib
• Machine Learning: Scikit-learn (RandomForestClassifier)
• Interactive UI: Tkinter (ttk, FigureCanvasTkAgg)

How to Run

1. Install the required libraries:bash
pip install pandas numpy matplotlib scikit-learn
Use code with caution.
2. Place sstudent_engagement_dataset.csv in the same folder as the Python script.
3. Run the script to launch the interactive explorer:bash
python your_script_name.py
Use code with caution.
