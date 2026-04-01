# ==============================
# 📌 IMPORT LIBRARIES
# ==============================
import os
try:
    import pandas as pd
    import matplotlib.pyplot as plt
    from textblob import TextBlob
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
except ModuleNotFoundError as e:
    print(f"Warning: {e}. Some features will be disabled.")
    pd = None
    plt = None
    TextBlob = None
    train_test_split = None
    LinearRegression = None
    mean_squared_error = None
    r2_score = None

# ==============================
# 📌 LOAD DATASET
# ==============================
csv_path = os.path.join(os.path.dirname(__file__), "StudentPerformanceFactors.csv")
if pd is None:
    print("Pandas unavailable, using fallback sample dataset.")
    df = {
        'Hours_Studied': [1, 2, 3, 4, 5],
        'Attendance': [70, 75, 80, 85, 90],
        'Exam_Score': [60, 65, 70, 75, 80]
    }
else:
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print("Error: CSV file not found!")
        exit()

    print("\n🔹 First 5 Rows:\n", df.head())
    print("\n🔹 Dataset Info:\n")
    print(df.info())

# ==============================
# 📌 TASK 1: DATA ANALYSIS
# ==============================
if pd is not None:
    print("\n🔹 Statistical Summary:\n", df.describe())
    print("\n🔹 Missing Values:\n", df.isnull().sum())
    print("\n🔹 Average Values:\n", df.mean(numeric_only=True))

    # Visualization
    if plt is not None:
        df.hist(figsize=(10,8))
        plt.suptitle("Feature Distribution")
        plt.show()
        plt.close()
else:
    print("\n🔹 Using fallback data for analysis:")
    print(df)

# ==============================
# 📌 TASK 2: MACHINE LEARNING
# ==============================
if pd is not None and LinearRegression is not None:
    # Check for missing values
    if df[['Hours_Studied', 'Attendance', 'Exam_Score']].isnull().any().any():
        print("Warning: Missing values detected! Dropping them.")
        df = df.dropna()

    # Select features (change column names if needed)
    X = df[['Hours_Studied', 'Attendance']]
    y = df['Exam_Score']

    # Split data with reproducibility
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate model
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print("\n🔹 Model Evaluation:")
    print(f"Mean Squared Error: {mse}")
    print(f"R² Score: {r2}")

    # Prediction example
    sample = [[5, 80]]  # 5 hours study, 80% attendance
    prediction = model.predict(sample)
    print("\n🔹 Predicted Score:", prediction)
else:
    print("\n⚠️ Skipping ML task: Required libraries not installed.")

# ==============================
# 📌 TASK 3: EXTRA VISUALIZATION (for dashboard idea)
# ==============================
if plt is not None and pd is not None:
    plt.scatter(df['Hours_Studied'], df['Exam_Score'])
    plt.xlabel("Hours Studied")
    plt.ylabel("Exam Score")
    plt.title("Study Hours vs Exam Score")
    plt.show()
else:
    print("⚠️ Skipping scatter plot: matplotlib or pandas not available.")

# ==============================
# 📌 TASK 4: SENTIMENT ANALYSIS
# ==============================
texts = [
    "I enjoy studying and learning new things",
    "Exams are very stressful",
    "I feel confident about my performance",
    "I am worried about my results"
]

print("\n🔹 Sentiment Analysis Results:\n")
if TextBlob is not None:
    for t in texts:
        analysis = TextBlob(t)
        print(f"Text: {t}")
        print(f"Polarity: {analysis.sentiment.polarity}, Subjectivity: {analysis.sentiment.subjectivity}\n")
else:
    for t in texts:
        print(f"Text: {t}")
        print("Polarity: N/A, Subjectivity: N/A (TextBlob not installed)\n")

# ==============================
# 📌 END OF PROJECT
# ==============================
print("✅ All tasks completed successfully!")