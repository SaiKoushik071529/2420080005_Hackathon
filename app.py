import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Sepsis AI System", layout="wide")

st.title("🏥 AI Early Sepsis Prediction System")
st.markdown("### Intelligent Healthcare Decision Support System")

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("sepsis.csv")
st.success("✅ Dataset Loaded Successfully")

# ===============================
# CLEAN DATA SAFELY
# ===============================
df = df.replace("None", pd.NA)
df = df.apply(pd.to_numeric, errors='coerce')

# Drop columns with too many missing values
df = df.dropna(axis=1, thresh=len(df)*0.3)

# Fill remaining missing
df.fillna(df.mean(), inplace=True)

# ===============================
# KEEP IMPORTANT FEATURES ONLY
# ===============================
important_cols = ['HR', 'Temp', 'Resp']

for col in important_cols:
    if col not in df.columns:
        st.error(f"{col} column missing in dataset!")
        st.stop()

df = df[important_cols]

# ===============================
# CREATE TARGET
# ===============================
df['SepsisLabel'] = (
    (df['HR'] > 100) |
    (df['Temp'] > 38) |
    (df['Resp'] > 22)
).astype(int)

# ===============================
# FEATURES & TARGET
# ===============================
X = df[['HR', 'Temp', 'Resp']]
y = df['SepsisLabel']

# ===============================
# TRAIN MODEL
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# ===============================
# ACCURACY
# ===============================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.success(f"🎯 Model Accuracy: {acc:.2f}")

# ===============================
# INPUT UI (FORCED)
# ===============================
st.header("🧾 Enter Patient Details")

hr = st.slider("Heart Rate", 40, 150, 80)
temp = st.slider("Temperature", 30, 45, 37)
resp = st.slider("Respiratory Rate", 10, 40, 16)

input_df = pd.DataFrame({
    'HR': [hr],
    'Temp': [temp],
    'Resp': [resp]
})

# ===============================
# PREDICTION
# ===============================
if st.button("🔮 Predict Sepsis Risk"):

    pred = model.predict(input_df)[0]

    if pred == 1:
        st.error("⚠ HIGH RISK OF SEPSIS")
    else:
        st.success("✅ LOW RISK")

    # Risk level
    risk_score = 0
    if hr > 100: risk_score += 1
    if temp > 38: risk_score += 1
    if resp > 22: risk_score += 1

    if risk_score == 0:
        st.info("Risk Level: Low")
    elif risk_score == 1:
        st.warning("Risk Level: Medium")
    else:
        st.error("Risk Level: High")

# ===============================
# VISUAL
# ===============================
st.subheader("📊 Data Visualization")
st.line_chart(df)