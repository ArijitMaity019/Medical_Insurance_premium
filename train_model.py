# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# 1) Load your dataset (edit the filename if needed)
# Expected columns (case-insensitive):
# age, sex (or gender), bmi, children, smoker, region, charges (or premium)
df = pd.read_csv("insurance.csv")  # or "Medical_Insurance.csv"

# 2) Normalize column names for consistency
cols = {c.lower(): c for c in df.columns}
def get(col, fallback=None):
    # return the actual column name matching lowercase "col"
    return cols.get(col, fallback)

# If your CSV uses "sex" and "charges" like Kaggle, this maps them
gender_col = get("gender") or get("sex")
target_col = get("premium") or get("charges")

assert gender_col is not None, "Couldn't find gender/sex column in the CSV."
assert target_col is not None, "Couldn't find premium/charges column in the CSV."

# 3) Encode exactly the same way your app does:
# Female=0, Male=1; Smoker No=0, Yes=1; Region: SE=0, SW=1, NE=2, NW=3
df["gender_num"] = df[gender_col].astype(str).str.lower().map({"female":0, "male":1})
df["smoker_num"] = df[get("smoker")].astype(str).str.lower().map({"no":0, "yes":1})

region_map = {"southeast":0, "southwest":1, "northeast":2, "northwest":3}
df["region_num"] = df[get("region")].astype(str).str.lower().map(region_map)

# 4) Build feature matrix in the SAME ORDER your app uses:
# (age, gender_num, bmi, children, smoker_num, region_num)
X = df[[get("age"), "gender_num", get("bmi"), get("children"), "smoker_num", "region_num"]].astype(float)
y = df[target_col].astype(float)

# 5) Train a simple RandomForestRegressor
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(Xtr, ytr)

# Quick sanity check
preds = model.predict(Xte)
print("R2:", round(r2_score(yte, preds), 4), "MAE:", round(mean_absolute_error(yte, preds), 2))

# 6) Save with joblib (this creates MIPML.pkl compatible with your current sklearn)
joblib.dump(model, "MIPML.pkl")
print("✅ Saved model to MIPML.pkl")
