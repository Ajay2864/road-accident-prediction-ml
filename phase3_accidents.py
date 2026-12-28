"""Phase 3: severity classification, national forecast, hotspot validation on 2017.
Put this file in the same folder as Accident_Information.csv and Vehicle_Information.csv."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, classification_report, f1_score, recall_score, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

SEED, TRAIN_N, EVAL_N = 42, 100_000, 30_000
OUT = Path("phase3_results"); OUT.mkdir(exist_ok=True)

def save(name):
    plt.tight_layout(); plt.savefig(OUT / name, dpi=200); plt.close()

# ---------- 1. Load ----------
def read(path, wanted):
    chunks = pd.read_csv(path, encoding="latin-1", usecols=lambda c: c in wanted, chunksize=200_000,
                         low_memory=False, na_values=["NA", ""])
    return pd.concat(chunks, ignore_index=True)

# Only facts known when the accident happens (no police attendance, no casualty count)
NUM = ["Speed_limit", "Number_of_Vehicles", "Hour", "Month"]
CAT = ["Day_of_Week", "Road_Type", "1st_Road_Class", "Junction_Detail", "Light_Conditions",
       "Weather_Conditions", "Road_Surface_Conditions", "Urban_or_Rural_Area", "Vehicle_Type"]

acc = read("Accident_Information.csv",
           set(NUM + CAT + ["Accident_Index", "Accident_Severity", "Date", "Time", "Latitude", "Longitude"]))
acc["Date"] = pd.to_datetime(acc["Date"])
acc["Year"], acc["Month"] = acc.Date.dt.year, acc.Date.dt.month
acc["Hour"] = pd.to_numeric(acc["Time"].astype(str).str[:2], errors="coerce")

# ---------- 2. Severity: train 2005-2015, tune on 2016, test on 2017 ----------
def sample(df, n):
    return df.sample(min(n, len(df)), random_state=SEED)

parts = [sample(acc[acc.Year <= 2015], TRAIN_N), sample(acc[acc.Year == 2016], EVAL_N),
         sample(acc[acc.Year == 2017], EVAL_N)]
ids = set(pd.concat(parts).Accident_Index)
veh = pd.concat([c[c.Accident_Index.isin(ids)] for c in pd.read_csv(
    "Vehicle_Information.csv", encoding="latin-1", usecols=["Accident_Index", "Vehicle_Type"], chunksize=200_000)])
veh = veh.drop_duplicates("Accident_Index")   # first listed vehicle
parts = [p.merge(veh, on="Accident_Index", how="left") for p in parts]
train, val, test = parts
cat = [c for c in CAT if c in train]; num = [c for c in NUM if c in train]
print("Features used:", num + cat)

prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                           encoded_missing_value=-1), cat)])
Xtr = prep.fit_transform(train); Xva = prep.transform(val); Xte = prep.transform(test)
ytr, yva, yte = (p.Accident_Severity.values for p in parts)

def rf(weight):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight=weight,
                                  n_jobs=-1, random_state=SEED)
def gb():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=SEED)

models = {
    "Baseline (always most common)": DummyClassifier().fit(Xtr, ytr),
    "Random Forest": rf(None).fit(Xtr, ytr),
    "Random Forest + class weights": rf("balanced").fit(Xtr, ytr),
    "Gradient Boosting": gb().fit(Xtr, ytr),
    "Gradient Boosting + class weights": gb().fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr)),
}

def tune(model):
    """Find class multipliers with the best macro F1 on 2016 (never on the test year)."""
    proba, classes = model.predict_proba(Xva), model.classes_
    best = (-1, None)
    for f in [1, 2, 4, 8, 16, 32]:
        for s in [1, 1.5, 2, 3, 4, 6]:
            w = np.array([{"Fatal": f, "Serious": s}.get(c, 1) for c in classes])
            score = f1_score(yva, classes[(proba * w).argmax(1)], average="macro")
            if score > best[0]:
                best = (score, w)
    return best[1]

rows = []
def report(name, pred):
    rows.append({"model": name, "accuracy": accuracy_score(yte, pred),
                 "macro_f1": f1_score(yte, pred, average="macro"),
                 "fatal_recall": recall_score(yte, pred, labels=["Fatal"], average="macro", zero_division=0),
                 "serious_recall": recall_score(yte, pred, labels=["Serious"], average="macro", zero_division=0)})
    cm = confusion_matrix(yte, pred, labels=["Fatal", "Serious", "Slight"])
    pd.DataFrame(cm).to_csv(OUT / f"confusion_{len(rows)}.csv")
    print(name, cm.tolist(), flush=True)
    (OUT / f"report_{len(rows)}.txt").write_text(name + "\n" + classification_report(yte, pred, zero_division=0))

for name, m in models.items():
    report(name, m.predict(Xte))
    if name in ("Random Forest", "Gradient Boosting"):
        report(name + " + tuned threshold", m.classes_[(m.predict_proba(Xte) * tune(m)).argmax(1)])
# Small neural network (promised in Phase 1), with the same tuned threshold
nprep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False), cat)])
Ztr, Zva, Zte = nprep.fit_transform(train), nprep.transform(val), nprep.transform(test)
mlp = MLPClassifier((32,), alpha=1e-3, batch_size=512, max_iter=30, early_stopping=True, random_state=SEED).fit(Ztr, ytr)
Xva_keep, Xva = Xva, Zva
report("Neural network + tuned threshold", mlp.classes_[(mlp.predict_proba(Zte) * tune(mlp)).argmax(1)])
Xva = Xva_keep
table = pd.DataFrame(rows); table.to_csv(OUT / "severity.csv", index=False); print(table.round(4).to_string())
acc.Accident_Severity.value_counts().to_csv(OUT / "severity_all.csv")
acc[[c for c in NUM + CAT + ["Latitude", "Longitude"] if c in acc]].isna().sum().to_csv(OUT / "missing.csv")
table.set_index("model")[["macro_f1", "fatal_recall", "serious_recall"]].plot.barh(figsize=(8, 5))
plt.gca().invert_yaxis(); plt.ylabel(""); plt.xlabel("Score on 2017 test data"); save("fig_severity.png")
from sklearn.metrics import ConfusionMatrixDisplay
m = models["Random Forest"]
for pred, title, fn in [(models["Random Forest + class weights"].predict(Xte), "Random Forest with class weights", "fig_cm_weights.png"),
                        (m.classes_[(m.predict_proba(Xte) * tune(m)).argmax(1)], "Random Forest with tuned threshold", "fig_cm_tuned.png")]:
    ConfusionMatrixDisplay.from_predictions(yte, pred, labels=["Fatal", "Serious", "Slight"], values_format="d")
    plt.title(title, fontsize=10); save(fn)
imp = permutation_importance(models["Random Forest + class weights"], Xva[:8000], yva[:8000],
                             scoring="f1_macro", n_repeats=3, random_state=SEED)
importance = pd.Series(imp.importances_mean, index=num + cat).sort_values(ascending=False)
importance.to_csv(OUT / "feature_importance.csv"); print(importance.round(4))
importance.sort_values().plot.barh(figsize=(8, 4.5)); plt.xlabel("Drop in macro F1 when the feature is shuffled"); save("fig_importance.png")
print({"train": len(train), "validation": len(val), "test": len(test),
       "test_classes": test.Accident_Severity.value_counts().to_dict()})

# ---------- 3. National monthly forecast, test year 2017 (one month ahead) ----------
def errors(name, true, pred):
    e = np.asarray(true, float) - np.asarray(pred, float)
    return {"model": name, "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean())}

monthly = acc.set_index("Date").resample("MS").size().astype(float)
tr, te = monthly[:"2016-12-01"], monthly["2017-01-01":]
forecasts = {"Seasonal naive": monthly.shift(12)[te.index]}

from statsmodels.tsa.statespace.sarimax import SARIMAX
fit = SARIMAX(tr, order=(1, 0, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False, maxiter=1000, method="powell")
forecasts["SARIMA"] = fit.append(te, refit=False).predict(start=te.index[0], end=te.index[-1])

# LSTM learns the change compared with the same month one year earlier, scaled
import tensorflow as tf
tf.keras.utils.set_random_seed(SEED)
diff = (monthly - monthly.shift(12)).dropna()
mu, sd = diff[:"2016-12-01"].mean(), diff[:"2016-12-01"].std()
z = ((diff - mu) / sd).values
X = np.array([z[i - 12:i] for i in range(12, len(z))])[..., None]
y = z[12:]
n = len(y) - len(te)
runs = []
for seed in range(SEED, SEED + 5):          # five seeds, because one LSTM run can be lucky
    tf.keras.utils.set_random_seed(seed)
    net = tf.keras.Sequential([tf.keras.Input((12, 1)), tf.keras.layers.LSTM(16), tf.keras.layers.Dense(1)])
    net.compile(tf.keras.optimizers.Adam(0.01), "mse")
    net.fit(X[:n], y[:n], epochs=100, batch_size=16, verbose=0)
    runs.append(net.predict(X[n:], verbose=0).ravel() * sd + mu + monthly.shift(12)[te.index].values)
pd.DataFrame([errors(f"seed {i}", te, p) for i, p in enumerate(runs)]).to_csv(OUT / "lstm_seeds.csv", index=False)
forecasts["LSTM"] = np.mean(runs, axis=0)   # average of the five runs

national = pd.DataFrame([errors(k, te, v) for k, v in forecasts.items()])
national.to_csv(OUT / "national.csv", index=False); print(national.round(2))
plt.figure(figsize=(8, 3.5)); plt.plot(monthly.index, monthly.values); plt.ylabel("Accidents per month"); save("fig_monthly.png")
plt.figure(figsize=(8, 3.8)); plt.plot(te.index, te.values, "k-o", label="Observed")
for k, v in forecasts.items(): plt.plot(te.index, np.asarray(v), label=k)
plt.legend(); plt.ylabel("Accidents"); save("fig_forecast.png")

# ---------- 4. Hotspots: cells and model use data up to 2016, checked against 2017 ----------
g = acc.dropna(subset=["Latitude", "Longitude"])
g = g.assign(lat=g.Latitude.round(1), lon=g.Longitude.round(1), m=g.Date.dt.to_period("M"))
top = g[g.Year <= 2016].groupby(["lat", "lon"]).size().nlargest(100).index
counts = (g.groupby(["m", "lat", "lon"]).size().unstack(["lat", "lon"])
          .reindex(columns=top).fillna(0))

long = []
for lat, lon in top:
    s = counts[(lat, lon)]
    d = pd.DataFrame({"y": s, "lag1": s.shift(1), "lag2": s.shift(2), "lag12": s.shift(12),
                      "mean12": s.shift(1).rolling(12).mean()})
    d["month"], d["lat"], d["lon"] = s.index.month, lat, lon
    long.append(d.dropna())
long = pd.concat(long)
feats = ["lag1", "lag2", "lag12", "mean12", "month", "lat", "lon"]
a, b = long[long.index.year <= 2016], long[long.index.year == 2017].copy()
reg = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
b["pred"] = reg.fit(a[feats], a.y).predict(b[feats])

grid = pd.DataFrame([errors("Random Forest", b.y, b.pred), errors("Seasonal naive", b.y, b.lag12),
                     errors("12-month average", b.y, b.mean12)])
grid.to_csv(OUT / "grid_errors.csv", index=False); print(grid.round(2))

rank = b.groupby(["lat", "lon"])[["y", "pred", "lag12"]].sum()
actual = set(rank.y.nlargest(10).index)
hits = {"model_top10_hits": len(actual & set(rank.pred.nlargest(10).index)),
        "last_year_top10_hits": len(actual & set(rank.lag12.nlargest(10).index))}
pd.Series(hits).to_csv(OUT / "top10_hits.csv"); print(hits)
rank.sort_values("pred", ascending=False).head(10).to_csv(OUT / "top10_2017.csv")

top10 = rank.sort_values("pred", ascending=False).head(10)
labels = [f"{a:.1f}, {o:.1f}" for a, o in top10.index]
x = np.arange(10); plt.figure(figsize=(8, 3.8))
plt.bar(x - .2, top10.pred, .4, label="Predicted 2017"); plt.bar(x + .2, top10.y, .4, label="Observed 2017")
plt.xticks(x, labels, rotation=45); plt.legend(); plt.ylabel("Accidents in 2017"); save("fig_hotspots.png")
plt.figure(figsize=(6, 6)); plt.scatter(rank.index.get_level_values("lon"), rank.index.get_level_values("lat"), c=rank.pred, s=15 + rank.pred / 15, cmap="viridis")
plt.colorbar(label="Predicted accidents in 2017"); plt.xlabel("Longitude"); plt.ylabel("Latitude"); save("fig_map.png")
print("Done. Results are in", OUT)
