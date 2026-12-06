from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, f_oneway, zscore
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

BASE = Path(__file__).resolve().parent

# Annexure 29 (2023) lists the victim categories; Annexure II supplies earlier years.
left = pd.read_csv(BASE/"users.csv")
right = pd.read_json(BASE/"history.json")
assert (left.ped_m+left.ped_f==left.ped_total).all()
assert (left.cycle_m+left.cycle_f==left.cycle_total).all()
left["combined"] = left.ped_total + left.cycle_total
check = ["ped_total","check23"]
counts = ["ped_total","cycle_total","combined"]
cat1, cat2 = "ped_total", "cycle_total"
numerator, denominator = "cycle_total", "combined"
rate_label = "Cyclist share of both (%)"
features = ["deaths21","deaths22","injuries21","injuries22"]
target = "ped_total"

# Audit the join before computing rates. Every source row is one State/UT.
assert left.state.is_unique and right.state.is_unique
d = left.merge(right, on="state", validate="one_to_one")
assert len(d) == len(left) == len(right) == 36
assert d.select_dtypes("number").ge(0).all().all()
assert (d[check[0]] == d[check[1]]).all()
uts = {"A & N Islands", "Andaman & Nicobar Islands", "Chandigarh", "Delhi",
       "Dnh & Daman Diu", "DNH & Daman Diu", "Jammu & Kashmir",
       "Ladakh", "Lakshadweep", "Puducherry"}
d["group"] = np.where(d.state.isin(uts), "UT", "State")
assert (d.group == "UT").sum() == 8
# A zero denominator gives an undefined rate and is excluded from rate summaries.
d["rate"] = 100 * d[numerator] / d[denominator].replace(0, np.nan)
rates = d.rate.dropna()
print("Rows:", len(d), "missing raw cells:", d.isna().sum().sum() - d.rate.isna().sum())
print("National counts:", d[counts].sum().to_dict())
print("Weighted rate: %.2f%%; median local rate: %.2f%%" %
      (100 * d[numerator].sum()/d[denominator].sum(), rates.median()))
print(d.nlargest(5, numerator)[["state", numerator, "rate"]].round(2).to_string(index=False))

# Roll up counts before dividing. Pivot the two category totals by jurisdiction type.
cube = d.groupby("group")[counts].sum()
print("Roll-up and pivot:\n", cube.to_string())
print("Slice/dice:", d.loc[(d.group=="State") & (d.rate>rates.median()),
                           "state"].sort_values().tolist())
print("Drill-down, Haryana:", d.loc[d.state=="Haryana", counts].to_dict("records"))
chi = chi2_contingency(cube[[cat1, cat2]].to_numpy())
print("Composition chi-square %.2f, df %d" % (chi.statistic, chi.dof),
      "p < 0.001" if chi.pvalue < .001 else "p = %.3f" % chi.pvalue)
groups = [g.rate.dropna() for _, g in d.groupby("group")]
anova = f_oneway(*groups)
print("State/UT rate ANOVA F %.3f, p %.3g" % (anova.statistic, anova.pvalue))

# Diagnostic flags preserve extreme jurisdictions for subsequent analysis.
q1, q3 = rates.quantile([.25, .75])
iqr = q3-q1
print("Outlier counts: IQR", sum((rates<q1-1.5*iqr)|(rates>q3+1.5*iqr)),
      "Z-score", sum(abs(zscore(rates))>3))
bins = pd.qcut(rates, 4, duplicates="drop")
print("Quartile bin means:", rates.groupby(bins, observed=True).mean().round(2).tolist())
print("Pearson r (count pair):", round(d[cat1].corr(d[cat2]),3))

# Hold out entire jurisdictions; fitting and imputation use training rows only.
train, test = train_test_split(d, test_size=.25, random_state=28, stratify=d.group)
X, y = train[features], train[target]
print("Training/test:", len(train), len(test))
# Mask one known training entry per trial to compare four missing-value methods.
for name, imp in [("Mean", SimpleImputer()), ("Median", SimpleImputer(strategy="median")),
                  ("kNN", KNNImputer(n_neighbors=3)),
                  ("Regression", IterativeImputer(random_state=28))]:
    errors = []
    for row in range(0, len(X), 3):
        masked = X.astype(float).copy()
        actual = masked.iloc[row, 0]
        masked.iloc[row, 0] = np.nan
        errors.append(abs(imp.fit_transform(masked)[row, 0] - actual))
    print(name, "masked training MAE:", round(np.mean(errors), 2))
model = make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                      LinearRegression())
model.fit(X, y)
pred = np.maximum(model.predict(test[features]), 0)
print("Holdout MAE %.1f; training-median baseline %.1f" %
      (mean_absolute_error(test[target], pred),
       mean_absolute_error(test[target], np.repeat(y.median(), len(test)))))

# Reduce correlated features, summarize training jurisdictions and learn split points.
scaled = RobustScaler().fit_transform(np.log1p(X))
pca = PCA(n_components=1).fit(scaled)
km = KMeans(n_clusters=3, random_state=28, n_init=10).fit(scaled)
print("PC1 variance share %.3f; cluster sizes" % pca.explained_variance_ratio_[0],
      np.bincount(km.labels_).tolist())
tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=4, random_state=28)
tree.fit(X.iloc[:, [0]], y)
print("Supervised cut points:", np.sort(tree.tree_.threshold[tree.tree_.feature>=0]).round(1))
# A two-cell Haar transform separates a level and a contrast in each category pair.
level = (d[cat1]+d[cat2])/np.sqrt(2)
detail = (d[cat1]-d[cat2])/np.sqrt(2)
assert np.allclose((level+detail)/np.sqrt(2), d[cat1])
print("Median Haar contrast:", round(detail.median(), 1))

# Plot the census of jurisdictions. Direct labels keep units visible on the printout.
fig, ax = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
ax = ax.ravel()
ax[0].hist(rates, bins=9, color="#267675")
ax[0].set(xlabel=rate_label, ylabel="Jurisdictions", title="Distribution")
ax[1].step(np.sort(rates), np.arange(1,len(rates)+1)/len(rates), where="post")
ax[1].set(xlabel=rate_label, ylabel="Cumulative fraction", title="Empirical distribution")
ax[2].boxplot(groups, tick_labels=["State","UT"])
ax[2].set(ylabel=rate_label, title="Spread by group")
ax[3].violinplot(groups, showmedians=True)
ax[3].set(xticks=[1,2], xticklabels=["State","UT"], ylabel=rate_label, title="Density")
ax[4].scatter(d[cat1], d[cat2], s=20, color="#267675")
ax[4].set(xlabel=cat1, ylabel=cat2, title="Category counts")
top = d.nlargest(5, numerator).sort_values(numerator)
ax[5].barh(top.state, top[numerator], color="#405e87")
ax[5].set(xlabel=numerator, title="Largest reported counts")
for axis in ax:
    axis.spines[["right","top"]].set_visible(False)
fig.savefig(BASE/"dashboard.png", dpi=300)
fig.savefig(BASE/"dashboard.svg")
d.to_csv(BASE/"joined.csv", index=False)
