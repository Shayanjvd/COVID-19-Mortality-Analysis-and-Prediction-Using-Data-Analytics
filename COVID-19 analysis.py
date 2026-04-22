

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ============================================================
# LOAD & PREPROCESS
# ============================================================

df = pd.read_csv("C:/Users/lenovo/Downloads/Provisional_COVID-19_Death_Counts_by_Week_Ending_Date_and_State.csv")

df = df.replace('', np.nan)

numeric_cols = ['COVID-19 Deaths', 'Total Deaths', 'Pneumonia Deaths',
                'Influenza Deaths', 'Pneumonia and COVID-19 Deaths']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())

df['Week Ending Date'] = pd.to_datetime(df['Week Ending Date'], errors='coerce')
df['Year']  = df['Week Ending Date'].dt.year
df['Month'] = df['Week Ending Date'].dt.month

def get_season(m):
    if m in [12, 1, 2]: return 'Winter'
    elif m in [3, 4, 5]: return 'Spring'
    elif m in [6, 7, 8]: return 'Summer'
    else: return 'Fall'

df['Season'] = df['Month'].apply(get_season)
df['COVID_Pct'] = (df['COVID-19 Deaths'] / df['Total Deaths']) * 100

# Filter weekly data only
weekly = df[df['Group'] == 'By Week'].copy()
us     = weekly[weekly['State'] == 'United States'].sort_values('Week Ending Date')
states = weekly[weekly['State'] != 'United States'].copy()

print("Rows:", len(df), "| Weekly US rows:", len(us), "| State rows:", len(states))
print("Years:", sorted(weekly['Year'].dropna().unique().astype(int)))
print("Missing values (numeric):", df[numeric_cols].isnull().sum().sum())

# ============================================================
# OBJECTIVE 1 – LINE CHART: Weekly COVID Deaths Over Time (US)
# ============================================================

plt.figure(figsize=(13, 5))
plt.plot(us['Week Ending Date'], us['COVID-19 Deaths'], color='crimson', lw=2)
plt.fill_between(us['Week Ending Date'], us['COVID-19 Deaths'], alpha=0.2, color='crimson')
plt.title('Obj 1: US Weekly COVID-19 Deaths Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Date'); plt.ylabel('Deaths')
plt.xticks(rotation=45); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('obj1_line_chart.png', dpi=150)
plt.show()
print(f"Peak: {int(us['COVID-19 Deaths'].max()):,} deaths on "
      f"{us.loc[us['COVID-19 Deaths'].idxmax(), 'Week Ending Date'].strftime('%b %d, %Y')}")

# ============================================================
# OBJECTIVE 2 – BAR CHART: Top 10 States by Total COVID Deaths
# ============================================================

top10 = (states.groupby('State')['COVID-19 Deaths']
               .sum().sort_values(ascending=False).head(10))

plt.figure(figsize=(11, 6))
colors = plt.cm.Reds(np.linspace(0.4, 0.9, 10))
bars = plt.barh(top10.index[::-1], top10.values[::-1], color=colors[::-1], edgecolor='black')
for bar, val in zip(bars, top10.values[::-1]):
    plt.text(val + 1000, bar.get_y() + bar.get_height()/2,
             f'{int(val):,}', va='center', fontsize=9)
plt.title('Obj 2: Top 10 States by Total COVID-19 Deaths', fontsize=14, fontweight='bold')
plt.xlabel('Total COVID-19 Deaths'); plt.tight_layout()
plt.savefig('obj2_bar_chart.png', dpi=150)
plt.show()

# ============================================================
# OBJECTIVE 3 – SCATTER PLOT: COVID vs Pneumonia Deaths
# ============================================================

corr = states['COVID-19 Deaths'].corr(states['Pneumonia Deaths'])
plt.figure(figsize=(9, 6))
plt.scatter(states['Pneumonia Deaths'], states['COVID-19 Deaths'],
            alpha=0.3, color='teal', s=20, edgecolors='none')
z = np.polyfit(states['Pneumonia Deaths'].dropna(), states['COVID-19 Deaths'].dropna(), 1)
x_range = np.linspace(states['Pneumonia Deaths'].min(), states['Pneumonia Deaths'].max(), 200)
plt.plot(x_range, np.poly1d(z)(x_range), 'r-', lw=2, label=f'Trend line')
plt.title(f'Obj 3: COVID-19 vs Pneumonia Deaths  (r = {corr:.3f})', fontsize=14, fontweight='bold')
plt.xlabel('Pneumonia Deaths'); plt.ylabel('COVID-19 Deaths')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('obj3_scatter.png', dpi=150)
plt.show()
print(f"Correlation: {corr:.4f} ({'Strong' if abs(corr)>0.7 else 'Moderate'})")

# ============================================================
# OBJECTIVE 4 – HISTOGRAM: COVID Death % Distribution
# ============================================================

pct = states['COVID_Pct'].dropna()
pct = pct[pct <= 50]
plt.figure(figsize=(10, 5))
plt.hist(pct, bins=40, color='steelblue', edgecolor='black', alpha=0.75)
plt.axvline(pct.mean(),   color='red',   linestyle='--', lw=2, label=f'Mean  {pct.mean():.1f}%')
plt.axvline(pct.median(), color='green', linestyle='--', lw=2, label=f'Median {pct.median():.1f}%')
plt.title('Obj 4: Distribution of COVID Death % of Total Deaths', fontsize=14, fontweight='bold')
plt.xlabel('COVID-19 Deaths (% of Total)'); plt.ylabel('Frequency')
plt.legend(); plt.grid(alpha=0.3, axis='y'); plt.tight_layout()
plt.savefig('obj4_histogram.png', dpi=150)
plt.show()
print(f"Mean: {pct.mean():.2f}%  |  Median: {pct.median():.2f}%  |  Skewness: {pct.skew():.3f}")

# ============================================================
# OBJECTIVE 5 – BOX PLOT: COVID Deaths by Season
# ============================================================

order  = ['Winter', 'Spring', 'Summer', 'Fall']
colors = ['lightblue', 'lightgreen', 'lightyellow', 'navajowhite']
plt.figure(figsize=(9, 6))
bp = plt.boxplot([states[states['Season']==s]['COVID-19 Deaths'].dropna() for s in order],
                  labels=order, patch_artist=True, showfliers=False)
for patch, c in zip(bp['boxes'], colors):
    patch.set_facecolor(c)
plt.title('Obj 5: COVID-19 Deaths by Season', fontsize=14, fontweight='bold')
plt.ylabel('Weekly COVID-19 Deaths'); plt.grid(alpha=0.3, axis='y'); plt.tight_layout()
plt.savefig('obj5_boxplot.png', dpi=150)
plt.show()

for s in order:
    med = states[states['Season']==s]['COVID-19 Deaths'].median()
    print(f"  {s:7s} median: {med:.0f}")

# ============================================================
# SIMPLE STATISTICAL SCORES
# ============================================================

print("\n" + "="*55)
print("STATISTICAL SUMMARY")
print("="*55)

desc = states[['COVID-19 Deaths','Total Deaths','Pneumonia Deaths','Influenza Deaths']].describe()
print(desc.round(1))

# T-test: Winter vs Summer
winter = states[states['Season']=='Winter']['COVID-19 Deaths'].dropna()
summer = states[states['Season']=='Summer']['COVID-19 Deaths'].dropna()
t, p   = stats.ttest_ind(winter, summer)
print(f"\nT-test (Winter vs Summer):  t={t:.3f},  p={p:.2e}")
print("→ Significant difference" if p < 0.05 else "→ No significant difference")

# Pearson correlation
r, p_r = stats.pearsonr(states['COVID-19 Deaths'].dropna(),
                        states['Pneumonia Deaths'].dropna())
print(f"\nPearson r (COVID vs Pneumonia): {r:.4f}  (p={p_r:.2e})")

# Shapiro-Wilk normality
sample = states['COVID-19 Deaths'].dropna().sample(500, random_state=1)
sw, p_sw = stats.shapiro(sample)
print(f"\nShapiro-Wilk normality test: W={sw:.4f},  p={p_sw:.2e}")
print("→ NOT normally distributed" if p_sw < 0.05 else "→ Normally distributed")

print("\nDone! Charts saved: obj1–obj5 + statistical summary printed above.")
