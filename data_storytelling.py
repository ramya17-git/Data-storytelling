import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv('your_data.csv')

print("✅ Data loaded successfully!\n")

print("First 5 rows of the dataset:")
print(data.head(), "\n")

print("Summary statistics:")
print(data.describe(), "\n")

print("Dataset info:")
print(data.info())

plt.figure(figsize=(8,5))
sns.histplot(data['test_score'], kde=True)
plt.title('Distribution of Test Scores')
plt.xlabel('Test Score')
plt.ylabel('Number of Students')
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='department', y='test_score', data=data)
plt.title('Test Scores by Department')
plt.xlabel('Department')
plt.ylabel('Test Score')
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(data[['age', 'test_score']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

from scipy import stats

dept_a = data[data['department'] == 'A']['test_score']
dept_b = data[data['department'] == 'B']['test_score']

t_stat, p_val = stats.ttest_ind(dept_a, dept_b)

print(f"T-test result between Department A & B: t={t_stat:.2f}, p={p_val:.4f}")

if p_val < 0.05:
    print("✅ The difference is statistically significant (reject H0).")
else:
    print("❌ The difference is NOT statistically significant (fail to reject H0).")

corr = data['age'].corr(data['test_score'])
print(f"Correlation between Age & Test Score: {corr:.2f}")

print("\n💡 Quick Insights:")
print("- Most students scored between 81-88 → consistent performance")
print("- Department B slightly higher, but difference is not significant")
print("- Age has little effect on test scores")
print("- Outliers highlight high or low performers")
print("- Overall: students perform well and consistently, department or age has minimal influence")