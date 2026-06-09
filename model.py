import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import pickle

# --- قراءة البيانات ---
df = pd.read_csv('student_data.csv')

# --- تحويل النصوص لأرقام ---
le_course = LabelEncoder()
le_took   = LabelEncoder()

df['course_type_enc'] = le_course.fit_transform(df['course_type'])
df['took_before_enc'] = df['took_before']

# --- تحديد المتغيرات ---
features = [
    'cumulative_gpa',
    'last_semester_gpa',
    'completed_courses',
    'failed_courses',
    'course_type_enc',
    'took_before_enc'
]

X = df[features]
y = df['final_grade']

# --- تقسيم البيانات 80% تدريب - 20% اختبار ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"بيانات التدريب: {len(X_train)} طالب")
print(f"بيانات الاختبار: {len(X_test)} طالب")

# --- النموذج الأول: Linear Regression ---
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_r2  = r2_score(y_test, lr_pred)

# --- النموذج الثاني: Random Forest ---
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_r2  = r2_score(y_test, rf_pred)

# --- النموذج الثالث: XGBoost ---
xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_mae = mean_absolute_error(y_test, xgb_pred)
xgb_r2  = r2_score(y_test, xgb_pred)

# --- مقارنة النماذج ---
print("\n========== مقارنة النماذج ==========")
print(f"{'النموذج':<20} {'MAE':>8} {'R2':>8}")
print("-" * 38)
print(f"{'Linear Regression':<20} {lr_mae:>8.2f} {lr_r2:>8.3f}")
print(f"{'Random Forest':<20} {rf_mae:>8.2f} {rf_r2:>8.3f}")
print(f"{'XGBoost':<20} {xgb_mae:>8.2f} {xgb_r2:>8.3f}")
print("=" * 38)
print("\nMAE = متوسط الخطأ (كلما قل كان أفضل)")
print("R2  = دقة النموذج (كلما اقترب من 1 كان أفضل)")

# --- حفظ أفضل نموذج ---
print("\nجاري حفظ أفضل نموذج (XGBoost)...")
with open('model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

with open('encoder.pkl', 'wb') as f:
    pickle.dump(le_course, f)

print("تم حفظ النموذج في model.pkl")