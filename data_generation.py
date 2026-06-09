import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

# --- المعدلات ---
gpa_scale = np.random.choice([4, 5], n)
cumulative_gpa_raw = np.where(
    gpa_scale == 4,
    np.random.normal(2.8, 0.6, n).clip(1.0, 4.0),
    np.random.normal(3.5, 0.7, n).clip(1.0, 5.0)
)
cumulative_gpa = np.where(
    gpa_scale == 4,
    (cumulative_gpa_raw / 4) * 100,
    (cumulative_gpa_raw / 5) * 100
)

last_semester_gpa_raw = np.where(
    gpa_scale == 4,
    np.random.normal(2.7, 0.7, n).clip(1.0, 4.0),
    np.random.normal(3.3, 0.8, n).clip(1.0, 5.0)
)
last_semester_gpa = np.where(
    gpa_scale == 4,
    (last_semester_gpa_raw / 4) * 100,
    (last_semester_gpa_raw / 5) * 100
)

# --- بقية البيانات ---
completed_courses = np.random.randint(0, 120, n)
failed_courses    = np.random.randint(0, 8, n)
course_type       = np.random.choice(['إجبارية', 'متطلب', 'اختيارية'], n)
took_before       = np.random.choice([0, 1], n, p=[0.8, 0.2])

# --- بناء الدرجة ---
noise = np.random.normal(0, 5, n)

course_type_effect = np.where(
    course_type == 'اختيارية', 3,
    np.where(course_type == 'إجبارية', -2, 0)
)

took_before_effect = took_before * -5

# نقطة البداية 35 عشان المتوسط يطلع بين 65-75
final_grade = (
    35                        +
    cumulative_gpa    * 0.35 +
    last_semester_gpa * 0.25 +
    completed_courses * 0.02 +
    failed_courses    * -1.5 +
    course_type_effect        +
    took_before_effect        +
    noise
).clip(0, 100)

# --- تجميع البيانات ---
df = pd.DataFrame({
    'cumulative_gpa'    : np.round(cumulative_gpa, 1),
    'last_semester_gpa' : np.round(last_semester_gpa, 1),
    'completed_courses' : completed_courses,
    'failed_courses'    : failed_courses,
    'course_type'       : course_type,
    'took_before'       : took_before,
    'final_grade'       : np.round(final_grade, 1)
})

df.to_csv('student_data.csv', index=False)

print("تم إنشاء البيانات بنجاح!")
print(f"عدد الطلاب: {len(df)}")
print(f"\nتوزيع الدرجات:")
print(f"  المتوسط : {df['final_grade'].mean():.1f}")
print(f"  الأدنى  : {df['final_grade'].min():.1f}")
print(f"  الأعلى  : {df['final_grade'].max():.1f}")
print(f"  60-90   : {((df['final_grade']>=60) & (df['final_grade']<=90)).sum()} طالب")
print(f"\nأول 5 طلاب:")
print(df.head())
