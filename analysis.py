import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('student_data.csv')

print("Data shape:", df.shape)
print("\nStatistics:")
print(df.describe().round(2))

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1 - Final Grade Distribution
axes[0,0].hist(df['final_grade'], bins=30, color='steelblue', edgecolor='white')
axes[0,0].set_title('Final Grade Distribution')
axes[0,0].set_xlabel('Grade')
axes[0,0].set_ylabel('Students Count')

# 2 - Cumulative GPA vs Grade
axes[0,1].scatter(df['cumulative_gpa'], df['final_grade'], alpha=0.4, color='green')
axes[0,1].set_title('Cumulative GPA vs Grade')
axes[0,1].set_xlabel('Cumulative GPA %')
axes[0,1].set_ylabel('Final Grade')

# 3 - Last Semester GPA vs Grade
axes[0,2].scatter(df['last_semester_gpa'], df['final_grade'], alpha=0.4, color='orange')
axes[0,2].set_title('Last Semester GPA vs Grade')
axes[0,2].set_xlabel('Last Semester GPA %')
axes[0,2].set_ylabel('Final Grade')

# 4 - Failed Courses vs Grade
axes[1,0].scatter(df['failed_courses'], df['final_grade'], alpha=0.4, color='red')
axes[1,0].set_title('Failed Courses vs Grade')
axes[1,0].set_xlabel('Number of Failed Courses')
axes[1,0].set_ylabel('Final Grade')

# 5 - Course Type vs Grade
course_types = df['course_type'].unique()
groups = [df[df['course_type']==t]['final_grade'].values for t in course_types]
axes[1,1].boxplot(groups, labels=course_types)
axes[1,1].set_title('Course Type vs Grade')
axes[1,1].set_xlabel('Course Type')
axes[1,1].set_ylabel('Final Grade')

# 6 - Took Before vs Grade
groups2 = [df[df['took_before']==0]['final_grade'].values,
           df[df['took_before']==1]['final_grade'].values]
axes[1,2].boxplot(groups2, labels=['First Time', 'Repeated'])
axes[1,2].set_title('Took Before vs Grade')
axes[1,2].set_ylabel('Final Grade')

plt.tight_layout()
plt.savefig('analysis_charts.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nCharts saved in analysis_charts.png")