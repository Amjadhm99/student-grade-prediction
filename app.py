import streamlit as st
import pandas as pd
import numpy as np
import pickle

# تحميل النموذج
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('encoder.pkl', 'rb') as f:
    le_course = pickle.load(f)

st.title("نظام التنبؤ بدرجة الطالب")
st.markdown("أدخل بيانات الطالب للحصول على الدرجة المتوقعة")
st.divider()

col1, col2 = st.columns(2)

with col1:
    gpa_scale = st.selectbox("نظام المعدل التراكمي", options=['من 4', 'من 5'])
    max_gpa = 4.0 if gpa_scale == 'من 4' else 5.0

    cumulative_gpa_raw = st.number_input(
        f"المعدل التراكمي (من {int(max_gpa)})",
        min_value=0.0, max_value=max_gpa, value=max_gpa*0.75, step=0.01
    )

    last_gpa_scale = st.selectbox("نظام معدل آخر فصل", options=['من 4', 'من 5'])
    max_last = 4.0 if last_gpa_scale == 'من 4' else 5.0

    last_semester_gpa_raw = st.number_input(
        f"معدل آخر فصل (من {int(max_last)})",
        min_value=0.0, max_value=max_last, value=max_last*0.75, step=0.01
    )

with col2:
    completed_courses = st.number_input(
        "عدد المواد المكتملة",
        min_value=0, max_value=200, value=20
    )
    failed_courses = st.number_input(
        "عدد المواد الراسب فيها",
        min_value=0, max_value=20, value=0
    )
    course_type = st.selectbox(
        "نوع المادة",
        options=['إجبارية', 'متطلب', 'اختيارية']
    )
    took_before = st.selectbox(
        "هل أخذ المادة من قبل؟",
        options=['لا', 'نعم']
    )

st.divider()

if st.button("احسب الدرجة المتوقعة", type="primary"):

    # تحويل المعدل لنسبة مئوية تلقائياً
    cumulative_gpa = (cumulative_gpa_raw / max_gpa) * 100
    last_semester_gpa = (last_semester_gpa_raw / max_last) * 100

    course_type_enc = le_course.transform([course_type])[0]
    took_before_enc = 1 if took_before == 'نعم' else 0

    input_data = pd.DataFrame({
        'cumulative_gpa'    : [cumulative_gpa],
        'last_semester_gpa' : [last_semester_gpa],
        'completed_courses' : [completed_courses],
        'failed_courses'    : [failed_courses],
        'course_type_enc'   : [course_type_enc],
        'took_before_enc'   : [took_before_enc]
    })

    prediction = model.predict(input_data)[0]
    prediction = round(float(prediction), 1)

    st.divider()
    st.subheader("النتيجة")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.metric("الدرجة المتوقعة", f"{prediction} / 100")

    with col_b:
        if prediction >= 90:
            level = "ممتاز 🟢"
        elif prediction >= 80:
            level = "جيد جداً 🟢"
        elif prediction >= 70:
            level = "جيد 🟡"
        elif prediction >= 60:
            level = "مقبول 🟠"
        else:
            level = "ضعيف 🔴"
        st.metric("المستوى", level)

    with col_c:
        risk = "منخفضة" if prediction >= 70 else "مرتفعة"
        st.metric("نسبة المخاطرة", risk)

    st.divider()
    if prediction < 60:
        st.error("⚠️ الطالب بحاجة لدعم أكاديمي عاجل")
    elif prediction < 70:
        st.warning("📚 يُنصح بمتابعة الطالب أكاديمياً")
    else:
        st.success("✅ أداء الطالب متوقع أن يكون جيداً")