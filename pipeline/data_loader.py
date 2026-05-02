"""
pipeline/data_loader.py
=======================
Connects to the Laravel MySQL database and loads all student data
needed for training and prediction.

Tables read:
    - student_profiles     — demographics, entry grades, status
    - cgpa_records         — semester-by-semester GPA history
    - semester_records     — course-level grades per semester
    - users                — student names
    - programmes           — programme names
"""

import pandas as pd
from sqlalchemy import create_engine, text
from config import DATABASE_URL


def get_engine():
    """Create and return a SQLAlchemy engine."""
    return create_engine(DATABASE_URL)


def load_students() -> pd.DataFrame:
    """
    Load all student profiles joined with their user account.

    Returns one row per student with:
        student_id, name, index_number, gender, aggregate_score,
        entry_qualification, residential_status, sponsorship_type,
        region_of_origin, current_level, academic_year,
        enrollment_year, status, programme_name, degree_type
    """
    query = """
        SELECT
            sp.id                AS student_id,
            u.name               AS name,
            sp.index_number,
            sp.gender,
            sp.aggregate_score,
            sp.entry_qualification,
            sp.residential_status,
            sp.sponsorship_type,
            sp.region_of_origin,
            sp.current_level,
            sp.academic_year,
            sp.enrollment_year,
            sp.status,
            p.name               AS programme_name,
            p.degree_type
        FROM student_profiles sp
        JOIN users u         ON u.id  = sp.user_id
        JOIN programmes p    ON p.id  = sp.programme_id
        ORDER BY sp.id
    """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    print(f"[DataLoader] Loaded {len(df)} students")
    return df


def load_cgpa_records() -> pd.DataFrame:
    """
    Load all CGPA records ordered chronologically per student.

    Returns one row per student per semester with:
        student_id, academic_year, semester, level,
        semester_gpa, cumulative_gpa, credits_attempted,
        credits_earned, courses_passed, courses_failed,
        academic_standing
    """
    query = """
        SELECT
            student_id,
            academic_year,
            semester,
            level,
            semester_gpa,
            cumulative_gpa,
            credits_attempted,
            credits_earned,
            courses_passed,
            courses_failed,
            academic_standing
        FROM cgpa_records
        ORDER BY student_id, academic_year, semester
    """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    print(f"[DataLoader] Loaded {len(df)} CGPA records")
    return df


def load_semester_records() -> pd.DataFrame:
    """
    Load all semester grade records joined with course info.

    Returns one row per student per course per semester with:
        student_id, course_id, course_code, course_name,
        academic_year, semester, level,
        continuous_assessment, exam_score, total_score,
        grade, grade_point, credit_hours, weighted_grade_point
    """
    query = """
        SELECT
            sr.student_id,
            sr.course_id,
            c.code          AS course_code,
            c.name          AS course_name,
            sr.academic_year,
            sr.semester,
            sr.level,
            sr.continuous_assessment,
            sr.exam_score,
            sr.total_score,
            sr.grade,
            sr.grade_point,
            sr.credit_hours,
            sr.weighted_grade_point
        FROM semester_records sr
        JOIN courses c ON c.id = sr.course_id
        ORDER BY sr.student_id, sr.academic_year, sr.semester
    """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    print(f"[DataLoader] Loaded {len(df)} semester records")
    return df


def load_all() -> dict:
    """
    Load all tables at once and return as a dictionary.

    Usage:
        from pipeline.data_loader import load_all
        data = load_all()
        students = data['students']
        cgpa     = data['cgpa']
        semesters = data['semesters']
    """
    print("[DataLoader] Loading all data from database...")
    return {
        "students":  load_students(),
        "cgpa":      load_cgpa_records(),
        "semesters": load_semester_records(),
    }


def load_student_for_prediction(student_id: int) -> dict:
    """
    Load data for a single student — used by the FastAPI
    prediction endpoint when Laravel requests a prediction.

    Returns:
        {
            'student':   single-row DataFrame,
            'cgpa':      all CGPA records for this student,
            'semesters': all semester records for this student
        }
    """
    engine = get_engine()

    student_query = """
        SELECT
            sp.id                AS student_id,
            u.name               AS name,
            sp.index_number,
            sp.gender,
            sp.aggregate_score,
            sp.entry_qualification,
            sp.residential_status,
            sp.sponsorship_type,
            sp.current_level,
            sp.academic_year,
            sp.enrollment_year,
            sp.status
        FROM student_profiles sp
        JOIN users u ON u.id = sp.user_id
        WHERE sp.id = :student_id
    """

    cgpa_query = """
        SELECT *
        FROM cgpa_records
        WHERE student_id = :student_id
        ORDER BY academic_year, semester
    """

    semester_query = """
        SELECT *
        FROM semester_records
        WHERE student_id = :student_id
        ORDER BY academic_year, semester
    """

    with engine.connect() as conn:
        student  = pd.read_sql(text(student_query),  conn, params={"student_id": student_id})
        cgpa     = pd.read_sql(text(cgpa_query),     conn, params={"student_id": student_id})
        semesters = pd.read_sql(text(semester_query), conn, params={"student_id": student_id})

    if student.empty:
        raise ValueError(f"Student with id {student_id} not found in database.")

    return {
        "student":   student,
        "cgpa":      cgpa,
        "semesters": semesters,
    }


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing database connection...")
    try:
        data = load_all()
        print()
        print("=== Summary ===")
        print(f"Students:         {len(data['students'])}")
        print(f"CGPA records:     {len(data['cgpa'])}")
        print(f"Semester records: {len(data['semesters'])}")
        print()
        print("=== Sample Student ===")
        print(data['students'].iloc[0])
        print()
        print("=== Sample CGPA Records ===")
        sample_sid = data['cgpa']['student_id'].iloc[0]
        print(data['cgpa'][data['cgpa']['student_id'] == sample_sid])
        print()
        print("Connection successful!")
    except Exception as e:
        print(f"Connection failed: {e}")
        print("Check your .env file and make sure MySQL is running.")