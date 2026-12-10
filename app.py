"""Student Performance Analytics and Management System
Run with:  streamlit run app.py
Uses: NumPy, pandas, matplotlib, SQLite, Streamlit. Dataset: StudentPerformanceFactors.csv only.
"""
import io
import os
import sqlite3
import uuid

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "StudentPerformanceFactors.csv")
DB_PATH = os.path.join(BASE_DIR, "student_performance.db")

st.set_page_config(page_title="Student Performance Analytics and Management System", layout="wide")


# ----------------------------------------------------------------------------
# Warm visual theme (styling only)
# ----------------------------------------------------------------------------
WARM = ["#D9622B", "#F2A541", "#C0392B", "#8C5A3C", "#E8C07D"]
plt.rcParams.update({
    "figure.facecolor": "#FFF8F0", "axes.facecolor": "#FFFDF9", "axes.edgecolor": "#C9A98B",
    "axes.labelcolor": "#3B2418", "axes.titlecolor": "#3B2418", "axes.titleweight": "bold",
    "axes.titlesize": 13, "xtick.color": "#5A3A28", "ytick.color": "#5A3A28",
    "text.color": "#3B2418", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#F0DCC6", "grid.linestyle": "--", "axes.axisbelow": True,
    "axes.prop_cycle": plt.cycler(color=WARM),
})
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #FFF3E3 0%, #FFF8F0 280px); }
    h1 { background: linear-gradient(90deg, #C0392B, #E67E22, #F2A541);
         -webkit-background-clip: text; -webkit-text-fill-color: transparent;
         font-weight: 800 !important; letter-spacing: -0.5px; padding-bottom: .2rem; }
    h2, h3 { color: #8C3B1A !important; font-weight: 700 !important; }
    [data-testid="stSidebar"] { background: #FDEBD7; border-right: 1px solid #F0CDA6; }
    [data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #F5D9B8; border-left: 5px solid #E67E22;
         border-radius: 14px; padding: 14px 16px; box-shadow: 0 3px 10px rgba(192,100,40,.12); }
    [data-testid="stMetricValue"] { color: #C0392B; font-weight: 800; }
    [data-testid="stMetricLabel"] { color: #7A4A2E; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: 2px solid #F5D9B8; }
    .stTabs button[data-baseweb="tab"] { background: #FDEBD7; border-radius: 12px 12px 0 0;
         padding: 10px 22px !important; color: #7A4A2E; height: auto; }
    .stTabs button[data-baseweb="tab"] p { font-weight: 600; font-size: 0.95rem; }
    .stTabs button[aria-selected="true"] { background: linear-gradient(90deg, #E67E22, #D9622B); }
    .stTabs button[aria-selected="true"] p { color: #FFFFFF !important; }
    .stTabs [data-baseweb="tab-highlight"] { background-color: transparent; }
    [data-testid="stMetricLabel"] p { white-space: normal !important; overflow: visible !important; }
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
         background: linear-gradient(90deg, #E67E22, #D9622B); color: #fff; border: none;
         border-radius: 10px; font-weight: 600; padding: .5rem 1.2rem;
         box-shadow: 0 3px 8px rgba(217,98,43,.3); }
    .stButton > button:hover, .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover { filter: brightness(1.08); color: #fff; }
    [data-testid="stForm"] { background: #FFFFFF; border: 1px solid #F5D9B8; border-radius: 16px; }
    [data-testid="stDataFrame"] { border: 1px solid #F5D9B8; border-radius: 12px; overflow: hidden; }
    [data-testid="stCode"] { border-radius: 12px; border: 1px solid #F5D9B8; }
    .block-container { padding-top: 2.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Module 1 helpers: loading, cleaning, derived columns
# ----------------------------------------------------------------------------
def categorize(score):
    if score >= 80:
        return "Excellent"
    if score >= 60:
        return "Good"
    return "Needs improvement"


def add_derived_columns(df):
    df = df.copy()
    hours = df["Hours_Studied"].astype(float).replace(0, np.nan)  # avoid divide-by-zero
    df["Study_Effeciency"] = (df["Exam_Score"] / hours).round(2)
    df["Performance_Category"] = df["Exam_Score"].apply(categorize)
    return df


@st.cache_data
def load_raw():
    return pd.read_csv(CSV_PATH)


def clean(df):
    """Handle missing values: categorical -> mode, numeric -> median."""
    df = df.copy()
    log = []
    for col in df.columns[df.isna().any()]:
        n = int(df[col].isna().sum())
        if pd.api.types.is_numeric_dtype(df[col]):
            val = df[col].median()
            method = "median"
        else:
            val = df[col].mode()[0]
            method = "mode"
        df[col] = df[col].fillna(val)
        log.append({"Column": col, "Missing values": n, "Filled with": f"{method} ({val})"})
    return df, pd.DataFrame(log)


raw_df = load_raw()
clean_df, missing_log = clean(raw_df)
df = add_derived_columns(clean_df)


# ----------------------------------------------------------------------------
# Module 3 helpers: SQLite (all queries parameterised)
# ----------------------------------------------------------------------------
DB_COLUMNS = list(df.columns)  # all CSV columns + 2 derived columns

INSERT_ALL_SQL = """INSERT INTO student (
    Student_ID, Hours_Studied, Attendance, Parental_Involvement, Access_to_Resources,
    Extracurricular_Activities, Sleep_Hours, Previous_Scores, Motivation_Level, Internet_Access,
    Tutoring_Sessions, Family_Income, Teacher_Quality, School_Type, Peer_Influence,
    Physical_Activity, Learning_Disabilities, Parental_Education_Level, Distance_from_Home,
    Gender, Exam_Score, Study_Effeciency, Performance_Category
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""


def get_conn():
    return sqlite3.connect(DB_PATH)


def new_student_id(conn, taken=None):
    """Generate a unique Student_ID (the original dataset has none).
    Re-draws if the ID is already in this batch or already in the database."""
    while True:
        sid = "STU-" + uuid.uuid4().hex[:8].upper()
        if taken is not None and sid in taken:
            continue
        exists = conn.execute("SELECT 1 FROM student WHERE Student_ID = ?", (sid,)).fetchone()
        if not exists:
            if taken is not None:
                taken.add(sid)
            return sid


def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """CREATE TABLE IF NOT EXISTS student (
            Student_ID TEXT PRIMARY KEY,
            Gender TEXT NOT NULL,
            Age INTEGER,
            Hours_Studied REAL NOT NULL,
            Attendance REAL NOT NULL,
            Parental_Involvement TEXT,
            Access_to_Resources TEXT,
            Extracurricular_Activities TEXT,
            Sleep_Hours REAL,
            Previous_Scores REAL,
            Motivation_Level TEXT,
            Internet_Access TEXT,
            Tutoring_Sessions INTEGER,
            Family_Income TEXT,
            Teacher_Quality TEXT,
            School_Type TEXT,
            Peer_Influence TEXT,
            Physical_Activity REAL,
            Learning_Disabilities TEXT,
            Parental_Education_Level TEXT,
            Distance_from_Home TEXT,
            Exam_Score REAL NOT NULL,
            Study_Effeciency REAL,
            Performance_Category TEXT
        )"""
    )
    cur.execute("SELECT COUNT(*) FROM student")
    if cur.fetchone()[0] == 0:
        rows, taken = [], set()
        for rec in df[DB_COLUMNS].astype(object).where(df[DB_COLUMNS].notna(), None).itertuples(index=False):
            rows.append([new_student_id(conn, taken)] + [v.item() if hasattr(v, "item") else v for v in rec])
        cur.executemany(INSERT_ALL_SQL, rows)
    conn.commit()
    conn.close()


def db_read():
    """Read all student records."""
    conn = get_conn()
    out = pd.read_sql_query("SELECT * FROM student", conn)
    conn.close()
    return out


def db_get(sid):
    """Read one student by Student_ID (parameterised)."""
    conn = get_conn()
    out = pd.read_sql_query("SELECT * FROM student WHERE Student_ID = ?", conn, params=(sid,))
    conn.close()
    return out


def efficiency(score, hours):
    return round(score / hours, 2) if hours else None


def db_create(gender, age, hours, attendance, score):
    conn = get_conn()
    sid = new_student_id(conn)
    conn.execute(
        """INSERT INTO student (Student_ID, Gender, Age, Hours_Studied, Attendance, Exam_Score,
                                Study_Effeciency, Performance_Category)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (sid, gender, int(age), float(hours), float(attendance), float(score),
         efficiency(score, hours), categorize(score)),
    )
    conn.commit()
    conn.close()
    return sid


def db_update(sid, gender, age, hours, attendance, score):
    conn = get_conn()
    cur = conn.execute(
        """UPDATE student SET Gender=?, Age=?, Hours_Studied=?, Attendance=?, Exam_Score=?,
                              Study_Effeciency=?, Performance_Category=?
           WHERE Student_ID=?""",
        (gender, int(age), float(hours), float(attendance), float(score),
         efficiency(score, hours), categorize(score), sid),
    )
    conn.commit()
    n = cur.rowcount
    conn.close()
    return n


KEY_COLS = ["Student_ID", "Gender", "Age", "Hours_Studied", "Attendance", "Exam_Score",
            "Study_Effeciency", "Performance_Category"]


def db_delete(sid):
    conn = get_conn()
    cur = conn.execute("DELETE FROM student WHERE Student_ID=?", (sid,))
    conn.commit()
    n = cur.rowcount
    conn.close()
    return n


init_db()

# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("Student Performance Analytics and Management Systems")
st.caption("Explore academic performance, uncover what drives exam scores, and manage student records.")
tab1, tab2, tab3 = st.tabs(
    ["1. NumPy & pandas", "2. Data Exploration & Visualisation", "3. Database (CRUD) & Search"]
)

# ------------------------------- Module 1 ----------------------------------
with tab1:
    st.subheader("a. First 10 records")
    st.dataframe(raw_df.head(10), width='stretch')

    st.subheader("b. Dataset information")
    k = st.columns(3)
    k[0].metric("Rows", raw_df.shape[0])
    k[1].metric("Columns", raw_df.shape[1])
    k[2].metric("Columns with missing values", int(raw_df.isna().any().sum()))
    buf = io.StringIO()
    raw_df.info(buf=buf)
    st.code(buf.getvalue(), language=None)
    st.markdown("**Summary statistics**")
    st.dataframe(raw_df.describe().round(2), width='stretch')

    st.subheader("c. Missing values")
    miss = raw_df.isna().sum().rename("Missing before").to_frame()
    miss["Missing after"] = clean_df.isna().sum()
    miss = miss[miss["Missing before"] > 0].rename_axis("Column").reset_index()
    st.dataframe(miss, width='stretch', hide_index=True)
    st.caption("Categorical columns were filled with the mode and numeric columns with the median.")
    st.dataframe(missing_log, width='stretch', hide_index=True)

    st.subheader("d. NumPy calculations")
    scores = df["Exam_Score"].to_numpy()
    hrs = df["Hours_Studied"].to_numpy()
    c = st.columns(3)
    c[0].metric("Mean Exam_Score", f"{np.mean(scores):.2f}")
    c[1].metric("Median Exam_Score", f"{np.median(scores):.2f}")
    c[2].metric("Std Dev Exam_Score", f"{np.std(scores):.2f}")
    c = st.columns(3)
    c[0].metric("Min Hours_Studied", f"{np.min(hrs):.0f}")
    c[1].metric("Max Hours_Studied", f"{np.max(hrs):.0f}")
    c[2].metric("Students scoring > 80", int(np.sum(scores > 80)))

    st.subheader("e. New columns: Study_Effeciency & Performance_Category")
    st.caption("Study_Effeciency = Exam_Score ÷ Hours_Studied · Performance_Category: "
               "Excellent (≥ 80), Good (60–79), Needs improvement (< 60)")
    st.dataframe(
        df[["Hours_Studied", "Exam_Score", "Study_Effeciency", "Performance_Category"]].head(10),
        width='stretch',
    )
    st.markdown("**Students per Performance_Category**")
    st.dataframe(df["Performance_Category"].value_counts().rename_axis("Performance_Category")
                 .reset_index(name="Students"), width='stretch', hide_index=True)

# ------------------------------- Module 2 ----------------------------------
with tab2:
    sec_a = st.container()  # section a is drawn above the filters once they are known
    st.subheader("b. Filters")
    sel = {}
    fcols = st.columns(4)
    for fc, (label, col) in zip(fcols, [("Gender", "Gender"),
                                        ("Parental involvement", "Parental_Involvement"),
                                        ("Access to resources", "Access_to_Resources"),
                                        ("Motivation level", "Motivation_Level")]):
        opts = [o for o in ["Low", "Medium", "High"] if o in set(df[col])] or sorted(df[col].unique())
        sel[col] = fc.multiselect(label, opts, default=opts)
    fdf = df
    for col, vals in sel.items():
        fdf = fdf[fdf[col].isin(vals)]

    with sec_a:
        st.subheader("a. Overall statistics (filtered)")
        if fdf.empty:
            st.warning("No records match the selected filters.")
        else:
            m = st.columns(4)
            m[0].metric("Students", len(fdf))
            m[1].metric("Average Exam_Score", f"{fdf['Exam_Score'].mean():.2f}")
            m[2].metric("Average Hours_Studied", f"{fdf['Hours_Studied'].mean():.2f}")
            m[3].metric("Average Attendance", f"{fdf['Attendance'].mean():.2f}")

    if not fdf.empty:
        FIG = (6.4, 4.6)
        st.subheader("c. Visualisations")
        r1 = st.columns(2)
        with r1[0]:
            fig, ax = plt.subplots(figsize=FIG)
            g = fdf.groupby("Gender")["Exam_Score"].mean()
            bars = ax.bar(g.index, g.values, color=["#D9622B", "#F2A541", "#8C5A3C"][: len(g)], width=0.55)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontweight="bold", color="#3B2418")
            ax.set_ylim(0, g.max() * 1.12)
            ax.set_title("Average Exam Score by Gender")
            ax.set_xlabel("Gender")
            ax.set_ylabel("Average Exam Score")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with r1[1]:
            fig, ax = plt.subplots(figsize=FIG)
            order = ["Excellent", "Good", "Needs improvement"]
            cat = fdf["Performance_Category"].value_counts().reindex(order).dropna()
            cat_colors = {"Excellent": "#C0392B", "Good": "#F2A541", "Needs improvement": "#8C5A3C"}
            wedges, _, autotexts = ax.pie(
                cat.values, autopct=lambda p: f"{p:.1f}%" if p >= 5 else "", startangle=90,
                colors=[cat_colors[c] for c in cat.index], pctdistance=0.72,
                wedgeprops={"edgecolor": "#FFF8F0", "linewidth": 2, "width": 0.55},
            )
            for t in autotexts:
                t.set_color("white")
                t.set_fontweight("bold")
            total = cat.sum()
            ax.legend(wedges, [f"{c}: {int(n)} ({n / total * 100:.1f}%)" for c, n in cat.items()],
                      loc="center left", bbox_to_anchor=(0.98, 0.5), frameon=False)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_title("Students by Performance Category")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        r2 = st.columns(2)
        with r2[0]:
            fig, ax = plt.subplots(figsize=FIG)
            ax.hist(fdf["Exam_Score"], bins=20, color="#E67E22", edgecolor="#FFF8F0")
            ax.set_title("Distribution of Exam Scores")
            ax.set_xlabel("Exam Score")
            ax.set_ylabel("Number of Students")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with r2[1]:
            fig, ax = plt.subplots(figsize=FIG)
            ax.scatter(fdf["Hours_Studied"], fdf["Exam_Score"], alpha=0.45, s=14, color="#C0392B")
            ax.set_title("Hours Studied vs Exam Score")
            ax.set_xlabel("Hours Studied")
            ax.set_ylabel("Exam Score")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("d. Average exam score by parental involvement")
        summ = (fdf.groupby("Parental_Involvement")["Exam_Score"]
                .agg(Students="count", Average_Exam_Score="mean").round(2)
                .reindex(["Low", "Medium", "High"]).dropna().reset_index())
        st.dataframe(summ, width='stretch', hide_index=True,
                     column_config={"Average_Exam_Score": st.column_config.NumberColumn(format="%.2f")})

    st.subheader("e. Download filtered records")
    st.caption(f"{len(fdf)} filtered records will be downloaded.")
    st.download_button("Download filtered records as CSV", fdf.to_csv(index=False).encode("utf-8"),
                       file_name="filtered_students.csv", mime="text/csv")

# ------------------------------- Module 3 ----------------------------------
with tab3:
    st.caption("SQLite database: student_performance.db · table: student")
    crud = st.radio("Operation", ["Read", "Create", "Update", "Delete", "Search by Student_ID"],
                    horizontal=True)

    if crud == "Read":
        data = db_read()
        st.write(f"{len(data)} records")
        limit = st.number_input("Rows to display", 10, max(len(data), 10), 100, step=10)
        st.dataframe(data.head(int(limit)), width='stretch', hide_index=True)

    elif crud == "Create":
        with st.form("create_form", clear_on_submit=True):
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age", 5, 100, 18)
            hours = st.number_input("Hours studied", 0.0, 100.0, 10.0)
            att = st.number_input("Attendance (%)", 0.0, 100.0, 80.0)
            score = st.number_input("Exam score", 0.0, 100.0, 65.0)
            if st.form_submit_button("Add student"):
                sid = db_create(gender, age, hours, att, score)
                st.success(f"Student added with ID {sid}")
                st.dataframe(db_get(sid)[KEY_COLS], width='stretch',
                             hide_index=True)

    elif crud == "Update":
        sid = st.text_input("Student_ID to update").strip()
        if sid:
            rec = db_get(sid)
            if rec.empty:
                st.error("Student_ID not found.")
            else:
                r = rec.iloc[0]
                with st.form("update_form"):
                    gender = st.selectbox("Gender", ["Male", "Female"],
                                          index=0 if r["Gender"] == "Male" else 1)
                    age = st.number_input("Age", 5, 100, int(r["Age"]) if pd.notna(r["Age"]) else 18)
                    hours = st.number_input("Hours studied", 0.0, 100.0, float(r["Hours_Studied"]))
                    att = st.number_input("Attendance (%)", 0.0, 100.0, float(r["Attendance"]))
                    cur_score = float(r["Exam_Score"])
                    score = st.number_input("Exam score", 0.0, max(100.0, cur_score), cur_score)
                    if st.form_submit_button("Update student"):
                        db_update(sid, gender, age, hours, att, score)
                        st.success("Record updated.")
                        st.dataframe(db_get(sid)[KEY_COLS],
                                     width='stretch', hide_index=True)

    elif crud == "Delete":
        sid = st.text_input("Student_ID to delete").strip()
        if sid:
            rec = db_get(sid)
            if rec.empty:
                st.error("Student_ID not found.")
            else:
                rec_box = st.empty()
                rec_box.dataframe(rec, width='stretch', hide_index=True)
                if st.button("Confirm delete"):
                    db_delete(sid)
                    rec_box.empty()
                    st.success(f"Deleted {sid}.")

    else:
        sid = st.text_input("Enter Student_ID").strip()
        if sid:
            rec = db_get(sid)
            if rec.empty:
                st.error("No student found with that ID.")
            else:
                st.success(f"Student {sid} found.")
                details = rec.iloc[0].map(lambda v: "—" if pd.isna(v) else str(v))
                st.dataframe(details.rename_axis("Field").reset_index(name="Value"),
                             width='stretch', hide_index=True, height=35 * (len(details) + 1) + 3)
        else:
            st.info("Tip: copy a Student_ID from the Read view.")
