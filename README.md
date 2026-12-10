# Student Performance Analytics and Management Systems

A Streamlit application for analysing student academic performance, exploring the factors that influence exam scores, and managing student records in a SQLite database.

Built with **NumPy, pandas, matplotlib, SQLite and Streamlit**, using only the provided dataset `StudentPerformanceFactors.csv`.

## Modules

1. **NumPy and pandas**: first 10 records, dataset information, missing-value handling, NumPy statistics, and two new columns (`Study_Effeciency`, `Performance_Category`).
2. **Data exploration and visualisation**: overall statistics, filters (gender, parental involvement, access to resources, motivation level), four matplotlib charts (bar, pie, histogram, scatter), a parental-involvement summary table, and CSV download of filtered records.
3. **Database programming and GUI**: SQLite database `student_performance.db` with a `student` table. Create, Read, Update and Delete through the Streamlit interface.
4. **Search**: find a student by `Student_ID`. A unique ID is generated for each student during database insertion, and every database operation uses parameterised SQL queries.

## How to run

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. If `student_performance.db` doesn't exist, the app creates it and loads it from the CSV on first run.

## Project files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit application |
| `StudentPerformanceFactors.csv` | The provided dataset |
| `student_performance.db` | SQLite database (created on first run if missing) |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | App theme |
