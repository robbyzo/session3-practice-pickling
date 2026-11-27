# Session 3 · Pickling Data and Models

Yiwei Zou (邹一苇)

This exercise serializes built-in Python objects, updates a pickled grade tracker,
and saves the same scikit-learn linear regression model in Pickle and Joblib formats.
The example grades and model training data are synthetic.

## Run

Use Python 3.12 with the pinned dependencies. Generate and verify the artifacts:

    python -m pip install -r requirements.txt
    python practice.py

In a fresh process, load both models and compare predictions:

    python practice.py --reload-only --hours 5 10 12.5 17.5 20

## Artifacts

| File | Content |
| --- | --- |
| [fruits.pkl](artifacts/fruits.pkl) | List of fruits |
| [scores.pkl](artifacts/scores.pkl) | Dictionary of example grades |
| [complex_data.pkl](artifacts/complex_data.pkl) | Nested Python data |
| [ml_course_grades.pkl](artifacts/ml_course_grades.pkl) | Grade tracker with five students |
| [ml_course_grades_updated.pkl](artifacts/ml_course_grades_updated.pkl) | Updated grade tracker with eight students |
| [study_hours_model.pkl](artifacts/study_hours_model.pkl) | Trained linear regression model saved with Pickle |
| [study_hours_model.joblib](artifacts/study_hours_model.joblib) | The same model saved with Joblib |
| [study_hours_model.png](artifacts/study_hours_model.png) | Scatter plot and fitted line |

The practice script reports MSE and R² on the 30 examples used to fit the model.
The importable class in [grade_tracker.py](grade_tracker.py) lets a separate Python
process restore tracker instances. Load Pickle or Joblib files only from sources
you trust.

[Course exercise](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-3/practice-pickling-of-a-model.md)
