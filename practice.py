"""Generate and reload the serialization examples from the Session 3 exercise."""

import argparse
from pathlib import Path
import pickle

import joblib
import numpy as np

from grade_tracker import GradeTracker

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def save_pickle(filename, obj):
    with (ARTIFACTS / filename).open("wb") as stream:
        pickle.dump(obj, stream, protocol=4)


def load_pickle(filename):
    with (ARTIFACTS / filename).open("rb") as stream:
        return pickle.load(stream)


def serialize_examples():
    fruits = ["apple", "banana", "mango", "strawberry"]
    scores = {"Alice": 92, "Bob": 85, "Charlie": 78, "Diana": 95}
    complex_data = {
        "fruits": fruits,
        "scores": scores,
        "metrics": [1.2, 3.4, 5.6, 7.8],
        "active": True,
    }
    for filename, data in [
        ("fruits.pkl", fruits),
        ("scores.pkl", scores),
        ("complex_data.pkl", complex_data),
    ]:
        save_pickle(filename, data)
        saved = load_pickle(filename)
        if saved != data:
            raise ValueError(f"Round trip did not preserve data in {filename}")
        print(f"Reloaded {filename}: {saved}")


def serialize_grades():
    grades = GradeTracker("Introduction to Machine Learning")
    for name, score in [("Alice", 95), ("Bob", 87), ("Charlie", 91), ("Diana", 84), ("Eve", 78)]:
        grades.add_grade(name, score)
    save_pickle("ml_course_grades.pkl", grades)

    loaded = load_pickle("ml_course_grades.pkl")
    print(f"\n{loaded}. Average: {loaded.get_average():.1f}. Top student: {loaded.get_top_student()}.")
    for name, score in [("Frank", 89), ("Grace", 92), ("Hannah", 79)]:
        loaded.add_grade(name, score)
    save_pickle("ml_course_grades_updated.pkl", loaded)
    updated = load_pickle("ml_course_grades_updated.pkl")
    print(f"{updated}. Average: {updated.get_average():.1f}. Top student: {updated.get_top_student()}.")


def train_model():
    import matplotlib
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.RandomState(42)
    hours = rng.uniform(1, 25, 30).reshape(-1, 1)
    scores = 50 + 2 * hours[:, 0] + rng.normal(0, 5, 30)
    model = LinearRegression().fit(hours, scores)
    fitted = model.predict(hours)
    print(f"\nCoefficient: {model.coef_[0]:.2f}, intercept: {model.intercept_:.2f}")
    print(f"Training MSE: {mean_squared_error(scores, fitted):.2f}, R\u00b2: {r2_score(scores, fitted):.2f}")

    order = hours[:, 0].argsort()
    figure, axes = plt.subplots(figsize=(9, 5.5), layout="constrained")
    axes.scatter(hours[:, 0], scores, color="#2B70AD", alpha=0.82, label="Synthetic scores")
    axes.plot(hours[order, 0], fitted[order], color="#A63832", linewidth=2.1, label="Linear fit")
    axes.set(xlabel="Study hours per week", ylabel="Test score", title="Study Hours vs. Test Scores")
    axes.grid(alpha=0.22)
    axes.legend()
    figure.savefig(ARTIFACTS / "study_hours_model.png", dpi=160)
    plt.close(figure)

    save_pickle("study_hours_model.pkl", model)
    joblib.dump(model, ARTIFACTS / "study_hours_model.joblib", protocol=4)


def compare_reloaded_models(samples):
    pickled = load_pickle("study_hours_model.pkl")
    joblib_model = joblib.load(ARTIFACTS / "study_hours_model.joblib")
    pickle_scores = pickled.predict(samples)
    joblib_scores = joblib_model.predict(samples)
    np.testing.assert_array_equal(pickle_scores, joblib_scores)

    print("\nStudy hours | Pickle score | Joblib score")
    for value, pickle_score, joblib_score in zip(samples[:, 0], pickle_scores, joblib_scores):
        print(f"{value:11.1f} | {pickle_score:12.2f} | {joblib_score:12.2f}")
    print("The reloaded models give identical predictions for these inputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reload-only", action="store_true", help="Predict from saved models without fitting.")
    parser.add_argument("--hours", type=float, nargs="+", default=[5, 7.8, 10, 12.5, 15, 17.5, 20, 22])
    args = parser.parse_args()

    samples = np.asarray(args.hours, dtype=float).reshape(-1, 1)
    if not np.isfinite(samples).all() or (samples < 0).any():
        parser.error("study hours must be finite and nonnegative")
    if not args.reload_only:
        ARTIFACTS.mkdir(exist_ok=True)
        serialize_examples()
        serialize_grades()
        train_model()
    compare_reloaded_models(samples)


if __name__ == "__main__":
    main()
