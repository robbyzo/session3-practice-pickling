"""Importable class used by the grade tracker pickle files."""

from datetime import datetime, timezone


class GradeTracker:
    def __init__(self, course_name: str):
        self.course_name = course_name
        self.student_grades = {}
        self.last_updated = datetime.now(timezone.utc)

    def add_grade(self, student_name: str, grade: int) -> None:
        self.student_grades[student_name] = grade
        self.last_updated = datetime.now(timezone.utc)

    def get_average(self) -> float:
        if not self.student_grades:
            return 0.0
        return sum(self.student_grades.values()) / len(self.student_grades)

    def get_top_student(self) -> tuple[str, int] | None:
        return max(self.student_grades.items(), key=lambda entry: entry[1], default=None)

    def __str__(self) -> str:
        return f"GradeTracker for '{self.course_name}' with {len(self.student_grades)} students"
