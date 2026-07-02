from flask import Flask, render_template, request
import joblib
import numpy as np

# Load model for grade prediction
model = joblib.load("student_final_grade_model.pkl")

app = Flask(__name__)

# ------------------- Grade Prediction -------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            prev = float(request.form["previous_grades"])
            att = float(request.form["attendance"])
            marks = float(request.form["mid_marks"])
            study = float(request.form["study_hours"])
            stress = float(request.form["stress_level"])
            sleep = float(request.form["sleep_hours"])

            # Validation
            if not (0 <= prev <= 100):
                error = "Previous grades must be between 0 and 100"
            elif not (0 <= att <= 100):
                error = "Attendance must be between 0 and 100"
            elif not (0 <= marks <= 30):
                error = "Mid marks must be between 0 and 30"
            elif not (1 <= study <= 12):
                error = "Study hours should be 1–12 per day"
            elif not (1 <= stress <= 10):
                error = "Stress level should be 1–10"
            elif not (4 <= sleep <= 12):
                error = "Sleep hours must be 4–12"
            else:
                # Normalize marks (0–30 → 0–100)
                mid_marks_normalized = (marks / 30) * 100
                features = np.array([[prev, att, mid_marks_normalized, study, stress, sleep]])
                pred = model.predict(features)[0]
                prediction = round(pred, 2)

        except Exception as e:
            error = f"Error: {e}"

    return render_template("index.html", prediction=prediction, error=error)

# ------------------- Attendance Guider -------------------
@app.route("/attendance", methods=["GET", "POST"])
def attendance():
    result = None
    error = None

    if request.method == "POST":
        try:
            completed_days = int(request.form["completed_days"])
            present_att = float(request.form["present_attendance"])
            remaining_days = int(request.form["remaining_days"])

            if completed_days <= 0:
                error = "Completed days must be positive"
            elif not (0 <= present_att <= 100):
                error = "Attendance % must be between 0 and 100"
            elif remaining_days <= 0:
                error = "Remaining working days must be positive"
            else:
                # Actual attended days so far
                attended_so_far = (present_att / 100) * completed_days
                final_total_days = completed_days + remaining_days
                min_attend_required = 0.75 * final_total_days

                required_classes = int(np.ceil(min_attend_required - attended_so_far))

                if required_classes <= 0:
                    message = "✅ You already have 75% or more attendance!"
                    final_attendance = (attended_so_far / completed_days) * 100
                elif required_classes > remaining_days:
                    message = f"❌ Even if you attend all {remaining_days} remaining days, you cannot reach 75%."
                    final_attendance = (attended_so_far + remaining_days) / final_total_days * 100
                else:
                    message = f"⚠ You must attend at least {required_classes} out of {remaining_days} remaining days."
                    final_attendance = (attended_so_far + required_classes) / final_total_days * 100

                result = {
                    "current_attendance": round(present_att, 2),
                    "required_classes": max(0, required_classes),
                    "final_attendance": round(final_attendance, 2),
                    "message": message
                }
        except Exception as e:
            error = f"Error: {e}"

    return render_template("attendance.html", result=result, error=error)

# ------------------- GPA Guider -------------------
@app.route("/gpa", methods=["GET", "POST"])
def gpa_guider():
    result = None
    error = None

    if request.method == "POST":
        try:
            current_gpa = float(request.form["current_gpa"])
            target_gpa = float(request.form["target_gpa"])
            completed_sems = int(request.form["completed_sems"])
            remaining_sems = int(request.form["remaining_sems"])

            if not (0 <= current_gpa <= 10) or not (0 <= target_gpa <= 10):
                error = "GPA should be between 0 and 10"
            elif remaining_sems <= 0 or completed_sems <= 0:
                error = "Number of semesters must be positive"
            else:
                total_sems = completed_sems + remaining_sems
                required_total_points = target_gpa * total_sems
                earned_points = current_gpa * completed_sems
                needed_points = required_total_points - earned_points
                avg_needed_gpa = needed_points / remaining_sems

                if avg_needed_gpa > 10:
                    message = f"❌ Impossible! You cannot reach {target_gpa} GPA even with 10 GPA in remaining semesters."
                elif avg_needed_gpa < 0:
                    message = f"✅ You already achieved your target GPA."
                    avg_needed_gpa = 0
                else:
                    message = f"⚠ You need to score an average GPA of {round(avg_needed_gpa,2)} in remaining semesters."

                result = {
                    "avg_needed_gpa": round(avg_needed_gpa, 2),
                    "message": message
                }

        except Exception as e:
            error = f"Error: {e}"

    return render_template("gpa.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
