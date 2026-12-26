from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import numpy as np
import tensorflow as tf

app = Flask(__name__)
app.secret_key = "change-this-to-a-random-secret-key"

USERS = {}
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
model = tf.keras.models.load_model("model.h5")
CLASS_NAMES = [
    "Benign",
    "[Malignant] Pre-B",
    "[Malignant] Pro-B",
    "[Malignant] early Pre-B",
]

@app.route("/")
def index():
    return render_template("index.html", user=session.get("user"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()

        if not email or not password:
            flash("Email and password are required.")
            return redirect(url_for("register"))

        if email in USERS:
            flash("Email already exists.")
            return redirect(url_for("register"))

        USERS[email] = password
        flash("Registration successful. Please login.")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()

        if USERS.get(email) == password:
            session["user"] = email
            return redirect(url_for("prediction"))

        flash("Invalid email or password.")
        return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("index"))


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    result = None
    if request.method == "POST":
        cancer_type = request.form.get("cancer_type", "")
        file = request.files.get("image")
        if not file or file.filename == "":
            flash("Please select an image.")
        else:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            img = tf.keras.utils.load_img(filepath, target_size=(128, 128))
            arr = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)
            preds = model.predict(arr, verbose=0)[0]
            idx = int(np.argmax(preds))
            result = f"{cancer_type} - {CLASS_NAMES[idx]} ({preds[idx]*100:.1f}%)"

    return render_template("prediction.html", result=result, user=session.get("user"))


if __name__ == "__main__":
    app.run(debug=True)