from flask import Flask, request, render_template
from predict_with_advice import load_model, predict_churn_with_advice

app = Flask(__name__)
model = load_model("churn_model.joblib")

@app.route("/", methods=["GET", "POST"])
def index():
    result = False
    prob, advice = None, []
    if request.method == "POST":
        form = request.form.to_dict()
        # convert numerics
        sample = {k: (int(v) if str(v).isdigit() else v) for k, v in form.items()}
        sample["age"] = int(form.get("age", 30))
        sample["senior_citizen"] = 1 if sample["age"] >= 65 else 0
        prob, advice = predict_churn_with_advice(model, sample)
        result = True
    return render_template("index.html", result=result, prob=f"{prob:.2f}" if prob else None, advice=advice)

if __name__ == "__main__":
    app.run(debug=True)





