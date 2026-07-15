from flask import Flask, render_template, request
import joblib
import os
import pandas as pd

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]  # sklearn Pipeline: StandardScaler -> RandomForestClassifier
FEATURE_NAMES = bundle["feature_names"]
FEATURE_STATS = bundle["feature_stats"]
CLASSES = bundle["classes"]
EXAMPLES = bundle["examples"]  # {class_name: {feature_name: value, ...}} real, correctly-classified rows

# Only show these in the "advanced" manual-entry section; everything else stays
# locked to its typical (median) value so the form doesn't overwhelm anyone.
TOP_N = 12
_classifier = model.named_steps["classifier"]
_ranked = sorted(zip(FEATURE_NAMES, _classifier.feature_importances_), key=lambda x: -x[1])
VISIBLE_FEATURES = [name for name, _ in _ranked[:TOP_N]]
HIDDEN_FEATURES = [name for name in FEATURE_NAMES if name not in VISIBLE_FEATURES]

# Plain-English descriptions for the advanced section (kept for anyone who
# wants to experiment with individual values instead of the one-click examples).
FEATURE_META = {
    "urgent": {"label": "Urgent Packets", "short": "urgent",
               "help": "How many packets in this connection were marked 'urgent'."},
    "dst_host_serror_rate": {"label": "Connection Errors to This Host", "short": "dst_host_serror_rate",
                              "help": "Share of recent connections to this destination that failed to open properly."},
    "num_compromised": {"label": "Compromise Indicators", "short": "num_compromised",
                         "help": "Number of signs this connection shows of a system already being compromised."},
    "count": {"label": "Recent Connections (last 2 seconds)", "short": "count",
              "help": "How many connections were made to the same host very recently."},
    "hot": {"label": "Suspicious Actions", "short": "hot",
            "help": "Sensitive actions seen in the session, like accessing protected system folders."},
    "dst_host_count": {"label": "Recent Connections to This Host", "short": "dst_host_count",
                        "help": "How many of the last 100 connections went to this same destination host."},
    "dst_host_rerror_rate": {"label": "Rejected Connections to This Host", "short": "dst_host_rerror_rate",
                              "help": "Share of recent connections to this host that were rejected outright."},
    "src_bytes": {"label": "Data Sent by Source", "short": "src_bytes",
                  "help": "Amount of data sent from the source computer to the destination."},
    "srv_rerror_rate": {"label": "Rejected Connections (Same Service)", "short": "srv_rerror_rate",
                         "help": "Share of recent same-service connections that were rejected."},
    "dst_host_same_srv_rate": {"label": "Same-Service Rate to This Host", "short": "dst_host_same_srv_rate",
                                "help": "Share of recent connections to this host that used the same network service."},
    "logged_in": {"label": "Login Succeeded", "short": "logged_in",
                  "help": "Whether this session had a successful login."},
    "srv_serror_rate": {"label": "Connection Errors (Same Service)", "short": "srv_serror_rate",
                         "help": "Share of recent same-service connections that failed to open properly."},
}

EXAMPLE_META = {
    "normal":  {"title": "Everyday browsing",           "desc": "Ordinary traffic with nothing unusual going on."},
    "DoS":     {"title": "Flood of connection attempts", "desc": "A burst of repeated connections meant to overwhelm a service."},
    "Probe":   {"title": "Port / service scanning",      "desc": "Someone systematically checking which services are open."},
    "R2L":     {"title": "Remote break-in attempt",      "desc": "An outsider trying to gain access they shouldn't have."},
    "U2R":     {"title": "Privilege escalation",         "desc": "A logged-in user trying to gain admin/root-level control."},
}


def _build_row(values_by_name):
    return pd.DataFrame([[values_by_name[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)


def _score(values_by_name):
    row = _build_row(values_by_name)
    prediction = model.predict(row)[0]
    confidence = round(max(model.predict_proba(row)[0]) * 100, 2)
    return prediction, confidence


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        example_classes=CLASSES,
        example_meta=EXAMPLE_META,
        visible_features=VISIBLE_FEATURES,
        feature_stats=FEATURE_STATS,
        feature_meta=FEATURE_META,
        hidden_count=len(HIDDEN_FEATURES),
        prediction=None,
        error=None,
    )


@app.route("/predict_example/<class_name>", methods=["POST"])
def predict_example(class_name):
    """One-click flow: score a real, pre-built example row for the chosen scenario."""
    if class_name not in EXAMPLES:
        return render_template(
            "index.html", example_classes=CLASSES, example_meta=EXAMPLE_META,
            visible_features=VISIBLE_FEATURES, feature_stats=FEATURE_STATS,
            feature_meta=FEATURE_META, hidden_count=len(HIDDEN_FEATURES),
            prediction=None, error="Unknown example.",
        )

    prediction, confidence = _score(EXAMPLES[class_name])
    return render_template(
        "index.html",
        example_classes=CLASSES,
        example_meta=EXAMPLE_META,
        visible_features=VISIBLE_FEATURES,
        feature_stats=FEATURE_STATS,
        feature_meta=FEATURE_META,
        hidden_count=len(HIDDEN_FEATURES),
        prediction=prediction,
        confidence=confidence,
        error=None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Advanced flow: manual entry of the 12 most influential features (raw numbers)."""
    try:
        values_by_name = {}
        for name in VISIBLE_FEATURES:
            raw = request.form.get(name, "")
            if raw == "":
                raise ValueError(f"Please enter a value for '{FEATURE_META[name]['label']}'")
            values_by_name[name] = float(raw)

        for name in HIDDEN_FEATURES:
            values_by_name[name] = FEATURE_STATS[name]["q50"]

        prediction, confidence = _score(values_by_name)

        return render_template(
            "index.html",
            example_classes=CLASSES,
            example_meta=EXAMPLE_META,
            visible_features=VISIBLE_FEATURES,
            feature_stats=FEATURE_STATS,
            feature_meta=FEATURE_META,
            hidden_count=len(HIDDEN_FEATURES),
            prediction=prediction,
            confidence=confidence,
            submitted_values=values_by_name,
            error=None,
        )

    except ValueError as e:
        return render_template(
            "index.html",
            example_classes=CLASSES,
            example_meta=EXAMPLE_META,
            visible_features=VISIBLE_FEATURES,
            feature_stats=FEATURE_STATS,
            feature_meta=FEATURE_META,
            hidden_count=len(HIDDEN_FEATURES),
            prediction=None,
            error=str(e),
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint: POST {"features": {"duration": 0.5, ...}} -> {"prediction": "...", "confidence": ...}"""
    data = request.get_json(silent=True)
    if not data or "features" not in data:
        return {"error": "Send JSON like {'features': {feature_name: value, ...}}"}, 400

    features = data["features"]
    try:
        values_by_name = {name: float(features[name]) for name in FEATURE_NAMES}
    except KeyError as e:
        return {"error": f"Missing feature: {e}"}, 400
    except (TypeError, ValueError):
        return {"error": "All feature values must be numeric"}, 400

    prediction, confidence = _score(values_by_name)
    return {"prediction": prediction, "confidence": confidence, "classes": CLASSES}


if __name__ == "__main__":
    app.run(debug=True)
