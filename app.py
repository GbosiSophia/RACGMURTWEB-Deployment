
import os
import time
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "CNN_Character_v2.keras")

# Research decision-policy costs
COST_FN = 10
COST_FP = 5
COST_VERIFY = 1
CONFIDENCE_THRESHOLD = 0.80

MAX_URL_LENGTH = 222

# Load the model once when the application starts.
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>RACGMURTWEB URL Risk Assessment</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 720px;
            margin: 60px auto;
            padding: 20px;
            background: #f5f7fb;
            color: #172033;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 14px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.06);
        }
        input {
            width: 100%;
            box-sizing: border-box;
            padding: 14px;
            margin: 15px 0;
            border: 1px solid #ccd3df;
            border-radius: 8px;
            font-size: 15px;
        }
        button {
            padding: 13px 22px;
            background: #243b64;
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
        }
        #result {
            margin-top: 22px;
            padding: 16px;
            border-radius: 8px;
            background: #f0f3f8;
            white-space: pre-line;
        }
        .note {
            color: #667085;
            font-size: 13px;
            margin-top: 25px;
        }
    </style>
</head>
<body>
<div class="container">
    <h2>Malicious URL Risk Assessment</h2>
    <p>
        Enter a URL to assess its phishing risk using the
        research model.
    </p>

    <form id="urlForm">
        <input
            type="text"
            id="urlInput"
            placeholder="Enter URL"
            maxlength="222"
            required
        >
        <button type="submit">Analyse URL</button>
    </form>

    <div id="result">Your assessment will appear here.</div>

    <p class="note">
        Research prototype for URL risk assessment.
        This application does not visit URLs or block browser navigation.
    </p>
</div>

<script>
document.getElementById("urlForm").addEventListener("submit",
    async function(event) {
        event.preventDefault();

        const url = document.getElementById("urlInput").value.trim();
        const result = document.getElementById("result");

        result.textContent = "Analysing URL...";

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({url: url})
            });

            const data = await response.json();

            if (!response.ok) {
                result.textContent = data.error || "Assessment failed.";
                return;
            }

            result.textContent =
                "Decision: " + data.decision +
                "\\nPhishing probability: " +
                (data.phishing_probability * 100).toFixed(4) + "%" +
                "\\nConfidence: " +
                (data.confidence * 100).toFixed(4) + "%" +
                "\\nInference time: " +
                data.inference_time_ms.toFixed(2) + " ms";
        } catch (error) {
            result.textContent = "Unable to complete assessment.";
        }
    }
);
</script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model": "CNN_Character_v2"})


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True) or {}
    url = data.get("url", "")

    if not isinstance(url, str) or not url.strip():
        return jsonify({"error": "Please provide a valid URL string."}), 400

    url = url.strip()

    if len(url) > MAX_URL_LENGTH:
        return jsonify({
            "error": f"URL exceeds the model's {MAX_URL_LENGTH}-character input limit."
        }), 400

    try:
        start_time = time.perf_counter()

        # The model accepts raw URL strings.
        input_tensor = tf.constant([url], dtype=tf.string)

        # Run direct TensorFlow inference instead of model.predict().
        # This avoids unnecessary prediction-dataset overhead.
        
        prediction = model(input_tensor, training=False)
        
        p_phishing = float(
            np.asarray(prediction.numpy()).reshape(-1)[0]
        )

        if not np.isfinite(p_phishing) or not 0 <= p_phishing <= 1:
            raise ValueError("Invalid model probability.")

        p_legitimate = 1 - p_phishing
        confidence = max(p_phishing, p_legitimate)

        # Expected-cost decision policy.
        risks = [
            COST_FN * p_phishing,
            COST_FP * p_legitimate,
            COST_VERIFY
        ]

        actions = ["Allow", "Block", "Verify"]
        decision = actions[int(np.argmin(risks))]

        # Retain the implemented confidence gate.
        if confidence < CONFIDENCE_THRESHOLD:
            decision = "Verify"

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return jsonify({
            "decision": decision,
            "phishing_probability": p_phishing,
            "confidence": confidence,
            "inference_time_ms": elapsed_ms
        })

    except Exception:
        app.logger.exception("URL assessment failed.")
        return jsonify({
            "error": "The URL could not be assessed."
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
