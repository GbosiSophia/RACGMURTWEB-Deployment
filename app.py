
import os
import json
import time
import logging
import threading

import numpy as np
from flask import Flask, request, jsonify, render_template_string
from ai_edge_litert.interpreter import Interpreter


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "CNN_Character_v2_core.tflite"
)

VOCAB_PATH = os.path.join(
    BASE_DIR,
    "character_vocabulary_v2.json"
)

# Research decision-policy costs
COST_FN = 10
COST_FP = 5
COST_VERIFY = 1
CONFIDENCE_THRESHOLD = 0.80

MAX_URL_LENGTH = 222
SEQUENCE_LENGTH = 222
OOV_INDEX = 1
PAD_INDEX = 0

logging.basicConfig(level=logging.INFO)

# Load the vocabulary once when the application starts.
with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

if len(vocabulary) != 73:
    raise ValueError(
        f"Unexpected vocabulary size: {len(vocabulary)}"
    )

# Keras TextVectorization reserves:
# index 0 = padding
# index 1 = out-of-vocabulary
char_to_index = {
    character: index
    for index, character in enumerate(vocabulary)
    if index >= 2
}

# Load the TFLite model once at startup.
interpreter = Interpreter(
    model_path=MODEL_PATH,
    num_threads=1
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

INPUT_INDEX = input_details[0]["index"]
OUTPUT_INDEX = output_details[0]["index"]
INPUT_DTYPE = input_details[0]["dtype"]

if tuple(input_details[0]["shape"]) != (1, SEQUENCE_LENGTH):
    raise ValueError(
        f"Unexpected model input shape: {input_details[0]['shape']}"
    )

if INPUT_DTYPE != np.int64:
    raise ValueError(
        f"Unexpected model input dtype: {INPUT_DTYPE}"
    )

# A lock protects the shared interpreter if the server configuration changes.
inference_lock = threading.Lock()


def preprocess_url(url):
    """Convert a URL into the original 222-token representation."""

    sequence = [
        char_to_index.get(character, OOV_INDEX)
        for character in url
    ]

    sequence = sequence[:SEQUENCE_LENGTH]

    sequence += [
        PAD_INDEX
    ] * (SEQUENCE_LENGTH - len(sequence))

    return np.asarray(
        [sequence],
        dtype=INPUT_DTYPE
    )


def predict_phishing_probability(url):
    """Run inference using the trained TFLite CNN."""

    encoded_url = preprocess_url(url)

    with inference_lock:
        interpreter.set_tensor(INPUT_INDEX, encoded_url)
        interpreter.invoke()

        prediction = interpreter.get_tensor(OUTPUT_INDEX)

    return float(prediction.reshape(-1)[0])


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

        button:disabled {
            opacity: 0.6;
            cursor: wait;
        }

        #result {
            margin-top: 22px;
            padding: 16px;
            border-radius: 8px;
            background: #f0f3f8;
            white-space: pre-line;
            overflow-wrap: anywhere;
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

        <button type="submit" id="submitButton">
            Analyse URL
        </button>

    </form>

    <div id="result">
        Your assessment will appear here.
    </div>

    <p class="note">
        Research prototype for URL risk assessment.
        This application does not visit URLs or block browser
        navigation. Predictions may be incorrect and should not
        be treated as a guarantee of website safety.
    </p>

</div>

<script>
document.getElementById("urlForm").addEventListener(
    "submit",
    async function(event) {

        event.preventDefault();

        const url = document.getElementById("urlInput").value.trim();
        const result = document.getElementById("result");
        const button = document.getElementById("submitButton");

        result.textContent = "Analysing URL...";
        button.disabled = true;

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
        } finally {
            button.disabled = false;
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
    return jsonify({
        "status": "healthy",
        "model": "CNN_Character_v2",
        "runtime": "TensorFlow Lite",
        "input_length": SEQUENCE_LENGTH
    })


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True) or {}
    url = data.get("url", "")

    if not isinstance(url, str) or not url.strip():
        return jsonify({
            "error": "Please provide a valid URL string."
        }), 400

    url = url.strip()

    if len(url) > MAX_URL_LENGTH:
        return jsonify({
            "error": (
                f"URL exceeds the model's "
                f"{MAX_URL_LENGTH}-character input limit."
            )
        }), 400

    try:
        start_time = time.perf_counter()

        p_phishing = predict_phishing_probability(url)

        if not np.isfinite(p_phishing) or not 0 <= p_phishing <= 1:
            raise ValueError("Invalid model probability.")

        p_legitimate = 1.0 - p_phishing
        confidence = max(p_phishing, p_legitimate)

        # Expected-cost decision policy.
        risks = [
            COST_FN * p_phishing,
            COST_FP * p_legitimate,
            COST_VERIFY
        ]

        actions = ["Allow", "Block", "Verify"]
        decision = actions[int(np.argmin(risks))]

        # Retain the original confidence gate for policy consistency.
        if confidence < CONFIDENCE_THRESHOLD:
            decision = "Verify"

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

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
