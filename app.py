import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from flask import Flask, jsonify, render_template, request
from dotenv import load_dotenv

# Import our AI Engine from Step 2
from anomaly_model import AnomalyDetector

# Initialize Flask and the AI Detector
app = Flask(__name__)
detector = AnomalyDetector(contamination=0.05)

# Train the AI model immediately when the server starts up
print("[*] Initializing AI model with baseline data...")
mock_history = detector.generate_mock_data()
detector.train(mock_history)

load_dotenv()

def send_anomaly_alert(detected_value):
    """Sends an email alert when an anomaly is detected."""
    sender_email = os.getenv("EMAIL_SENDER")
    sender_password = os.getenv("EMAIL_PASSWORD")
    receiver_email = os.getenv("EMAIL_RECEIVER")
    
    if not all([sender_email, sender_password, receiver_email]):
        print("[!] Email credentials missing in .env file. Alert skipped.")
        return False

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = receiver_email
    msg['Subject'] = "🚨 CRITICAL: AI Anomaly Detected!"

    body = f"⚠️ WARNING: The AI anomaly detection system has flagged an unusual data point.\n\nDetected Value: {detected_value}\nTime: Just now\n\nPlease check the web dashboard."
    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, receiver_email, msg.as_string())
        server.quit()
        print(f"📧 Alert email successfully sent to {receiver_email}!")
        return True
    except Exception as e:
        print(f"[!] Failed to send email alert. Error: {e}")
        return False

# --- Web Routes ---

@app.route('/')
def home():
    """Serves the front-end dashboard user interface."""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    API endpoint that receives data points, passes them to the AI,
    and handles live notification updates.
    """
    data = request.get_json()
    
    if not data or 'value' not in data:
        return jsonify({"error": "Invalid request, 'value' is required"}), 400
        
    try:
        current_value = float(data['value'])
        # Ask the AI model if this value is an anomaly
        is_anomaly = detector.predict_anomaly(current_value)
        
        # If the AI flags it, fire off the mobile email alert!
        if is_anomaly:
            send_anomaly_alert(current_value)
            
        return jsonify({
            "status": "success",
            "value": current_value,
            "is_anomaly": is_anomaly,
            "message": "Anomaly detected! Alert sent." if is_anomaly else "Value is within normal baseline parameters."
        })
        
    except ValueError:
        return jsonify({"error": "Value must be a valid number"}), 400

if __name__ == '__main__':
    # Start the web server locally on port 5000
    app.run(debug=True, port=5000)
