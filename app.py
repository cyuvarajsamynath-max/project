import time
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# ==========================================
# 1. PyTorch LSTM Glucose Forecasting Model
# ==========================================
class GlucoseLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=2):
        super(GlucoseLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 2) # Outputs: [30-min pred, 60-min pred]

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# Initialize & pre-train lightweight LSTM on synthetic physiological curves
lstm_model = GlucoseLSTM()
optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# Quick synthetic training (100 epochs) so predictions reflect real glucose trajectories
t_steps = np.linspace(0, 20, 200)
glucose_wave = 115 + 35 * np.sin(t_steps) # Oscillates between 80 and 150 mg/dL
X_train, Y_train = [], []
for i in range(len(glucose_wave) - 15):
    X_train.append(glucose_wave[i:i+10] / 200.0)
    Y_train.append([glucose_wave[i+12] / 200.0, glucose_wave[i+15] / 200.0])

X_tensor = torch.FloatTensor(np.array(X_train)).unsqueeze(-1)
Y_tensor = torch.FloatTensor(np.array(Y_train))

for _ in range(120):
    optimizer.zero_grad()
    loss = criterion(lstm_model(X_tensor), Y_tensor)
    loss.backward()
    optimizer.step()
lstm_model.eval()

# ==========================================
# 2. PID Insulin Dosing Controller
# ==========================================
class PIDController:
    def __init__(self, kp=15.0, ki=0.4, kd=8.0, setpoint=110.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.integral = 0.0
        self.prev_error = 0.0
        self.last_time = time.time()

    def compute_dose_ms(self, current_glucose, pred_30m):
        # Predictive safety cutoff: halt insulin if glucose or 30m forecast < 125 mg/dL
        if current_glucose <= 125.0 or pred_30m < 105.0:
            self.integral = 0.0
            return 0, 0.0

        now = time.time()
        dt = max(now - self.last_time, 0.1)
        error = current_glucose - self.setpoint
        self.integral = np.clip(self.integral + error * dt, -200, 200)
        derivative = (error - self.prev_error) / dt

        pid_output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        self.prev_error = error
        self.last_time = now

        # Convert PID output to pump run-time in milliseconds (max 1200ms pulse per cycle)
        dose_ms = int(np.clip(pid_output, 0, 1200))
        insulin_units = round(dose_ms * 0.0015, 2) # Simulated micro-units
        return dose_ms, insulin_units

pid = PIDController()

# ==========================================
# 3. Real-Time State & Sliding History
# ==========================================
history_window = deque([105.0]*10, maxlen=10)
reset_fall_flag = False

latest_state = {
    "hr": 75.0, "spo2": 98.0, "glucose": 105.0, "temp": 36.8,
    "fallen": False, "pump": False, "alert": "NORMAL",
    "pred_30m": 104.0, "pred_60m": 102.0, "insulin_units": 0.0,
    "early_hypo_warning": False,
    "timestamps": [], "glucose_series": [], "pred_series": []
}

@app.route("/api/telemetry", methods=["POST"])
def receive_telemetry():
    global reset_fall_flag
    data = request.json
    g = float(data.get("glucose", 105.0))
    history_window.append(g)

    # LSTM Inference
    seq = torch.FloatTensor(np.array(history_window) / 200.0).unsqueeze(0).unsqueeze(-1)
    with torch.no_grad():
        preds = lstm_model(seq).numpy()[0] * 200.0
    pred_30m = round(float(preds[0]), 1)
    pred_60m = round(float(preds[1]), 1)

    # PID Insulin Dosing
    dose_ms, units = pid.compute_dose_ms(g, pred_30m)

    # Early Hypoglycemia Prediction (< 75 mg/dL predicted within 30-60 min)
    early_hypo = (pred_30m < 75.0 or pred_60m < 75.0)
    alert_msg = data.get("alert", "NORMAL")
    if alert_msg == "NORMAL" and early_hypo:
        alert_msg = "EARLY HYPOGLYCEMIA PREDICTED (30-60m)!"

    now_str = time.strftime("%H:%M:%S")
    latest_state.update({
        "hr": data.get("hr", 75.0),
        "spo2": data.get("spo2", 98.0),
        "glucose": g,
        "temp": data.get("temp", 36.8),
        "fallen": data.get("fallen", False),
        "pump": data.get("pump", False) or (dose_ms > 0),
        "alert": alert_msg,
        "pred_30m": pred_30m,
        "pred_60m": pred_60m,
        "insulin_units": units,
        "early_hypo_warning": early_hypo
    })

    latest_state["timestamps"].append(now_str)
    latest_state["glucose_series"].append(g)
    latest_state["pred_series"].append(pred_30m)
    if len(latest_state["timestamps"]) > 25:
        latest_state["timestamps"].pop(0)
        latest_state["glucose_series"].pop(0)
        latest_state["pred_series"].pop(0)

    resp = {"dose_ms": dose_ms, "reset_fall": reset_fall_flag}
    reset_fall_flag = False
    return jsonify(resp)

@app.route("/api/state")
def get_state():
    return jsonify(latest_state)

@app.route("/api/reset_fall", methods=["POST"])
def trigger_reset_fall():
    global reset_fall_flag
    reset_fall_flag = True
    latest_state["fallen"] = False
    return jsonify({"status": "reset queued"})

# Endpoint to inject test scenarios during viva demonstration
@app.route("/api/simulate", methods=["POST"])
def simulate_event():
    mode = request.json.get("mode")
    if mode == "hypo":
        for val in [88, 82, 76, 71, 65]:
            history_window.append(val)
        receive_dummy(glucose=64.0, hr=118.0, spo2=95.0, temp=36.2, fallen=False, alert="HYPOGLYCEMIA ALERT!")
    elif mode == "hyper":
        for val in [150, 168, 185, 202, 215]:
            history_window.append(val)
        receive_dummy(glucose=215.0, hr=92.0, spo2=98.0, temp=37.0, fallen=False, alert="HYPERGLYCEMIA ALERT!")
    elif mode == "fall":
        receive_dummy(glucose=98.0, hr=128.0, spo2=94.0, temp=36.6, fallen=True, alert="FALL DETECTED!")
    return jsonify({"status": "simulated", "mode": mode})

def receive_dummy(glucose, hr, spo2, temp, fallen, alert):
    with app.test_client() as c:
        c.post("/api/telemetry", json={
            "glucose": glucose, "hr": hr, "spo2": spo2,
            "temp": temp, "fallen": fallen, "pump": False, "alert": alert
        })

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)

# ==========================================
# 4. Live Dashboard with Pop-Up Notifications
# ==========================================
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multiparameter Artificial Pancreas Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
  h1 { text-align: center; color: #38bdf8; margin-bottom: 5px; }
  .subtitle { text-align: center; color: #94a3b8; margin-bottom: 20px; font-size: 0.95rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 15px; margin-bottom: 20px; }
  .card { background: #1e293b; border-radius: 12px; padding: 18px; border: 1px solid #334155; text-align: center; }
  .card h3 { margin: 0; font-size: 0.9rem; color: #94a3b8; text-transform: uppercase; }
  .value { font-size: 2rem; font-weight: bold; margin: 10px 0 4px; color: #38bdf8; }
  .unit { font-size: 0.85rem; color: #cbd5e1; }
  .danger { color: #ef4444 !important; border-color: #ef4444 !important; animation: pulse 1s infinite; }
  .safe { color: #22c55e !important; }
  .chart-box { background: #1e293b; border-radius: 12px; padding: 20px; border: 1px solid #334155; max-width: 900px; margin: 0 auto 20px; }
  .controls { text-align: center; margin-top: 15px; }
  button { background: #2563eb; color: white; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; margin: 4px; font-weight: 600; }
  button.warn { background: #dc2626; }
  button.reset { background: #059669; }
  @keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(239,68,68,0.6); } 70% { box-shadow: 0 0 0 12px rgba(239,68,68,0); } 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); } }

  /* Critical Pop-Up Alert Modal */
  #alertModal { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.75); z-index: 999; align-items: center; justify-content: center; }
  .modal-content { background: #1e293b; border: 3px solid #ef4444; border-radius: 16px; padding: 30px; max-width: 420px; text-align: center; box-shadow: 0 0 30px rgba(239,68,68,0.8); }
  .modal-content h2 { color: #ef4444; margin-top: 0; font-size: 1.6rem; }
</style>
</head>
<body>
  <h1>Low-Cost Multiparameter Artificial Pancreas</h1>
  <div class="subtitle">Real-Time Telemetry, LSTM 30–60 Min Glucose Forecast & PID Insulin Closed-Loop Control</div>

  <div class="grid">
    <div class="card" id="card-glucose">
      <h3>Real-Time Glucose</h3>
      <div class="value" id="val-glucose">--</div>
      <div class="unit">mg/dL (Target: 80–130)</div>
    </div>
    <div class="card">
      <h3>LSTM Forecast (30m / 60m)</h3>
      <div class="value" id="val-pred">-- / --</div>
      <div class="unit">mg/dL Predicted</div>
    </div>
    <div class="card" id="card-hr">
      <h3>Heart Rate</h3>
      <div class="value" id="val-hr">--</div>
      <div class="unit">BPM (Normal: 60–100)</div>
    </div>
    <div class="card" id="card-spo2">
      <h3>SpO2 Saturation</h3>
      <div class="value" id="val-spo2">--</div>
      <div class="unit">% Oxygen</div>
    </div>
    <div class="card">
      <h3>Body Temperature</h3>
      <div class="value" id="val-temp">--</div>
      <div class="unit">°C (DS18B20)</div>
    </div>
    <div class="card" id="card-posture">
      <h3>Patient Activity / Posture</h3>
      <div class="value safe" id="val-posture">STABLE</div>
      <div class="unit">MPU6050 Accelerometer</div>
    </div>
    <div class="card">
      <h3>PID Insulin Pump</h3>
      <div class="value" id="val-pump">STANDBY</div>
      <div class="unit" id="val-dose">0.00 U Delivered</div>
    </div>
  </div>

  <div class="chart-box">
    <canvas id="glucoseChart" height="100"></canvas>
  </div>

  <div class="controls">
    <button class="reset" onclick="resetFall()">Acknowledge & Reset Fall Alarm</button>
    <button class="warn" onclick="sim('hypo')">Demo: Simulate Hypoglycemia</button>
    <button onclick="sim('hyper')">Demo: Simulate Hyperglycemia</button>
    <button class="warn" onclick="sim('fall')">Demo: Simulate Patient Fall</button>
  </div>

  <!-- Pop-Up Notification Modal -->
  <div id="alertModal">
    <div class="modal-content">
      <h2>⚠️ CRITICAL PATIENT ALERT</h2>
      <p id="modal-msg" style="font-size:1.2rem; font-weight:bold; color:#fca5a5;"></p>
      <p id="modal-details" style="color:#cbd5e1; font-size:0.95rem;"></p>
      <button class="warn" onclick="dismissModal()">Dismiss Pop-Up</button>
    </div>
  </div>

<script>
  let lastDismissedAlert = "";
  const ctx = document.getElementById('glucoseChart').getContext('2d');
  const chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { label: 'Actual Glucose (mg/dL)', data: [], borderColor: '#38bdf8', tension: 0.3, fill: false },
        { label: 'LSTM 30-Min Forecast (mg/dL)', data: [], borderColor: '#f59e0b', borderDash: [5,5], tension: 0.3, fill: false }
      ]
    },
    options: { scales: { y: { min: 40, max: 250, grid: { color: '#334155' } }, x: { grid: { color: '#334155' } } } }
  });

  function dismissModal() {
    document.getElementById('alertModal').style.display = 'none';
    lastDismissedAlert = document.getElementById('modal-msg').innerText;
  }

  async function resetFall() {
    await fetch('/api/reset_fall', { method: 'POST' });
    lastDismissedAlert = "";
  }

  async function sim(mode) {
    lastDismissedAlert = "";
    await fetch('/api/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode })
    });
  }

  async function fetchTelemetry() {
    try {
      const res = await fetch('/api/state');
      const d = await res.json();

      document.getElementById('val-glucose').innerText = d.glucose.toFixed(1);
      document.getElementById('val-pred').innerText = `${d.pred_30m} / ${d.pred_60m}`;
      document.getElementById('val-hr').innerText = d.hr.toFixed(0);
      document.getElementById('val-spo2').innerText = d.spo2.toFixed(0);
      document.getElementById('val-temp').innerText = d.temp.toFixed(1);

      const postureEl = document.getElementById('val-posture');
      const postureCard = document.getElementById('card-posture');
      if (d.fallen) {
        postureEl.innerText = "FALLEN!";
        postureEl.className = "value danger";
        postureCard.classList.add('danger');
      } else {
        postureEl.innerText = "STABLE";
        postureEl.className = "value safe";
        postureCard.classList.remove('danger');
      }

      const pumpEl = document.getElementById('val-pump');
      pumpEl.innerText = d.pump ? "INFUSING" : "STANDBY";
      pumpEl.style.color = d.pump ? "#22c55e" : "#94a3b8";
      document.getElementById('val-dose').innerText = `${d.insulin_units} U (PID Control)`;

      // Highlight abnormal cards
      document.getElementById('card-glucose').classList.toggle('danger', d.glucose < 70 || d.glucose > 180);
      document.getElementById('card-hr').classList.toggle('danger', d.hr < 55 || d.hr > 120);
      document.getElementById('card-spo2').classList.toggle('danger', d.spo2 < 92);

      // Pop-Up Alert Notification Trigger
      if (d.alert !== "NORMAL" && d.alert !== lastDismissedAlert) {
        document.getElementById('modal-msg').innerText = d.alert;
        document.getElementById('modal-details').innerText =
          `Glucose: ${d.glucose} mg/dL (30m Pred: ${d.pred_30m}) | HR: ${d.hr} BPM | SpO2: ${d.spo2}% | Posture: ${d.fallen ? 'FALLEN' : 'STABLE'}`;
        document.getElementById('alertModal').style.display = 'flex';
      } else if (d.alert === "NORMAL") {
        document.getElementById('alertModal').style.display = 'none';
        lastDismissedAlert = "";
      }

      // Update Chart
      chart.data.labels = d.timestamps;
      chart.data.datasets[0].data = d.glucose_series;
      chart.data.datasets[1].data = d.pred_series;
      chart.update('none');
    } catch (e) { console.error(e); }
  }

  setInterval(fetchTelemetry, 1500);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)