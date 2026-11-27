# Virtual Vehicle Replica Dashboard

A real-time virtual vehicle telemetry and diagnostic dashboard combining multi-node ESP32 sensor hardware, MQTT + Node-RED data routing, Random Forest ECU state classification, and a Streamlit UI.

## Overview

- **Engine Node (`ESP1`):** Reads DS18B20 (temp), dual A3144 Hall sensors, BMP280, HX710B (air pressure), 10K rotary potentiometer, MQ135 (with a 5V buck converter and 1MΩ piezo clamp/bleed setup), and a 27mm piezo disc.
- **Battery Node (`ESP2`):** Monitors a 12V 3S Li-ion pack via voltage sensing, ACS712 20A, and INA219 (I2C) over a shared ground and buck-regulated power rails.
- **Gateway (`ESP3`):** Aggregates telemetry from `ESP1` and `ESP2`, publishes JSON payloads over MQTT to **Node-RED**, and feeds live data to the **Streamlit** dashboard (alongside built-in simulation support).
- **ML Diagnostics:** Uses a trained Random Forest classifier (`models/ecu_rf_classifier.joblib`) to classify ECU communication health.

## Project Structure

```text
├── .streamlit/
│   └── config.toml
├── data/
│   └── ecu_comm_dataset.csv
├── models/
│   ├── ecu_rf_classifier.joblib
│   └── model_metadata.json
├── src/
│   ├── ai_engine.py
│   └── telemetry.py
├── app.py
├── train_model.py
├── requirements.txt
└── LICENSE
```

## Hardware & Connections Summary

> **Safety Note:** ESP32 GPIOs are 3.3V-safe. Use buck converters, voltage dividers, and clamping components where required, and tie grounds together cleanly.

| Node | Key Sensors / Modules | Interface / Notes |
| :--- | :--- | :--- |
| **ESP1 (Engine)** | DS18B20, 2x A3144, BMP280, HX710B, 10K Pot, MQ135, 27mm Piezo | 1-Wire, Digital (`INPUT_PULLUP`), I2C (`21`/`22`), Serial/ADC; 5V buck for MQ135; 1MΩ resistor on piezo |
| **ESP2 (Battery)** | 12V 3S Li-ion + Buck, Voltage Sensor, ACS712 20A, INA219 | ADC (scaled ≤3.3V) & I2C (`21`/`22`) |
| **ESP3 (Gateway)** | ESP1 & ESP2 link → MQTT → Node-RED → Dashboard | Publishes JSON topics to broker for Node-RED & Streamlit |

## Quick Start

1. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train or verify the model (if retraining)**
   ```bash
   python train_model.py
   ```

3. **Run the Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```

4. **Connect live hardware (optional)**
   - Run your MQTT broker and import your Node-RED flow to subscribe to telemetry topics and expose live data to `src/telemetry.py` / `app.py`.

## Tech Stack

`Python` · `Streamlit` · `scikit-learn` · `joblib` · `pandas` · `numpy` · `Plotly` · `ESP32` · `MQTT` · `Node-RED`

## Contributing & License

Forks, issues, and pull requests are welcome. See `LICENSE` for usage details.