# HooLetTheDogsOut — add BNO085 to an existing Raspberry Pi live radar dashboard

**Use this add-on without overwriting your existing radar parser, dashboard, or Config 04 file.**

These files assume the existing repository root contains:

- `radar_live_dashboard.py` (existing working live dashboard)
- `dog_radar_point_logger_v2.py` (existing radar decoder)
- Your tested Config 04 `.cfg` file (use its actual path)

Copy the two `.py` files in this add-on to the same directory as the existing radar files.

## Wiring (turn Pi power OFF first)

| Adafruit BNO085 breakout | Pi 5 **physical** header pin |
| --- | --- |
| VIN | 1 (3.3V) |
| GND | 6 (GND) |
| SDA | 3 (GPIO2 / SDA1) |
| SCL | 5 (GPIO3 / SCL1) |

Do not put 5V on GPIO signal pins. Leave P0/P1 in the default I2C mode (low/low). Mount radar and BNO085 rigidly together; note the relative orientation of their coordinate axes.

## Raspberry Pi setup

```bash
sudo apt update
sudo apt install -y i2c-tools python3-venv
sudo raspi-config  # Interface Options -> I2C -> Enable
```

Per Adafruit's recommendation for BNO085 I2C, add `dtparam=i2c_arm_baudrate=400000` to the active section of `/boot/firmware/config.txt` (avoid duplicate conflicting entries) and reboot:

```bash
sudo nano /boot/firmware/config.txt
sudo reboot
```

Back in your existing cloned repository, if `.venv` already works:

```bash
./.venv/bin/python -m pip install -r requirements-imu.txt
sudo i2cdetect -y 1
./.venv/bin/python imu_test_pi.py
```

Expect I2C address `4a` (or `4b` with address pin changed). Rotate the breakout: quaternion and angular velocity should change. If I2C locks up, investigate wiring, 400kHz clock, or switch to an alternative transport; BNO085 I2C can be unreliable on Pi.

## Identify radar ports (already working on your Pi)

```bash
./.venv/bin/python -m serial.tools.list_ports -v
ls -l /dev/serial/by-id/
```

Use your **existing working** CLI (Enhanced) and data (Standard) paths. `/dev/ttyUSB0`/`/dev/ttyUSB1` below are **placeholders**. Use your known Config 04 path. Close any already-running radar dashboard before starting the combined program (only one process can open the ports). Reset the radar before loading the configuration.

```bash
./.venv/bin/python pi_radar_imu_live.py \
  --cli /dev/ttyUSB0 \
  --data /dev/ttyUSB1 \
  --cfg configs/04_AOP_range40_tx3dB_cfar4p5.cfg \
  --out sessions/combined_test_01 \
  --duration 60 \
  --imu --imu-hz 25
```

Dashboard on Pi: `http://localhost:5000`. On a laptop on the same trusted Wi-Fi: `http://PI_IP_ADDRESS:5000` where `hostname -I` yields the Pi IP.

Inspect output directory:
- `points.csv`: XYZ, Doppler, SNR, radar host timestamp + monotonic timestamp
- `frames.csv`: radar frame info + host monotonic timestamp
- `imu.csv`: quaternion (i,j,k,real), gyro (rad/s), acceleration (m/s^2) + Pi monotonic timestamp
- `frames.bin`: original framed UART packets
- `config_used.cfg`, `metadata.json`

**Important:** No radar/IMU motion compensation is implemented yet. Timestamps are OS read/arrival times, not hardware-synchronized sample times, and IMU acceleration includes gravity. This is a dual-stream logging and visualization milestone.

If the script reports `IMU WORKER FAILED`, check sensor setup first; radar logging may continue independently. For `Address already in use`, stop the old dashboard or use a different `--port` (e.g., 5001).

Don't commit `.venv/`, `sessions/`, or binary experiment captures to Git.
