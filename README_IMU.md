# Raspberry Pi and sensor setup

The live program uses a Raspberry Pi 5, a BNO085 breakout, and a TI AWR6843AOPEVM running TI 3D People Tracking firmware. For a radar that needs flashing, use the bundled [3D People Tracking firmware](3D_People_Tracking/prebuilt_binaries/3D_people_track_6843_demo.bin) for the 6843 with TI UniFlash. Live tracking loads [the project’s radar configuration](config04_AOP_8m.cfg) over the Enhanced CLI port.

## Wire the IMU

Power off the Pi before wiring. Mount the IMU and radar rigidly together. The project’s compensation settings expect the IMU to be rotated 180° from the radar about the vertical axis.

| BNO085 breakout | Raspberry Pi 5 physical header |
| --- | --- |
| VIN | 1 (3.3 V) |
| GND | 6 (GND) |
| SDA | 3 (GPIO2 / SDA1) |
| SCL | 5 (GPIO3 / SCL1) |

Leave P0 and P1 in the default I²C mode (both low).

## Enable I²C

```bash
sudo apt update
sudo apt install -y i2c-tools python3-venv
sudo raspi-config
```

Enable I²C under **Interface Options**. Add `dtparam=i2c_arm_baudrate=400000` to the active section of `/boot/firmware/config.txt` and reboot. Run `sudo i2cdetect -y 1` and look for address `4a`, the BNO085 library’s default.

Connect the radar over USB. Close any program using its serial ports and reset the board before loading the configuration. Start the [live tracking command](README.md#live-tracking). The dashboard shows the IMU status and updates as samples arrive.
