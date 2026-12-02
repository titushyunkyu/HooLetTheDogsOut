# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The ECE capstone team uses the raw radar dashboard during bench tests, field tests, and demonstrations to check the radar feed and investigate unexpected returns. Demo evaluators use the dashboard to see what the sensor is reporting and understand the evidence shown on screen.

## Product Purpose

The live radar dashboard gives the team an immediate view of the latest TI radar point cloud. A successful session makes it easy to see whether frames are arriving, inspect where returns appear, read their radial Doppler, and spot malformed or missing frames.

## Operating Context

- The dashboard in `radar_live_dashboard.py` serves a browser view from a Python process. It can run with the radar connected to a Raspberry Pi or Windows computer and be viewed from another device on the same network.
- `python radar_live_dashboard.py --demo` provides synthetic points for checking the interface without hardware. Hardware mode records the UART packets and point and frame CSVs while serving the dashboard.
- This brief covers the raw radar view. The capstone’s object-tracking dashboard is a separate interface.

## Capabilities and Constraints

- Show the newest raw frame in top-down X/Y and side Y/Z views. Coordinates are relative to the radar. Point inspection exposes XYZ, signed radial Doppler, and TI SNR units.
- Keep connection state, current frame and point counts, cumulative totals, and malformed and missing frame counts easy to scan during a live session.
- Keep the distinction between sensor returns, synthetic demo data, and downstream object tracks clear. The raw view provides no object classification or alert evidence on its own.

## Brand Commitments

Keep the interface utilitarian, clean, and low-key. Linear, Grafana, and Stripe’s dashboard are references for the restraint and clarity of an internal tool. Use plain operational language. No marketing flair, gradients, or animations. Live frame refresh serves the monitoring task.

## Product Principles

- Make data availability and acquisition problems apparent at a glance.
- Give the point cloud and its units priority so the team and evaluators can interpret the same evidence.
- Keep the interface quiet enough for sustained monitoring and clear enough for a first-time demo viewer.
