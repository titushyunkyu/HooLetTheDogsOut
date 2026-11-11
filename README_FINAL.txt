HooLetTheDogsOut – Final campaign script updates

Replace these two Python files in the repository root:
  study_campaign.py        -- manages the trial plan, retries, and output folders
  pi_radar_imu_live.py     -- collects radar and BNO085 data and refuses to overwrite recordings

DO NOT replace campaign_data/, your .cfg files, or your own venv.
DO NOT rerun campaign initialization if campaign_data/plan.json already exists.

Installation on Raspberry Pi (assuming ZIP copied to repository root):
  cd ~/HooLetTheDogsOut
  cp study_campaign.py study_campaign.py.bak
  cp pi_radar_imu_live.py pi_radar_imu_live.py.bak
  unzip -o hooletthedogsout_final_campaign_fix.zip
  ./.venv/bin/python -m py_compile study_campaign.py pi_radar_imu_live.py

Run:
  ./.venv/bin/python study_campaign.py status --root campaign_data
  ./.venv/bin/python study_campaign.py run --root campaign_data --app pi_radar_imu_live.py --cli /dev/ttyUSB0 --data /dev/ttyUSB1 --cfg configs/04_AOP_range40_tx3dB_cfar4p5.cfg --imu-hz 10 --max-trials 1

Replace serial ports and config path with your own previously working values.
Once the test works, repeat command without --max-trials 1 for entire campaign.
