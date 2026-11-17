# Optional cleanup, DRY RUN by default. Examples:
#   .\live_demo_v8\cleanup_live_tracker.ps1
#   .\live_demo_v8\cleanup_live_tracker.ps1 -Apply -RemoveSessions
# Before Apply, ensure v8 is installed and tested. No archive is created.
param([switch]$Apply, [switch]$RemoveSessions,
      [switch]$RemoveCampaignData,
      [string]$ProjectRoot = (Get-Location).Path)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $ProjectRoot).Path
Push-Location $root
try {
    if ((git branch --show-current).Trim() -ne 'live-tracker') {
        throw 'Refusing to clean outside live-tracker.'
    }
    $protected = @('helloworld.txt','live_doppler.py',
      'test_compensate\compensate.py','pi_radar_imu_tracking.py',
      'postcomp_filter.py','object_tracker.py','alert_logic.py',
      'tracking_live_doppler.py','tracking_panel.py','ti_target_decode.py')
    foreach ($p in $protected) {
        if (-not (Test-Path -LiteralPath $p)) {
            throw "Missing required file $p. Install v8 before cleanup."
        }
    }
    $folders = @('alert_ready','alert_debug_v3','alert_stable_v4',
        'alert_clutter_v5','backup_tracking_v6','hooletthedogsout_tracking_v1',
        'compensated_object_tracking_plotter','track_test','__pycache__',
        'campaign_data_old','compensated_tracking_v7','configs')
    $files = @('awr6843aop_range_tuning_pack.zip',
        'radar_ab_01_vs_04_pack.zip','compare_ab_tests.py','run_ab_tests.ps1',
        'radar_playback.py','plot_radar_points.py','pi_radar_imu_pov.py',
        'pi_radar_imu_live_backup.py','study_campaign.py.bak',
        'study_campaign_backup.py','study_campaign.py',
        'example_test_manifest_198_trials.csv','README_FINAL.txt',
        'gitignore_addition.txt',
        'hooletthedogsout_bno085_addon.zip',
        'hooletthedogsout_campaign_fixed.zip',
        'hooletthedogsout_final_campaign_fix.zip',
        'hooletthedogsout_test_campaign.zip')
    if ($RemoveSessions) { $folders += 'sessions' }
    if ($RemoveCampaignData) { $folders += 'campaign_data' }
    $targets = @($folders + $files | Where-Object { Test-Path -LiteralPath $_ })
    if ($targets.Count -eq 0) {
        Write-Host 'No matched old files/folders to remove.'
    } else {
        Write-Host 'These paths will be permanently removed:'
        $targets | ForEach-Object { Write-Host ('  ' + $_) }
        if (-not $Apply) {
            Write-Host 'DRY RUN ONLY. Use -Apply to delete; add -RemoveSessions to delete previous recordings, or -RemoveCampaignData for old campaigns.'
        } else {
            foreach ($item in $targets) {
                Remove-Item -LiteralPath $item -Recurse -Force
                Write-Host "Removed $item"
            }
        }
    }
    Write-Host 'helloworld.txt and teammate compensation files were protected.'
    Write-Host 'Review: git status --short'
} finally { Pop-Location }
