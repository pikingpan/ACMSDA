# Milestone watcher: exit as soon as the A+C batch has landed all 13 new runs
# (6 historical + 13 = 19 trajectory_*.json), or after 4.5 h.
# ASCII-only on purpose: Windows PowerShell 5.1 parses a BOM-less .ps1 as ANSI(GBK),
# so Chinese literals here would be mangled.
Set-Location 'F:\DSH_workspace\ACMSDA'
$t0 = Get-Date
$deadline = $t0.AddMinutes(270)
$n = 0
while ((Get-Date) -lt $deadline) {
    $n = (Get-ChildItem 'results\trajectory_*.json' |
          Where-Object { $_.Name -ne 'trajectory_summary.json' }).Count
    if ($n -ge 19) { break }
    Start-Sleep -Seconds 60
}
$n = (Get-ChildItem 'results\trajectory_*.json' |
      Where-Object { $_.Name -ne 'trajectory_summary.json' }).Count
Write-Host "milestone: traj=$n/19  elapsed=$([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min  now=$(Get-Date -Format 'HH:mm:ss')"
