# Tier-1 chained driver: wait for A+C, then figures, then patch, then B, then D, then re-analyze.
#
# NOTE: Windows PowerShell 5.1 parses a .ps1 WITHOUT a BOM as ANSI (GBK on this box),
# so every literal here is deliberately ASCII-only. Chinese log text would be mangled
# (and a Chinese *path* inside a .ps1 would break outright). Keep this file ASCII.
$ErrorActionPreference = 'Continue'
Set-Location 'F:\DSH_workspace\ACMSDA'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$py = 'D:\Code\Python3\python.exe'
$log = 'F:\DSH_workspace\ACMSDA\results\_tier1_chain.log'

function Log($m) {
    $line = "$(Get-Date -Format 'MM-dd HH:mm:ss')  $m"
    Add-Content -Path $log -Value $line -Encoding UTF8
    Write-Host $line
}
function RunPy($label, $pyargs, $outFile) {
    Log "--> $label"
    if ($outFile) {
        # NOT `> $outFile`: PS 5.1 redirection writes UTF-16LE, which the plain
        # UTF-8 reader then shows as garbage. Force UTF-8 (BOM) instead.
        & $py -W ignore @pyargs 2>&1 | Out-File -FilePath $outFile -Encoding UTF8
    } else {
        & $py -W ignore @pyargs 2>&1 | Out-File -FilePath $log -Encoding UTF8 -Append
    }
    Log "<-- $label  rc=$LASTEXITCODE"
}
function CountTraj {
    (Get-ChildItem 'results\trajectory_*.json' |
     Where-Object { $_.Name -ne 'trajectory_summary.json' }).Count
}

Log "======== tier-1 chain start ========"

# ---- 1) wait for the 13 A+C runs (6 historical + 13 = 19) ----
$t0 = Get-Date
$deadline = $t0.AddHours(6)
while ((Get-Date) -lt $deadline) {
    if ((CountTraj) -ge 19) { break }
    Start-Sleep -Seconds 60
}
$n = CountTraj
Log "A+C done: trajectory json = $n / 19  (waited $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) min)"
if ($n -lt 19) {
    Log "!! fewer than 19 runs landed - check results\_tier1_CA.log (this project has had silent missing runs twice)"
}

# ---- 2) A+C analysis and figures ----
RunPy 'analyze_trajectory (A+C)' @('code\analyze_trajectory.py') 'results\_traj_after_AC.txt'
RunPy 'make_paper_figs (A+C)'    @('code\make_paper_figs.py')    'results\_figs_after_AC.txt'

# ---- 3) B: patch first, then 3 image-side runs ----
RunPy 'add_shuffle_image' @('code\_add_shuffle_image.py')
RunPy 'tier1 B (3 runs)'  @('code\_run_tier1_B.py')

# ---- 4) D: 5 caption indices x 2 scripts ----
RunPy 'tier1 D (10 runs)' @('code\_run_tier1_D.py')
RunPy 'D report'          @('code\_tier1_D_report.py') 'results\_tier1_D_report.txt'

# ---- 5) full recompute ----
RunPy 'analyze_trajectory (final)' @('code\analyze_trajectory.py') 'results\_traj_final.txt'
RunPy 'make_paper_figs (final)'    @('code\make_paper_figs.py')    'results\_figs_final.txt'

Log "======== tier-1 chain end ========"
