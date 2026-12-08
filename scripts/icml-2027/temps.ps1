# Log CPU temperature (ACPI \_TZ.THRM), total CPU load and free space on C: every 30 s until the stop file exists.
param([Parameter(Mandatory)][string]$Stop, [Parameter(Mandatory)][string]$Out, [int]$Seconds = 30)
"time`ttemp_c`tcpu_pct`tc_free_gb" | Set-Content $Out
while (-not (Test-Path $Stop)) {
    $t = Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation | Where-Object Name -eq '\_TZ.THRM'
    $c = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
    "{0}`t{1:N1}`t{2}`t{3:N1}" -f (Get-Date -Format s), ($t.HighPrecisionTemperature / 10 - 273.15), $c, ((Get-PSDrive C).Free / 1GB) | Add-Content $Out
    Start-Sleep $Seconds
}
