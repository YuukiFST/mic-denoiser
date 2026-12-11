# CPU cost of the live process: cycles the process consumed over 30 s, as microseconds at the
# processor's nominal clock. The kernel's CPU-time counters advance in 15.6 ms ticks, which lock
# onto the 10 ms audio period and read anywhere from 0.03 to 0.9 s for the same binary; the cycle
# counter is charged at every context switch and does not alias.
param(
    [string]$Exe = $(if ($env:DENOISE_EXE) { $env:DENOISE_EXE } else { "runtime\target\release\denoise-rt.exe" }),
    [double]$Settle = 5,
    [double]$Window = 30
)
$ErrorActionPreference = "Stop"
Add-Type -Namespace Perf -Name Native -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool QueryProcessCycleTime(System.IntPtr process, out ulong cycles);
'@
$mhz = (Get-ItemProperty "HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0")."~MHz"
$process = Start-Process -FilePath $Exe -ArgumentList "run", "--model", "artifacts\model.onnx" `
    -PassThru -WindowStyle Hidden -RedirectStandardOutput ([System.IO.Path]::GetTempFileName())
try {
    $handle = $process.Handle
    Start-Sleep -Milliseconds ($Settle * 1000)
    [uint64]$before = 0
    [uint64]$after = 0
    if (-not [Perf.Native]::QueryProcessCycleTime($handle, [ref]$before)) { throw "QueryProcessCycleTime failed" }
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    Start-Sleep -Milliseconds ($Window * 1000)
    if (-not [Perf.Native]::QueryProcessCycleTime($handle, [ref]$after)) { throw "QueryProcessCycleTime failed" }
    $elapsed = $clock.Elapsed.TotalSeconds
    if ($process.HasExited) { throw "the live process exited early with code $($process.ExitCode)" }
    $micros = ($after - $before) / $mhz
    $perHop = $micros / ($elapsed * 100)
    '{{"cpu_us":{0},"cpu_us_per_hop":{1},"window_us":{2}}}' -f `
        [math]::Round($micros * $Window / $elapsed), [math]::Round($perHop), [math]::Round($elapsed * 1e6)
}
finally {
    if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force }
}
