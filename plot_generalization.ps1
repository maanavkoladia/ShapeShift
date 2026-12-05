param(
    [string]$Results = "results_generalization",
    [string]$CnnResults = "results_cnn_mapping"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms.DataVisualization

function New-Chart($Title, $Subtitle) {
    $chart = [System.Windows.Forms.DataVisualization.Charting.Chart]::new()
    $chart.Size = [System.Drawing.Size]::new(1280, 740)
    $chart.BackColor = [System.Drawing.Color]::White
    $titleItem = $chart.Titles.Add($Title)
    $titleItem.Font = [System.Drawing.Font]::new("Segoe UI", [single]18, [System.Drawing.FontStyle]::Bold)
    $subtitleItem = $chart.Titles.Add($Subtitle)
    $subtitleItem.Font = [System.Drawing.Font]::new("Segoe UI", 11)
    $legend = $chart.Legends.Add("legend")
    $legend.Docking = "Bottom"
    $legend.Font = [System.Drawing.Font]::new("Segoe UI", 11)
    return $chart
}

function Add-Area($Chart, $Name, $AxisTitle) {
    $area = $Chart.ChartAreas.Add($Name)
    $area.AxisX.IsReversed = $true
    $area.AxisX.Interval = 1
    $area.AxisX.MajorGrid.Enabled = $false
    $area.AxisX.LabelStyle.Font = [System.Drawing.Font]::new("Segoe UI", 11)
    $area.AxisY.Minimum = 0
    $area.AxisY.Title = $AxisTitle
    $area.AxisY.TitleFont = [System.Drawing.Font]::new("Segoe UI", 11)
    $area.AxisY.LabelStyle.Font = [System.Drawing.Font]::new("Segoe UI", 10)
    $area.AxisY.MajorGrid.LineColor = [System.Drawing.Color]::LightGray
    $area.AxisY.IsMarginVisible = $true
}

function Add-Series($Chart, $Name, $Label, $Area, $Color, $Rows, $ShowInLegend = $true) {
    $series = $Chart.Series.Add($Name)
    $series.ChartArea = $Area
    $series.ChartType = "Bar"
    $series.Color = [System.Drawing.ColorTranslator]::FromHtml($Color)
    $series.LegendText = $Label
    $series.IsVisibleInLegend = $ShowInLegend
    $series.Font = [System.Drawing.Font]::new("Segoe UI", 10)
    foreach ($row in $Rows) {
        $index = $series.Points.AddXY($row.Label, $row.Value)
        $series.Points[$index].Label = $row.Annotation
    }
}

$comparison = Import-Csv (Join-Path $Results "comparison.csv") |
    Where-Object { $_.switch_cost -eq "16" }
$cnnComparison = Import-Csv (Join-Path $CnnResults "cnn_comparison.csv") |
    Where-Object { $_.switch_cost -eq "16" }
$timings = Import-Csv (Join-Path $Results "timings.csv")
$names = [ordered]@{vgg16 = "VGG-16"; decoder_prefill = "Decoder prefill"; decoder_decode = "Decoder decode"}
$blue = "#235FA4"
$orange = "#AE5823"
$teal = "#147D76"
$gray = "#667587"
$savePath = (Resolve-Path $Results).Path

$execution = New-Chart "Cycle savings from exact scheduling" "Fixed 128 x 128 baseline | 16-cycle mode transition"
try {
    Add-Area $execution "execution" "Fewer simulated GEMM cycles (%)"
    $execution.ChartAreas["execution"].AxisY.Maximum = 45
    $execution.ChartAreas["execution"].AxisY.Interval = 10
    foreach ($rate in @(128, 32)) {
        $rows = @(
            foreach ($batch in @(1, 8)) {
                $baseline = $cnnComparison | Where-Object {
                    $_.policy -eq "optimal" -and $_.bandwidth -eq "$rate" -and $_.batch -eq "$batch"
                }
                $value = 100 * (1 - 1 / [double]$baseline.speedup_vs_fixed)
                @{Label = "ResNet-50, batch $batch"; Value = $value; Annotation = "{0:F1}%" -f $value}
            }
            foreach ($case in $names.GetEnumerator()) {
                $baseline = $comparison | Where-Object {
                    $_.policy -eq "exact" -and $_.bandwidth -eq "$rate" -and $_.workload -eq $case.Key
                }
                $value = 100 * (1 - 1 / [double]$baseline.speedup_vs_fixed)
                @{Label = $case.Value; Value = $value; Annotation = "{0:F1}%" -f $value}
            }
        )
        $color = if ($rate -eq 128) { $blue } else { $teal }
        Add-Series $execution "io$rate" "$rate I/O words/cycle" "execution" $color $rows
    }
    $execution.SaveImage((Join-Path $savePath "execution_savings.png"), "Png")
} finally {
    $execution.Dispose()
}

$tradeoff = New-Chart "Profiling time and schedule quality" "Cold wave cache | 128 I/O words/cycle | 16-cycle mode transition"
try {
    Add-Area $tradeoff "time" "Planning wall time (seconds)"
    Add-Area $tradeoff "regret" "Extra simulated cycles vs. exhaustive profiling (%)"
    $policies = @(
        @{Key = "exact"; Label = "Exhaustive"; Color = $gray},
        @{Key = "mlp_shortlist"; Label = "MLP shortlist"; Color = $blue},
        @{Key = "heuristic_shortlist"; Label = "Matched heuristic"; Color = $orange}
    )
    foreach ($policy in $policies) {
        $times = @(
            foreach ($case in $names.GetEnumerator()) {
                $item = $timings | Where-Object { $_.policy -eq $policy.Key -and $_.workload -eq $case.Key }
                $value = [double]$item.seconds
                @{Label = $case.Value; Value = $value; Annotation = "{0:F1}s" -f $value}
            }
        )
        $quality = @(
            foreach ($case in $names.GetEnumerator()) {
                $item = $comparison | Where-Object {
                    $_.policy -eq $policy.Key -and $_.workload -eq $case.Key -and $_.bandwidth -eq "128"
                }
                $value = 100 * [double]$item.excess_vs_exact
                @{Label = $case.Value; Value = $value; Annotation = "{0:F3}%" -f $value}
            }
        )
        Add-Series $tradeoff "$($policy.Key)_time" $policy.Label "time" $policy.Color $times
        Add-Series $tradeoff "$($policy.Key)_regret" $policy.Label "regret" $policy.Color $quality $false
    }
    $regretMaximum = ($comparison | Where-Object {
        $_.bandwidth -eq "128" -and $_.policy -in @("exact", "mlp_shortlist", "heuristic_shortlist")
    } | ForEach-Object { 100 * [double]$_.excess_vs_exact } | Measure-Object -Maximum).Maximum
    $tradeoff.ChartAreas["regret"].AxisY.Maximum = [Math]::Max(0.005, 0.005 + $regretMaximum)
    $tradeoff.ChartAreas["regret"].AxisY.Interval = 0.005
    $tradeoff.SaveImage((Join-Path $savePath "profiling_tradeoff.png"), "Png")
} finally {
    $tradeoff.Dispose()
}
