#!/usr/bin/env pwsh
# Requires: PowerShell 7+ recommended, but works on Windows PowerShell too.
param(
    [string]$Subset = ""    # optional relative subfolder inside test_cases/
)

# Resolve script directory and project root
$ScriptDir = Split-Path -Path $MyInvocation.MyCommand.Definition -Parent
$ProjectRoot = Resolve-Path "$ScriptDir\.."

$BaseTestDir = Join-Path $ProjectRoot "test_cases"
# If user gives a subset, interpret relative to test_cases/
if ($Subset -ne "") {
    $TestCasesDir = Join-Path $BaseTestDir $Subset
} else {
    $TestCasesDir = $BaseTestDir
}

$MainModule = "fairverify.main"

if (-not (Test-Path $TestCasesDir)) {
    Write-Host "No test cases directory found at $TestCasesDir"
    exit 0
}

$SpecsFound = $false
$HadError = 0

# Find *.toml files; Sort-Object to mimic `| sort`
$specs = Get-ChildItem -Path $TestCasesDir -Recurse -Filter *.toml | Sort-Object FullName

foreach ($spec in $specs) {
    $SpecsFound = $true

    # Display path relative to project root
    $displayPath = $spec.FullName.Replace("$ProjectRoot\", "")

    Write-Host "Evaluating spec $displayPath..."

    # Run python module with arguments; check exit code
    python -m $MainModule --spec $spec.FullName
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Error while evaluating $displayPath"
        $HadError = 1
    }
}

if (-not $SpecsFound) {
    Write-Host "No .toml test cases found under $TestCasesDir"
    exit 0
}

exit $HadError
