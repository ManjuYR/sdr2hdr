#requires -Version 7.4
param([string]$Python = '.\.venv\Scripts\python.exe')

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

function Get-CandidateTree {
    # Only a fully staged change can be attested. Untracked footage stays local.
    if (git diff --no-ext-diff --no-textconv --name-only) { return }
    if (git ls-files --others --exclude-standard -- . ':(exclude)video/**') { return }
    git write-tree
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$oldPath = $env:PYTHONPATH
$oldUtf8 = $env:PYTHONUTF8
try {
    $env:PYTHONPATH = Join-Path $PWD 'src'
    $env:PYTHONUTF8 = '1'
    $tree = Get-CandidateTree
    git diff --no-ext-diff --no-textconv --check
    git diff --no-ext-diff --no-textconv --cached --check
    Get-Command ffmpeg, ffprobe -CommandType Application | Out-Null
    & $Python -m ruff check --select E9,F src scripts tests
    & $Python -m pytest tests -q -rs
    $output = Join-Path $PWD ('build/wheels/' + [guid]::NewGuid().ToString('N'))
    if (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue) {
        uv build --wheel --python $Python --out-dir $output
    } else {
        & $Python -m build --wheel --outdir $output
    }
    $wheels = @(Get-ChildItem -LiteralPath $output -File -Filter 'sdr2hdr-*.whl')
    if ($wheels.Count -ne 1) { throw 'Expected one sdr2hdr wheel.' }
    # Read the archive, never install or execute its contents here.
    $archive = [System.IO.Compression.ZipFile]::OpenRead($wheels[0].FullName)
    try {
        $paths = @($archive.Entries.FullName)
        foreach ($path in 'sdr2hdr/__init__.py', 'sdr2hdr/cli.py', 'sdr2hdr/gui.py') {
            if ($path -cnotin $paths) { throw "Missing wheel file: $path" }
        }
        if ($paths -cnotmatch '^(sdr2hdr/|sdr2hdr-[^/]+\.dist-info/)' -or
            $paths -match '(^|/)(\.codex-state|video|models|\.env[^/]*)(/|$)|\.(pt|onnx|pem|key|mp4|mkv)$') {
            throw 'Unexpected file in the wheel.'
        }
    } finally {
        $archive.Dispose()
    }
    Write-Output "Wheel directory: $output"
    if ($tree) {
        if ($tree -ne (Get-CandidateTree)) { throw 'The candidate changed during testing.' }
        Write-Output "TESTED_TREE=$tree"
    } else {
        Write-Warning 'Local checks passed with unstaged or untracked changes. No publishable test result.'
    }
} finally {
    $env:PYTHONPATH = $oldPath
    $env:PYTHONUTF8 = $oldUtf8
    Pop-Location
}
