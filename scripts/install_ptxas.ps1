# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

param([Parameter(Mandatory)][string]$Tools)

$ErrorActionPreference = 'Stop'
$dir = Join-Path $Tools 'ptxas-13.3.73'
$exe = Join-Path $dir 'ptxas.exe'
if (Test-Path -LiteralPath $exe) { return }
$package = [IO.Path]::GetTempFileName()
try {
    $uri = 'https://files.pythonhosted.org/packages/79/89/97eb797bb8bdee1d4e74069d072c24b79ae90c012fa3b539f2a7ccecf6cf/nvidia_cuda_nvcc-13.3.73-py3-none-win_amd64.whl'
    Invoke-WebRequest -Uri $uri -OutFile $package -UseBasicParsing
    if ((Get-FileHash -LiteralPath $package).Hash -ne '3d9da631bcac3dee49d1357b84cd05abe56aa3ccf76b05a7df8a80ef78addcb5') {
        throw 'Unexpected SHA-256 for the NVIDIA offline assembler package.'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($package)
    try {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('nvidia/cu13/bin/ptxas.exe'), "$exe.tmp", $true)
        Move-Item -LiteralPath "$exe.tmp" -Destination $exe -Force
    } finally { $archive.Dispose() }
} finally { Remove-Item -LiteralPath $package }
