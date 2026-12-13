# -*- coding: utf-8 -*-
"""fetch_page.ps1 — 用已登录的 Edge 会话抓页面（只读，不改任何东西）。

原理：Edge 的 Cookies 在运行时会独占锁定，所以需要先关掉 Edge，
把 profile 的只读副本拷到项目临时目录，再用 headless Edge 带着这份 cookie 访问。

用法（先关闭所有 Edge 窗口）：
    powershell -ExecutionPolicy Bypass -File dev\\fetch_page.ps1
    powershell -ExecutionPolicy Bypass -File dev\\fetch_page.ps1 -Url "https://..."

输出：
    .tmp_page.html      抓到的 HTML（UTF-8）
"""
param(
    [string]$Url = 'https://aibbs.thundersoft.com/article/category/Agent%20Lab',
    [string]$OutFile = 'E:\agent\LLM\.tmp_page.html'
)

$ErrorActionPreference = 'Stop'
$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
$userData = 'C:\Users\14059\AppData\Local\Microsoft\Edge\User Data'
$tmp = 'E:\agent\LLM\.tmp_edge'

if (-not (Test-Path $edge)) { Write-Host "找不到 Edge: $edge"; exit 1 }

$running = Get-Process msedge -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "Edge 还在运行（$($running.Count) 个进程），无法复制 Cookies。" -ForegroundColor Yellow
    Write-Host "请先关闭所有 Edge 窗口，再运行本脚本。" -ForegroundColor Yellow
    exit 2
}

if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
New-Item -ItemType Directory -Force -Path "$tmp\Default\Network" | Out-Null

foreach ($pair in @(
    @("$userData\Local State", "$tmp\Local State"),
    @("$userData\Default\Network\Cookies", "$tmp\Default\Network\Cookies"),
    @("$userData\Default\Preferences", "$tmp\Default\Preferences")
)) {
    if (Test-Path $pair[0]) {
        Copy-Item $pair[0] $pair[1] -Force
        Write-Host ("  拷贝 " + (Split-Path $pair[0] -Leaf))
    }
}

Write-Host "抓取：$Url"
& $edge --headless=new --disable-gpu --no-first-run `
    --user-data-dir="$tmp" --dump-dom $Url 2>$null |
    Out-File -FilePath $OutFile -Encoding utf8

$html = Get-Content $OutFile -Raw -Encoding UTF8
Write-Host ("页面长度：" + $html.Length)

if ($html -match 'accounts\.feishu\.cn|login\.feishu\.cn|请登录|扫码登录') {
    Write-Host "结果：仍然被重定向到登录页（cookie 可能已失效或被 ABE 加密阻断）" -ForegroundColor Yellow
} elseif ($html.Length -lt 500) {
    Write-Host "结果：内容过短，可能没抓到" -ForegroundColor Yellow
} else {
    Write-Host "结果：看起来抓到了内容" -ForegroundColor Green
}

Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "已保存：$OutFile"
