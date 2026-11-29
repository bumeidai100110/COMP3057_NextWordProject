param([string]$Repo = "D:\Desktop\作业\COMP3057\3057Project")
Write-Output "REPO=[$Repo]"
Write-Output ("EXISTS=" + (Test-Path -LiteralPath $Repo))
function Foo { Write-Output "FUNC_OK" }
Foo