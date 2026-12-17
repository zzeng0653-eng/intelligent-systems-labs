$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location "D:\9个课设\lr7"
$py = ".venv\Scripts\python.exe"
& $py eval.py --version trace_on  --tasks debug --runs 1 *>> serve\eval.log
& $py eval.py --version trace_off --tasks debug --runs 1 --no-tracing *>> serve\eval.log
& $py eval.py --version base      --runs 3 *>> serve\eval.log
& $py eval.py --version aa        --runs 3 *>> serve\eval.log
& $py eval.py --version candidate --runs 3 *>> serve\eval.log
& $py eval.py --version fix       --runs 3 *>> serve\eval.log
Write-Output "ALL DONE" *>> serve\eval.log
