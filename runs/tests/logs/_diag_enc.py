import sys, locale, subprocess, os, json, pathlib

out = {
    "utf8_mode": sys.flags.utf8_mode,
    "preferred": locale.getpreferredencoding(False),
    "stdout_enc": sys.stdout.encoding,
    "PYTHONUTF8": os.environ.get("PYTHONUTF8"),
    "PYTHONIOENCODING": os.environ.get("PYTHONIOENCODING"),
    "fs": sys.getfilesystemencoding(),
}
raw = subprocess.run(
    [r"C:\Windows\System32\powercfg.exe", "/query", "SCHEME_CURRENT", "SUB_SLEEP", "HIBERNATEIDLE"],
    capture_output=True,
)
out["stdout_bytes_head"] = list(raw.stdout[:16])
for enc in ("utf-8", "gbk", "cp936", "cp437"):
    try:
        out[enc] = raw.stdout.decode(enc)[:160]
    except Exception as e:
        out[enc] = f"ERR {type(e).__name__}: {e}"

path = pathlib.Path(r"D:\Desktop\作业\COMP3057\3057Project\state\diag-enc.json")
path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
