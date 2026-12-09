import gzip
import os
import re
import subprocess
import tarfile

WORK = "/content/cel_qc"
os.makedirs(WORK, exist_ok=True)

DATASETS = {
    "GSE17612": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE17nnn/GSE17612/suppl/GSE17612_RAW.tar",
    "GSE53987": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE53nnn/GSE53987/suppl/GSE53987_RAW.tar",
    "GSE21138": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE21nnn/GSE21138/suppl/GSE21138_RAW.tar",
}

def parse_scandate(raw_bytes: bytes) -> str:
    txt = bytes(b for b in raw_bytes if 32 <= b <= 126).decode("ascii", errors="ignore")
    m1 = re.search(r"\b(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/([0-9]{2}|[0-9]{4})\b", txt)
    if m1:
        mm, dd, yy = m1.groups()
        if len(yy) == 2:
            yy = f"{1900 + int(yy) if int(yy) >= 90 else 2000 + int(yy):04d}"
        return f"{yy}-{mm}-{dd}"
    m2 = re.search(r"\b(20[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]))\b", txt)
    if m2:
        return m2.group(1)
    return "NA"

print("CEL_SCANDATE_CSV_START", flush=True)
print("cohort,gsm,scan_date,cel_file", flush=True)
for gse, url in DATASETS.items():
    print(f"# Downloading {gse}...", flush=True)
    tar_path = os.path.join(WORK, f"{gse}_RAW.tar")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", tar_path, url], check=True)
    with tarfile.open(tar_path, "r") as tf:
        for mem in tf.getmembers():
            if not mem.isfile():
                continue
            fn = os.path.basename(mem.name)
            if not re.search(r"\.cel(\.gz)?$", fn, re.I):
                continue
            m_gsm = re.search(r"(GSM\d+)", fn)
            gsm = m_gsm.group(1) if m_gsm else fn
            fobj = tf.extractfile(mem)
            if fobj is None:
                continue
            if fn.lower().endswith(".gz"):
                with gzip.GzipFile(fileobj=fobj) as gz:
                    head = gz.read(16384)
            else:
                head = fobj.read(16384)
            sdate = parse_scandate(head)
            print(f"{gse},{gsm},{sdate},{fn}", flush=True)
    os.remove(tar_path)
print("CEL_SCANDATE_CSV_END", flush=True)
