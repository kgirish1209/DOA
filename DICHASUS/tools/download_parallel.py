"""Resumable parallel HTTP-range downloader for DaRUS (DICHASUS) files.

The DaRUS/S3 server limits each connection to ~0.15 MB/s; 16 parallel range requests give ~2 MB/s.
Usage:  python tools/download_parallel.py <darus_file_id> <output_path> [workers]
Parts are written to <output>.parts/ and joined at the end; re-running resumes."""
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 32 * 1024 * 1024


def resolve(file_id):
    """DaRUS answers with a 303 to a pre-signed S3 URL (valid 48 h)."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    try:
        opener.open("https://darus.uni-stuttgart.de/api/access/datafile/%s" % file_id)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307):
            return e.headers["Location"]
        raise
    raise RuntimeError("no redirect")


def size_of(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def fetch(url, start, end, path, tries=8):
    want = end - start + 1
    if os.path.exists(path) and os.path.getsize(path) == want:
        return want
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end)})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".tmp", "wb") as fh:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    fh.write(b)
            if os.path.getsize(path + ".tmp") == want:
                os.replace(path + ".tmp", path)
                return want
        except Exception as e:  # network hiccup: retry
            time.sleep(3 * (t + 1))
    raise RuntimeError("chunk %d-%d failed" % (start, end))


def main(file_id, out, workers=16):
    url = resolve(file_id)
    total = size_of(url)
    pdir = out + ".parts"
    os.makedirs(pdir, exist_ok=True)
    ranges = [(s, min(s + CHUNK, total) - 1) for s in range(0, total, CHUNK)]
    done = [0]
    lock = threading.Lock()
    t0 = time.time()

    def job(i):
        s, e = ranges[i]
        n = fetch(url, s, e, os.path.join(pdir, "%05d" % i))
        with lock:
            done[0] += n
            el = time.time() - t0
            print("  %6.1f / %.1f MB  (%.2f MB/s)" % (done[0] / 1e6, total / 1e6, done[0] / 1e6 / max(el, 1e-9)), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, range(len(ranges))))
    with open(out, "wb") as fo:
        for i in range(len(ranges)):
            with open(os.path.join(pdir, "%05d" % i), "rb") as fi:
                fo.write(fi.read())
    assert os.path.getsize(out) == total, "size mismatch"
    for f in os.listdir(pdir):
        os.remove(os.path.join(pdir, f))
    os.rmdir(pdir)
    print("done: %s (%d bytes)" % (out, total))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
