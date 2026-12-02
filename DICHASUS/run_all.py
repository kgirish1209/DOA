"""Re-run the DICHASUS experiments in order.  Results -> results/, figures -> figures/, report/figures/, slides/figs/.

E10 needs data/dichasus/015x/dichasus-0152.tfrecords (see README).  The first run builds a ~110 MB covariance
cache (~1 min); E10 then takes ~10 min, E13/E14 a few minutes each (Monte-Carlo simulations).
Run a subset with:  python run_all.py e14_slide_figures
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXPS = ["e10_dichasus_los", "e11_angle_vs_time", "e12_report_figures", "e13_report_extra", "e14_slide_figures"]
env = dict(os.environ, PYTHONIOENCODING="utf-8")
for e in EXPS:
    if len(sys.argv) > 1 and e not in sys.argv[1:]:
        continue
    t = time.time()
    print("=== %s" % e, flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, "experiments", e + ".py")], check=True, env=env)
    print("    done in %.0f s" % (time.time() - t), flush=True)
