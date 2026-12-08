"""Run all reproduction experiments in sequence.

Usage: python run_all.py
For a quick smoke test:  python run_all.py --quick
"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, 'experiments')
PY = sys.executable
quick = '--quick' in sys.argv


def run(script, *extra):
    print(f"\n========== {script} ==========", flush=True)
    subprocess.run([PY, os.path.join(EXP, script), *extra], check=True)


if __name__ == '__main__':
    if quick:
        run('run_accuracy.py', '--seeds', '10', '--regions', 'mariana')
        run('run_ablation.py', '--regions', 'mariana')
        run('run_analysis.py', '--regions', 'mariana')
    else:
        run('run_accuracy.py')
        run('run_ablation.py')
        run('run_analysis.py')
    print("\nAll experiments complete. See results/ and figures/.", flush=True)