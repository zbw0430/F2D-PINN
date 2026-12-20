"""Exercise the training scripts on CPU with no download or external data."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
        for wells in (None, 0, 2, 4, 8):
            script = {None: 'forward.py', 4: 'sur+4well.py'}.get(wells, 'sur+8well.py')
            cmd = [sys.executable, str(root / script), '--quick']
            if script == 'sur+8well.py':
                cmd.extend(['--wells', str(wells)])
            result = subprocess.run(cmd, env=env, cwd=tmp, stdout=subprocess.PIPE,
                                    text=True, check=True)
            marker = 'PASS forward and FMM' if wells is None else f'PASS inversion wells={wells}'
            if marker not in result.stdout.splitlines():
                raise RuntimeError(f'{marker} missing from output.\n{result.stdout}')
            if wells is None:
                for node in (1, 18, 34, 51, 68):
                    if f"FMM grid node (x, z): ({node}, 0)" not in result.stdout:
                        raise RuntimeError(f"Missing expected FMM node {node}")
            print(marker, flush=True)
    print('PASS: all five CPU checks completed.')


if __name__ == '__main__':
    main()
