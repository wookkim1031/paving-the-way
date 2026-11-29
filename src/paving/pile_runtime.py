"""Local inference or a Mac inference subprocess for a camera-equipped OrbStack VM."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from . import pile_model
from .config import REPO


class MacDetector:
    """Only the two image-analysis operations cross the VM boundary."""
    def __init__(self, directory, python, kind='paired', cup_offset=None):
        self.directory = directory
        self.kind = kind
        self.cup_offset = cup_offset
        self.command = ['mac', 'env', 'HF_HUB_OFFLINE=1', f'PYTHONPATH={REPO / "src"}']
        if os.environ.get('PAVING_MAC_HF_CACHE'):
            self.command.append('HF_HUB_CACHE=' + os.environ['PAVING_MAC_HF_CACHE'])
        if os.environ.get('PAVING_DATA_DIR'):
            self.command.append('PAVING_DATA_DIR=' + str(Path(os.environ['PAVING_DATA_DIR']).resolve()))
        self.command.extend([python, '-m', 'paving.pile_runtime'])
        self.request('check', {}, {})

    def request(self, operation, scans, args):
        # The run folder is shared with macOS; guest /tmp is not.
        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            folder = Path(tmp).resolve()
            for name, scan in scans.items():
                fields = {k: getattr(scan, k) for k in ('img', 'B', 'tbc', 'Rbc', 'K', 'D')}
                if getattr(scan, 'cam_in_tool', None) is not None:
                    fields['cam_in_tool'] = scan.cam_in_tool
                np.savez(folder / f'{name}.npz', **fields)
            (folder/'input.json').write_text(json.dumps({**args, 'cup_offset': self.cup_offset}, allow_nan=False))
            with (self.directory/'pile-inference.log').open('a') as log:
                try:
                    result = subprocess.run([*self.command, operation, str(folder), self.kind], cwd=REPO,
                                            stdout=log, stderr=log, timeout=180)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(f'Mac pile analysis timed out during {operation}') from exc
            if result.returncode:
                raise RuntimeError(f'Mac pile analysis failed; see {self.directory / "pile-inference.log"}')
            return json.loads((folder/'result.json').read_text())

    def propose(self, scan, plane_z):
        return self.request('overview', {'far': scan}, {'plane_z': plane_z})

    def match(self, far, close, candidates):
        return self.request('close', {'far': far, 'close': close}, {'candidates': candidates})


def local_detector(kind='paired', cup_offset=None):
    if kind == 'depth-first':
        from .pile_depth_first import DepthFirstDetector
        return DepthFirstDetector(cup_offset=cup_offset)
    return pile_model.Detector()


def open_detector(directory, kind='paired', *, cup_offset=None):
    python = os.environ.get('PAVING_MAC_PYTHON')
    return MacDetector(directory, python, kind, cup_offset) if python else local_detector(kind, cup_offset)


def worker(operation, folder, kind='paired'):
    args = json.loads((folder/'input.json').read_text())
    detector = local_detector(kind, args.get('cup_offset'))
    def scan(name):
        with np.load(folder / f'{name}.npz', allow_pickle=False) as data:
            return SimpleNamespace(**dict(data))
    if operation == 'check':
        result = True
    elif operation == 'overview':
        result = detector.propose(scan('far'), args['plane_z'])
    elif operation == 'close':
        result = detector.match(scan('far'), scan('close'), args['candidates'])
    else:
        raise ValueError(f'unknown pile operation: {operation}')
    (folder/'result.json').write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    worker(sys.argv[1], Path(sys.argv[2]), *(sys.argv[3:4]))
