"""Provision pinned dependencies and launch only P2 on a Colab CUDA runtime."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def provision(root, run, deadline):
    run('git', '-C', root, 'submodule', 'update', '--init', '--depth', '1', 'third_party/Infinity')
    run(sys.executable, '-m', 'pip', 'install', '--quiet', '--no-input', 'transformers==4.55.4',
        'timm==0.9.6', 'typed-argument-parser', 'easydict', 'omegaconf', 'kornia', 'gputil',
        'colorama', 'sentencepiece', 'torch-fidelity==0.3.0', 'pandas', 'pyarrow', 'matplotlib', 'python-docx')
    run(sys.executable, '-m', 'pip', 'install', '--quiet', '--no-input', 'torch==2.11.0',
        'torchvision==0.26.0', 'torchaudio==2.11.0', '--index-url', 'https://download.pytorch.org/whl/cu130')
    run(sys.executable, '-u', __file__, '--root', root, '--fetch-only', '--deadline', str(deadline))


def fetch(root):
    from huggingface_hub import hf_hub_download, snapshot_download

    def verify(path, expected):
        if sha256(path) != expected:
            raise ValueError(f'Pinned file SHA-256 mismatch: {path.name}')

    def checkpoint(item):
        path = root / item['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or sha256(path) != item['sha256']:
            hf_hub_download('FoundationVision/infinity', path.name, revision=item['revision'],
                            local_dir=path.parent, force_download=path.is_file())
        verify(path, item['sha256'])
        print(f'Pinned checkpoint PASS {path.name}', flush=True)

    manifest = json.loads((root / 'manifests/checkpoints.json').read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(checkpoint, manifest['files']))
    text = manifest['text_encoder']
    destination = root / text['path']
    snapshot_download(text['repo'], revision=text['revision'], local_dir=destination,
                      allow_patterns=text['allow_patterns'], max_workers=2)
    for name, digest in text['sha256'].items():
        verify(destination / name, digest)
    print('Pinned T5 hashes PASS', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True, help='Absolute UTC unix seconds')
    parser.add_argument('--persistent-dir', type=Path, help='Private experiment directory for resume state')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--provision-only', action='store_true')
    mode.add_argument('--fetch-only', action='store_true', help=argparse.SUPPRESS)
    mode.add_argument('--generate', action='store_true')
    mode.add_argument('--metrics', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    env = {**os.environ, 'PYTHONPATH': str(root / 'src'), 'OMP_NUM_THREADS': '2',
           'MKL_NUM_THREADS': '2', 'MPLBACKEND': 'Agg', 'PYTORCH_ALLOC_CONF': 'expandable_segments:True'}

    def run(*values, check=True):
        remaining = args.deadline - time.time()
        if remaining <= 0:
            raise TimeoutError('P2 GPU wall-clock budget exhausted')
        return subprocess.run([str(value) for value in values], cwd=root, env=env,
                              check=check, timeout=remaining)

    if time.time() >= args.deadline:
        raise TimeoutError('P2 GPU wall-clock budget exhausted')
    if args.fetch_only:
        fetch(root)
        return 0
    run('nvidia-smi', '--query-gpu=name', '--format=csv,noheader')
    if args.provision_only:
        provision(root, run, args.deadline)
        return 0
    if args.persistent_dir is None:
        parser.error('Specify the private experiment directory with --persistent-dir')
    output = args.persistent_dir.resolve()
    drive = Path('/content/drive')
    if drive in output.parents and not drive.is_mount():
        parser.error('The selected Drive path is not mounted')
    if output == root or root in output.parents:
        parser.error('Use a separate private directory outside the source checkout')
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.generate:
        return run(sys.executable, '-u', root / 'scripts/p2_generate.py', '--root', root,
                   '--out', output, '--deadline', str(int(args.deadline) - 30), check=False).returncode
    return run(sys.executable, '-u', root / 'scripts/p2_metrics.py', '--output', output).returncode


if __name__ == '__main__':
    raise SystemExit(main())
