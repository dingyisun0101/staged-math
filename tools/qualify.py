#!/usr/bin/env python3
"""Check the independent mathematical stack without running historical producers."""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CPU_FEATURES = 'cpu,sparse,serde,structures,algorithms,formulations,transforms,random-streams'


def main():
    """Check each approved layer and retain exact commands and failure logs sequentially."""
    output = Path(os.environ.get('STAGED_VERIFICATION_DIR', ROOT / 'target/verification'))
    output.mkdir(parents=True, exist_ok=True)
    commands = [
        ['cargo', 'fmt', '--all', '--check'],
        ['cargo', 'test', '--locked', '--workspace', '--features', CPU_FEATURES],
        ['cargo', 'test', '--locked', '-p', 'staged-math', '--no-default-features'],
        ['cargo', 'test', '--locked', '-p', 'staged-math-consumer', '--no-default-features', '--features', 'scalar-cpu', '--test', 'scalar_sources'],
    ]
    for feature in ['deferred', 'tensor', 'cpu', 'sparse', 'serde', 'structures', 'matrix-products', 'cpu,matrix-products', 'algorithms', 'formulations', 'transforms', 'random-streams']:
        commands.append(['cargo', 'check', '--locked', '-p', 'staged-math', '--no-default-features', '--features', feature])
    commands += [
        ['cargo', '+1.97.0', 'check', '--locked', '-p', 'staged-math', '--features', CPU_FEATURES],
        ['cargo', 'clippy', '--locked', '--workspace', '--all-features', '--all-targets', '--', '-D', 'warnings'],
        ['cargo', 'doc', '--locked', '-p', 'staged-math', '--all-features', '--no-deps'],
        [sys.executable, 'tools/audit_public_api.py'],
        [sys.executable, 'tools/audit_effects.py'],
        [sys.executable, 'tools/audit_operation_completion.py'],
        [sys.executable, 'tools/check_boundaries.py'],
        [sys.executable, 'tools/check_docs.py'],
    ]
    environment = os.environ.copy()
    environment['RUSTDOCFLAGS'] = '-D warnings'
    receipt = []
    for index, command in enumerate(commands, 1):
        print(f'[{index}/{len(commands)}] {" ".join(command)}', flush=True)
        with (output / f'{index:02}.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        receipt.append({'command': command, 'exit_code': result.returncode})
        (output / 'commands.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if result.returncode:
            print((output / f'{index:02}.log').read_text()[-10000:])
            raise SystemExit(result.returncode)
    print(f'Qualification PASS; logs: {output}')


if __name__ == '__main__':
    main()
