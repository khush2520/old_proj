"""Two independent scripted GateKeeper processes; no model service required."""
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile


def main():
    project = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='gatekeeper-memory-') as directory:
        root = Path(directory)
        shutil.copytree(project / 'demoapp', root / 'demoapp')
        env = dict(os.environ, GATEKEEPER_MEMORY='reasoning')
        for number in (1, 2):
            command = [sys.executable, '-m', 'harness.run', '--task', 'build',
                       '--scenario', 'discount', '--memory', 'reasoning',
                       '--root', str(root), '--outdir', f'traces/session-{number}']
            result = subprocess.run(command, cwd=project, env=env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            events = [json.loads(line) for line in
                      (root / f'traces/session-{number}/build-discount.jsonl').read_text().splitlines()]
            context = next(e for e in events if e['kind'] == 'context')
            verdict = next(e for e in events if e['kind'] == 'result')
            print(json.dumps(dict(session=number, context=context, verdict=verdict)))
        con = sqlite3.connect(root / '.gatekeeper/build/gated/discount/graph.db')
        records = list(con.execute('SELECT text,status,session FROM reasoning'))
        evidence = list(con.execute("SELECT session,payload FROM events WHERE kind='verification'"))
        assert len({r[2] for r in records}) == 2
        assert records[0][1] == 'STALE'
        assert len(evidence) == 2 and all(json.loads(row[1])['passed'] for row in evidence)
        print(json.dumps(dict(reasoning=records, independent_verifications=len(evidence))))
        con.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
