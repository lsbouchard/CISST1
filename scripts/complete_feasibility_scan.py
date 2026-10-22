#!/usr/bin/env python3
"""Bounded three-worker completion of the physical-scale screening cases."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import hashlib
import json
import signal
import os
from scan_transport_feasibility import configurations,run,DATA,ROOT


def fingerprint():
    return {name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
            for name in ['feasibility_transport.py','scan_transport_feasibility.py','momentum_transport.py','junction_transport.py']}


def calculate(c):
    def timeout(signum,frame):
        raise TimeoutError('screening case exceeded 300 s; no result accepted')
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(300)
    record=dict(inputs=c,source_hashes=fingerprint())
    try:
        record.update(status='success',result=run(c))
    except (RuntimeError,ValueError,TimeoutError) as error:
        record.update(status='failed',error=str(error))
    finally:
        signal.alarm(0)
    path=DATA/(c['label']+'.json')
    temporary=path.with_suffix(f'.tmp-{os.getpid()}')
    temporary.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)
    return c['label'],record['status']


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    pending=[]
    for original in configurations():
        if original['sites']>9:
            continue
        c=dict(original,response=False,label=original['label']+'_dc')
        path=DATA/(c['label']+'.json')
        if path.exists():
            old=json.loads(path.read_text())
            if old.get('status')=='success' and old.get('source_hashes')==fingerprint() and old.get('inputs')==c:
                continue
        pending.append(c)
    print(f'{len(pending)} remaining screening cases',flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(calculate,c) for c in pending]
        for future in as_completed(futures):
            print(*future.result(),flush=True)


if __name__=='__main__':
    main()
