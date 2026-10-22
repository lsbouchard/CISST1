"""Run the two electronic displacements for one interchain coordinate."""
import argparse
import subprocess
import sys
from pathlib import Path
from sun_intersite_transport import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--axis',choices=['x','y'],required=True)
    args=p.parse_args()
    for sign in ['minus','plus']:
        tag=f'slide_{args.axis}_{sign}'
        subprocess.run([sys.executable,str(Path(__file__).with_name('sun_intersite_warm.py')),
            '--sdf',str(ROOT/'data/sun_material/driven/sliding'/f'{tag}.sdf'),
            '--tag',tag,'--guess',str(ROOT/'data/sun_material/intersite/stack3p6/scf.chk'),
            '--gradient','1e-7','--cache-only'],check=True)


if __name__=='__main__':main()
