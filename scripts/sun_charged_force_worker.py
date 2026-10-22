"""Isolated GFN2 worker for neutral/cation inner-sphere reorganization."""
import json
import sys
import numpy as np
from tblite.interface import Calculator

charge=int(sys.argv[1]);calculator=None
for line in sys.stdin:
    request=json.loads(line);x=np.array(request['positions'])
    if calculator is None:
        calculator=Calculator('GFN2-xTB',np.array(request['numbers']),x,charge=charge,uhf=abs(charge)%2)
        calculator.set('verbosity',0);calculator.set('accuracy',.001)
        calculator.set('max-iter',500);calculator.set('temperature',300*1.380649e-23/4.3597447222060e-18)
    else:
        calculator.update(positions=x)
    result=calculator.singlepoint()
    print(json.dumps(dict(energy=float(result.get('energy')),gradient=result.get('gradient').tolist())),flush=True)
