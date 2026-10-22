"""Warm-started GFN2 force worker; OpenMP isolated from host SciPy."""
import json
import sys
import numpy as np
from tblite.interface import Calculator

calculator = None
result = None
for line in sys.stdin:
    request = json.loads(line)
    positions = np.asarray(request['positions'])
    if calculator is None:
        calculator = Calculator('GFN2-xTB', np.asarray(request['numbers']), positions)
        calculator.set('verbosity', 0)
        calculator.set('accuracy', .001)
        calculator.set('max-iter', 500)
        calculator.set('temperature', 300*1.380649e-23/4.3597447222060e-18)
    else:
        calculator.update(positions=positions)
    result = calculator.singlepoint(result)
    response = dict(energy=float(result.get('energy')), gradient=result.get('gradient').tolist())
    print(json.dumps(response), flush=True)
