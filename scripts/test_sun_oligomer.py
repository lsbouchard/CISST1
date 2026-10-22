import unittest
import importlib.util
import subprocess
import sys
import json
import csv
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem,rdMolDescriptors
from sun_oligomer_modes import oligomer,hessian,vibrational_basis
from sun_harmonic_dynamics import variance,KB
from sun_oligomer_dynamics import remove_rigid_velocity
from sun_quantum_bath import correlation,HBAR
from scipy.integrate import simpson


class OligomerTests(unittest.TestCase):
    def test_connectivity(self):
        for n in [1,2,4]:
            m=oligomer(n)
            self.assertEqual(len(Chem.GetMolFrags(m)),1)
            self.assertEqual(m.GetNumAtoms(),66*n+2)
            self.assertEqual(sum(a.GetAtomicNum()==16 for a in m.GetAtoms()),2*n)
            self.assertEqual(sum(a.GetAtomicNum()==0 for a in m.GetAtoms()),0)
            self.assertTrue(AllChem.MMFFHasAllMoleculeParams(m))
        self.assertEqual(rdMolDescriptors.CalcMolFormula(oligomer(1)),'C32H30N2O2S2')

    def test_hessian_against_energy(self):
        m=Chem.AddHs(Chem.MolFromSmiles('CC'))
        AllChem.EmbedMolecule(m,randomSeed=1)
        f=AllChem.MMFFGetMoleculeForceField(m,AllChem.MMFFGetMoleculeProperties(m))
        f.Minimize(maxIts=1000)
        x=np.array(m.GetConformer().GetPositions());h=hessian(f,x,1e-4)
        v=np.random.default_rng(1).normal(size=x.size);v/=np.linalg.norm(v)
        delta=1e-4
        ep=f.CalcEnergy(tuple(x.ravel()+delta*v));em=f.CalcEnergy(tuple(x.ravel()-delta*v));e0=f.CalcEnergy(tuple(x.ravel()))
        self.assertAlmostEqual(float(v@h@v),(ep+em-2*e0)/delta**2,delta=.002)

    def test_rigid_projection(self):
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        b,r=vibrational_basis(x,np.array([12.,1.,1.]))
        self.assertEqual(b.shape,(9,3))
        np.testing.assert_allclose(b.T@r,0,atol=1e-12)
        np.testing.assert_allclose(b.T@b,np.eye(3),atol=1e-12)

    def test_classical_limit(self):
        w=np.array([1e8,2e8])
        np.testing.assert_allclose(variance(w,300),KB*300/w**2,rtol=1e-10)
        with self.assertRaises(ValueError):
            variance(np.array([0.]),300)

    def test_velocity_projection(self):
        rng=np.random.default_rng(17)
        x=rng.normal(size=(7,3));m=np.arange(1.,8.)
        v=remove_rigid_velocity(x,rng.normal(size=x.shape),m)
        y=x-np.average(x,axis=0,weights=m)
        np.testing.assert_allclose(np.sum(m[:,None]*v,axis=0),0,atol=1e-12)
        np.testing.assert_allclose(np.sum(m[:,None]*np.cross(y,v),axis=0),0,atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec('tblite'),'optional tblite package')
    def test_quantum_force_worker(self):
        requests=[dict(numbers=[1,1],positions=[[0.,0.,0.],[0.,0.,1.4+d]]) for d in [-1e-4,0.,1e-4]]
        result=subprocess.run([sys.executable,str(Path(__file__).with_name('sun_tblite_worker.py'))],
            input='\n'.join(json.dumps(r) for r in requests)+'\n',capture_output=True,text=True,check=True)
        records=[json.loads(s) for s in result.stdout.splitlines()]
        self.assertEqual(len(records),3)
        numerical=(records[2]['energy']-records[0]['energy'])/2e-4
        self.assertAlmostEqual(numerical,records[1]['gradient'][1][2],delta=1e-7)

    def test_quantum_bath(self):
        w=np.array([2e12,3e13]);s=np.array([.1,.2]);t=np.linspace(0,1e-11,100)
        c=correlation(t,w,s,300)
        self.assertAlmostEqual(c[0],1)
        self.assertLessEqual(max(abs(c)),1+1e-14)
        np.testing.assert_allclose(correlation(-t,w,s,300),c.conj())
        np.testing.assert_allclose(correlation(t,w,np.zeros(2),300),1)
        one=correlation(t,w[:1],s[:1],1e-3)
        np.testing.assert_allclose(one,np.exp(-s[0]*(1-np.exp(-1j*w[0]*t))),atol=1e-12)

    def test_classical_hopping_limit(self):
        from sun_hopping_kernel import HBAR_EV_PS,EV
        lam=.1;w=np.array([1e10]);hr=np.array([lam*EV/(2*HBAR*w[0])])
        t=np.linspace(0,1,10001)
        numerical=2*simpson((correlation(t*1e-12,w,hr,300)**2).real,x=t)/HBAR_EV_PS**2
        classical=np.sqrt(np.pi)/(HBAR_EV_PS*np.sqrt(lam*KB*300/EV))*np.exp(-lam/(4*KB*300/EV))
        self.assertAlmostEqual(numerical/classical,1,delta=2e-5)

    def test_saved_spin_bounds(self):
        path=Path(__file__).resolve().parents[1]/'data/sun_material/electronic/def2-svp_grid2/spectrum_convergence.csv'
        if not path.exists(): self.skipTest('spectrum not generated')
        with path.open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),64)
        for row in rows:
            self.assertGreaterEqual(float(row['physical_spin_min']),0)
            self.assertLessEqual(float(row['physical_spin_min']),float(row['physical_spin_max'])+1e-12)
            self.assertLessEqual(float(row['physical_spin_max']),1+1e-9)
            self.assertLess(abs(float(row['kramers_split_eV'])),1e-8)

    def test_saved_stereochemistry(self):
        root=Path(__file__).resolve().parents[1]/'data/sun_material/oligomer_modes'
        for n in [1,2,4]:
            path=root/f'oligomer_{n}.sdf'
            if not path.exists(): self.skipTest('structures not generated')
            molecule=Chem.SDMolSupplier(str(path),removeHs=False)[0]
            Chem.AssignStereochemistryFrom3D(molecule)
            self.assertEqual(sum(b.GetStereo()==Chem.BondStereo.STEREOE for b in molecule.GetBonds()),n)
        for n in [1,2]:
            path=root/'gfn2'/str(n)/'optimized.sdf'
            if not path.exists(): self.skipTest('quantum structures not generated')
            molecule=Chem.SDMolSupplier(str(path),removeHs=False)[0]
            Chem.AssignStereochemistryFrom3D(molecule)
            self.assertEqual(sum(b.GetStereo()==Chem.BondStereo.STEREOE for b in molecule.GetBonds()),n)


if __name__=='__main__':
    unittest.main()
