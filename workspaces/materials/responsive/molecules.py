"""Proposed neutral analogues; single-molecule geometry screens only."""
from pathlib import Path
import sqlite3
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdEHTTools

dbpath=Path(__file__).resolve().parents[1]/'polar_fluids/materials.sqlite'
with sqlite3.connect(dbpath) as db:
    db.execute('create table if not exists rc_molecules (tail,form,smiles,MW,logP,TPSA,span_A,EHT_dipole_D,converged,primary key(tail,form))')
    for tail,chain in [('chiral','OC[C@H](C)CC'),('enantiomer','OC[C@@H](C)CC'),('linear','OCCCCC')]:
        for form,slash in [('E','/'),('Z',chr(92))]:
            smiles='N#Cc1ccc(/N=N'+slash+'c2c(F)cc('+chain+')cc2F)c(F)c1'
            mol=Chem.MolFromSmiles(smiles)
            h=Chem.AddHs(mol)
            conf=AllChem.ETKDGv3()
            conf.randomSeed=271
            ids=list(AllChem.EmbedMultipleConfs(h,numConfs=20,params=conf))
            results=AllChem.MMFFOptimizeMoleculeConfs(h,maxIters=700)
            good=[(energy,i) for i,(flag,energy) in zip(ids,results) if flag==0]
            _,best=min(good)
            xyz=h.GetConformer(best).GetPositions()
            coordinates=xyz[:mol.GetNumAtoms()]
            span=np.linalg.norm(coordinates[:,None]-coordinates[None,:],axis=2).max()
            ok,eht=rdEHTTools.RunMol(h,confId=best)
            assert ok
            charges=eht.GetAtomicCharges()
            assert abs(sum(charges))<1e-4
            dipole=4.8032*np.linalg.norm(charges@xyz)
            db.execute('insert or replace into rc_molecules values(?,?,?,?,?,?,?,?,?)',
                       (tail,form,smiles,Descriptors.MolWt(mol),Descriptors.MolLogP(mol),
                        Descriptors.TPSA(mol),span,dipole,len(good)))
