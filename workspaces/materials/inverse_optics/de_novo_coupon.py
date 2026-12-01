"""Bounded coupon design. Run with the engine .chem interpreter."""
import json
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from tblite.interface import Calculator

root = Path(__file__).resolve().parent
archive = json.loads((root / "joint_inverse_results.json").read_text())
# With an assumed usable birefringence 0.15, require this projected order change.
required_order = 8.71e-4 / .15
structures = {
    "polar": "CC(C)CCOc1ccc(-c2ccc(C#N)c(F)c2)cc1F",
    "writer": "CC(C)COc1ccc(/N=N/c2ccc(C#N)c(F)c2)cc1",
    "cooperative": "CC(C)CCOc1ccc(-c2c(F)c(F)c(I)c(F)c2F)cc1",
    "diluent": "CC(C)COc1ccc(-c2ccc(OCC(C)C)c(F)c2)cc1",
    "interface": "OCCOc1ccc(-c2ccc(OCCC(C)C)cc2)cc1",
}
results = {}
for name, smiles in structures.items():
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=175) == 0
    AllChem.MMFFOptimizeMolecule(mol,maxIters=500)
    ff = AllChem.MMFFGetMoleculeForceField(mol,AllChem.MMFFGetMoleculeProperties(mol))
    xyz = mol.GetConformer().GetPositions()
    atoms = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    calc = Calculator("GFN1-xTB", atoms, xyz / .52917721)
    calc.set("verbosity",0)
    res = calc.singlepoint()
    masses = np.array([a.GetMass() for a in mol.GetAtoms()])[:,None]
    # MMFF forces in kcal/mol/angstrom, velocities in angstrom/fs.
    v = np.random.default_rng(175).normal(size=xyz.shape)*np.sqrt(.0019872*298*.0004184/masses)
    def acceleration(pos):
        return -np.array(ff.CalcGrad(tuple(pos.ravel()))).reshape(-1,3)*.0004184/masses
    a = acceleration(xyz)
    for step in range(200):
        v += .25*a
        xyz += .5*v
        a = acceleration(xyz)
        v += .25*a
    results[name] = dict(smiles=smiles, MW=Descriptors.MolWt(mol),
                         isolated_dipole_D=float(np.linalg.norm(res.get("dipole"))*2.541746),
                         isolated_100fs_displacement_A=float(np.sqrt(np.mean(np.sum((xyz-mol.GetConformer().GetPositions())**2,axis=1)))))
out = dict(required_projected_order_change=required_order, molecules=results,
           recipes_wt_percent={"cooperative":{"polar":58,"writer":3,"cooperative":8,"diluent":30.5,"interface":.5},
                               "direct":{"polar":60,"writer":4,"cooperative":0,"diluent":35.5,"interface":.5}},
           lossless_fixed_matrix_by_writer_nm={k:v["routes"]["line_filter_requirement"] for k,v in archive["bands"].items()})
(root/"de_novo_coupon_results.json").write_text(json.dumps(out,indent=2))
