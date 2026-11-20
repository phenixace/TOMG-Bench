from rdkit import Chem

from utils.evaluation import mol_prop
from utils.substitution import GROUP_FRAGMENTS, GROUP_QUERIES


EDIT_FRAGMENTS = {
    "benzene ring": ("c1ccccc1",),
    "hydroxyl": GROUP_FRAGMENTS["hydroxyl"],
    "aldehyde": GROUP_FRAGMENTS["aldehyde"],
    "carboxyl": GROUP_FRAGMENTS["carboxyl"],
    "amide": ("C(=O)N",),
    "amine": ("N",),
    "nitro": GROUP_FRAGMENTS["nitro"],
    "halo": GROUP_FRAGMENTS["halo"],
    "nitrile": GROUP_FRAGMENTS["nitrile"],
    "thiol": GROUP_FRAGMENTS["thiol"],
}
DELETE_QUERIES = {
    **GROUP_QUERIES,
    "benzene ring": Chem.MolFromSmarts("[cR1]1[cR1][cR1][cR1][cR1][cR1]1"),
    "amide": Chem.MolFromSmarts("[NX3][$([CX3](=[OX1])[#6])]=[OX1]"),
    "amine": Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]"),
}


def group_count(mol, group):
    return mol_prop(mol, "num_" + group.replace(" ", "_"))


def is_editable(mol):
    return (mol is not None and len(Chem.GetMolFrags(mol)) == 1
            and all(atom.GetAtomicNum() for atom in mol.GetAtoms()))


def product_smiles(product, group, expected_count):
    if not is_editable(product):
        return None
    if Chem.SanitizeMol(product, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        return None
    Chem.AssignStereochemistry(product, cleanIt=True, force=True)
    if group_count(product, group) == expected_count:
        return Chem.MolToSmiles(product)
    return None


def addition_sites(mol):
    return [atom.GetIdx() for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() > 0]


def addition_products(mol, group, sites=None):
    if not is_editable(mol):
        return
    expected = group_count(mol, group) + 1
    if sites is None:
        sites = addition_sites(mol)
    fragments = [Chem.MolFromSmiles(smiles) for smiles in EDIT_FRAGMENTS[group]]
    for index in sites:
        for fragment in fragments:
            product = Chem.RWMol(Chem.CombineMols(mol, fragment))
            atom = product.GetAtomWithIdx(index)
            if atom.GetNumExplicitHs():
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
            product.AddBond(index, mol.GetNumAtoms(), Chem.BondType.SINGLE)
            smiles = product_smiles(product, group, expected)
            if smiles is not None:
                yield smiles


def deletion_products(mol, group, matches=None):
    if not is_editable(mol):
        return
    expected = group_count(mol, group) - 1
    if expected < 0:
        return
    if matches is None:
        matches = mol.GetSubstructMatches(DELETE_QUERIES[group])
    for match in matches:
        removed = set(match)
        endpoints = sorted({
            neighbor.GetIdx()
            for idx in match
            for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors()
            if neighbor.GetIdx() not in removed
        })
        if not endpoints:
            continue
        product = Chem.RWMol(mol)
        for left, right in zip(endpoints, endpoints[1:]):
            if mol.GetBondBetweenAtoms(left, right) is None:
                product.AddBond(left, right, Chem.BondType.SINGLE)
        for idx in sorted(match, reverse=True):
            product.RemoveAtom(idx)
        smiles = product_smiles(product, group, expected)
        if smiles is not None:
            yield smiles
