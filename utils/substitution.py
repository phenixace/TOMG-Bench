from rdkit import Chem

from utils.evaluation import mol_prop


# Atom zero connects the group to the scaffold. The aldehyde query checks
# for a carbon neighbor without including that neighbor in the edit.
GROUP_QUERIES = {
    "hydroxyl": Chem.MolFromSmarts("[OX2H]"),
    "aldehyde": Chem.MolFromSmarts("[$([CX3H1](=O)[#6])]=O"),
    "carboxyl": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
    "nitro": Chem.MolFromSmarts("[NX3+](=O)[O-]"),
    "halo": Chem.MolFromSmarts("[F,Cl,Br,I]"),
    "nitrile": Chem.MolFromSmarts("[CX2]#[NX1]"),
    "thiol": Chem.MolFromSmarts("[#16X2H]"),
}
GROUP_FRAGMENTS = {
    "hydroxyl": ("O",),
    "aldehyde": ("C=O",),
    "carboxyl": ("C(=O)O",),
    "nitro": ("[N+](=O)[O-]",),
    "halo": ("F", "Cl", "Br", "I"),
    "nitrile": ("C#N",),
    "thiol": ("S",),
}


def substitution_products(mol, removed_group, added_group, *, fragment=None):
    """Yield (edited atom index, product SMILES) for valid one-site substitutions."""
    if (removed_group == added_group
            or len(Chem.GetMolFrags(mol)) != 1
            or any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())):
        return

    removed_prop = "num_" + removed_group
    added_prop = "num_" + added_group
    removed_count = mol_prop(mol, removed_prop)
    if not removed_count:
        return
    added_count = mol_prop(mol, added_prop)
    fragments = GROUP_FRAGMENTS[added_group]
    if fragment is not None:
        if fragment not in fragments:
            raise ValueError(f"Invalid fragment {fragment!r} for {added_group}")
        fragments = (fragment,)
    replacements = [Chem.MolFromSmiles(smiles) for smiles in fragments]

    for match in mol.GetSubstructMatches(GROUP_QUERIES[removed_group]):
        root = match[0]
        matched_atoms = set(match)
        boundary = [
            (idx, bond.GetBondType())
            for idx in match
            for bond in mol.GetAtomWithIdx(idx).GetBonds()
            if bond.GetOtherAtomIdx(idx) not in matched_atoms
        ]
        if boundary != [(root, Chem.BondType.SINGLE)]:
            continue

        for replacement in replacements:
            product = Chem.RWMol(mol)
            for idx in sorted(match[1:], reverse=True):
                product.RemoveAtom(idx)
            # Replace the attachment atom in place to preserve neighbor
            # order at scaffold stereocenters.
            product_root = root - sum(idx < root for idx in match[1:])
            product.ReplaceAtom(product_root, replacement.GetAtomWithIdx(0))
            new_indices = [product_root]
            new_indices.extend(product.AddAtom(atom) for atom in list(replacement.GetAtoms())[1:])
            for bond in replacement.GetBonds():
                product.AddBond(
                    new_indices[bond.GetBeginAtomIdx()],
                    new_indices[bond.GetEndAtomIdx()],
                    bond.GetBondType(),
                )

            if Chem.SanitizeMol(product, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                continue
            Chem.AssignStereochemistry(product, cleanIt=True, force=True)
            if (mol_prop(product, removed_prop) == removed_count - 1
                    and mol_prop(product, added_prop) == added_count + 1):
                yield root, Chem.MolToSmiles(product)
