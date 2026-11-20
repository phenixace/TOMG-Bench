"""Repair the OpenMolIns-large SubComponent rows using the historical CSV."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re

from rdkit import Chem

from utils.substitution import GROUP_FRAGMENTS, GROUP_QUERIES, substitution_products


SUBSTITUTE = re.compile(
    r"(?P<prefix>(?:Please substitute|Substitute) a)\s+(?P<removed>\S+)"
    r"\s+in the molecule\s+(?P<source>\S*)\s+with a\s+(?P<added>\w+)\."
)
MODIFY = re.compile(
    r"Modify the molecule\s+(?P<source>\S*)\s+by substituting a\s+"
    r"(?P<removed>\S+)\s+with a\s+(?P<added>\w+)\."
)
# These are the queries and replacement templates used by the historical generator.
LEGACY_SMARTS = {
    "hydroxyl": "[OX2H]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "carboxyl": "[CX3](=O)[OX2H1]",
    "nitro": "NO",
    "halo": "[F,Cl,Br,I]",
    "nitrile": "C#N",
    "thiol": "[#16X2H]",
}
FIELDS = ("SubTask", "Instruction", "molecule")


def parse_instruction(instruction):
    match = SUBSTITUTE.fullmatch(instruction) or MODIFY.fullmatch(instruction)
    if match is None:
        raise ValueError(f"Unrecognized substitution instruction {instruction!r}")
    source, removed, added = (match[name] for name in ("source", "removed", "added"))
    if removed not in GROUP_QUERIES and source in GROUP_QUERIES:
        source, removed = removed, source
    if removed not in GROUP_QUERIES or added not in GROUP_QUERIES:
        raise ValueError(f"Unrecognized group in {instruction!r}")
    return source, removed, added


def canonical_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def legacy_edit(mol, removed, added, target):
    """Recover the edit site and any selected halogen from the historical product."""
    query = Chem.MolFromSmarts(LEGACY_SMARTS[removed])
    match = mol.GetSubstructMatch(query)
    if not match or target is None:
        return None
    fragments = GROUP_FRAGMENTS["halo"] if added == "halo" else (None,)
    for fragment in fragments:
        pattern = f"[{fragment}]" if fragment is not None else LEGACY_SMARTS[added]
        product = Chem.ReplaceSubstructs(mol, query, Chem.MolFromSmarts(pattern))[0]
        if canonical_smiles(Chem.MolToSmiles(product)) == target:
            return match[0], fragment
    return None


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        return list(reader)


def repair_subcomponent_row(row, historical, index):
    source, removed, added = parse_instruction(row["Instruction"])
    if historical is not None:
        historical_source, historical_removed, historical_added = parse_instruction(
            historical["Instruction"]
        )
        if ((removed, added) != (historical_removed, historical_added)
                or (source and source != historical_source)):
            raise ValueError(f"Historical instruction does not match row {index}")
    else:
        historical_source = ""

    actions = []
    if not source:
        if not historical_source:
            return None, ("removed_missing_source",)
        source = historical_source
        actions.append("restored_source")
        row = {
            **row,
            "Instruction": f"Substitute a {removed} in the molecule {source} with a {added}.",
        }

    mol = Chem.MolFromSmiles(source)
    if not mol or not mol.GetNumAtoms():
        return None, ("removed_invalid_source",)
    products = list(substitution_products(mol, removed, added))
    target = canonical_smiles(row["molecule"])
    candidates = {smiles for _, smiles in products}
    if target not in candidates:
        if not candidates:
            return None, ("removed_no_valid_product",)
        edit = legacy_edit(mol, removed, added, target)
        if edit is not None:
            site, fragment = edit
            if fragment is not None:
                products = substitution_products(mol, removed, added, fragment=fragment)
            candidates = {smiles for root, smiles in products if root == site}
        if len(candidates) != 1:
            reason = "removed_ambiguous_product" if candidates else "removed_invalid_original_site"
            return None, (reason,)
        row = {**row, "molecule": candidates.pop()}
        actions.append("corrected_target")

    return row, actions


def repair_rows(rows, historical_rows):
    if len(rows) != len(historical_rows):
        raise ValueError("The released and historical datasets have different lengths")
    repaired_rows = []
    changes = []
    for index, (row, historical) in enumerate(zip(rows, historical_rows)):
        if (row["SubTask"], row["molecule"]) != (historical["SubTask"], historical["molecule"]):
            raise ValueError(f"Historical row {index} does not match the released row")
        if row["SubTask"] != "SubComponent":
            repaired_rows.append(row)
            continue
        row, actions = repair_subcomponent_row(row, historical, index)
        if actions:
            changes.append((index, len(repaired_rows) if row else "", "+".join(actions)))
        if row is not None:
            repaired_rows.append(row)
    return repaired_rows, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("released_csv", type=Path)
    parser.add_argument("historical_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("report_tsv", type=Path)
    args = parser.parse_args()

    rows, changes = repair_rows(read_rows(args.released_csv), read_rows(args.historical_csv))
    with args.output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with args.report_tsv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(("original_index", "output_index", "action"))
        writer.writerows(changes)
    print(f"Wrote {len(rows)} rows")
    print(dict(Counter(action for _, _, action in changes)))


if __name__ == "__main__":
    main()
