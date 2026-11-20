"""Validate and repair an OpenMolIns CSV and record each changed or excluded row."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from itertools import islice, zip_longest
from multiprocessing import Pool
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from rdkit import Chem, rdBase

from scripts.repair_subcomponent import FIELDS, repair_subcomponent_row
from utils.component_edit import (
    DELETE_QUERIES, EDIT_FRAGMENTS, addition_products, deletion_products, group_count,
)
from utils.evaluation import mol_prop
from utils.substitution import GROUP_QUERIES, substitution_products


ADD_PATTERNS = (
    r"(?:Please add|Add) a\s+(?P<group>\S+(?: ring)?)\s+to the molecule\s+(?P<source>\S+)\s*\.",
    r"Modify the molecule\s+(?P<source>\S+)\s+by adding a\s+(?P<group>\S+(?: ring)?)\.",
)
DELETE_PATTERNS = (
    r"(?:Please remove|Remove) a\s+(?P<group>\S+(?: ring)?)\s+from the molecule\s+(?P<source>\S+)\s*\.",
    r"Modify the molecule\s+(?P<source>\S+)\s+by removing a\s+(?P<group>\S+(?: ring)?)\.",
)
EDIT_PATTERNS = {
    task: tuple(map(re.compile, patterns))
    for task, patterns in (("AddComponent", ADD_PATTERNS), ("DelComponent", DELETE_PATTERNS))
}
OPT_PATTERN = re.compile(
    r"(?:Please )?(?:[Mm]odify|[Oo]ptimize) the molecule (?P<source>\S+) to (?P<tail>.+)\."
)
COUNT_PATTERN = re.compile(r"(\d+) ([a-z]+(?: ring)?) (?:atoms?|bonds?|groups?)")
OPT_PROPERTIES = {"LogP": "logP", "MR": "MR", "QED": "qed"}
COUNT_TASKS = {"AtomNum", "BondNum", "FunctionalGroup"}


def count_requirements(mol, task, instruction):
    requirements = COUNT_PATTERN.findall(instruction)
    if not requirements:
        raise ValueError(f"Missing count requirements in {instruction!r}")
    suffix = "_bonds" if task == "BondNum" else ""
    return all(mol_prop(mol, "num_" + name.replace(" ", "_") + suffix) == int(count)
               for count, name in requirements)


def optimization_products(mol):
    for group in DELETE_QUERIES:
        yield from deletion_products(mol, group)
    for removed in GROUP_QUERIES:
        if mol.HasSubstructMatch(GROUP_QUERIES[removed]):
            for added in GROUP_QUERIES:
                for _, smiles in substitution_products(mol, removed, added):
                    yield smiles
    for group in EDIT_FRAGMENTS:
        yield from addition_products(mol, group)


def repair_row(row, historical, index):
    task, instruction, target_smiles = (row[name] for name in FIELDS)
    if task == "SubComponent":
        return repair_subcomponent_row(row, historical, index)

    target = Chem.MolFromSmiles(target_smiles)
    if target is not None and not target.GetNumAtoms():
        target = None
    if task in COUNT_TASKS:
        if target is None:
            return None, ("removed_invalid_target",)
        if not count_requirements(target, task, instruction):
            return None, ("removed_wrong_count",)
        return row, ()

    if task in EDIT_PATTERNS:
        patterns = EDIT_PATTERNS[task]
        match = next((match for pattern in patterns if (match := pattern.fullmatch(instruction))), None)
        if not match or match["group"] not in EDIT_FRAGMENTS:
            raise ValueError(f"Unknown {task} instruction at row {index}")
        mol = Chem.MolFromSmiles(match["source"])
        if mol is None or not mol.GetNumAtoms():
            return None, ("removed_invalid_source",)
        group = match["group"]
        adding = task == "AddComponent"
        expected = group_count(mol, group) + (1 if adding else -1)
        if target is not None and group_count(target, group) == expected:
            return row, ()
        candidates = addition_products(mol, group) if adding else deletion_products(mol, group)
        corrected = next(candidates, None)
    else:
        match = OPT_PATTERN.fullmatch(instruction)
        if task not in OPT_PROPERTIES or not match or task not in match["tail"]:
            raise ValueError(f"Unknown {task} instruction at row {index}")
        mol = Chem.MolFromSmiles(match["source"])
        if mol is None or not mol.GetNumAtoms():
            return None, ("removed_invalid_source",)
        direction = -1 if re.search(r"\b(lower|decrease)\b", match["tail"]) else 1
        prop = OPT_PROPERTIES[task]
        original = mol_prop(mol, prop)
        if target is not None and direction * (mol_prop(target, prop) - original) > 0:
            return row, ()
        corrected = next(
            (smiles for smiles in optimization_products(mol)
             if direction * (mol_prop(smiles, prop) - original) > 0),
            None,
        )

    if corrected is None:
        return None, ("removed_no_valid_product",)
    return {**row, "molecule": corrected}, ("corrected_target",)


def edit_chunk(chunk):
    result = []
    with rdBase.BlockLogs():
        for index, (row, historical) in chunk:
            if row is None:
                raise ValueError("Historical CSV has more rows than released CSV")
            if historical is not None and (
                row["SubTask"], row["molecule"]
            ) != (historical["SubTask"], historical["molecule"]):
                raise ValueError(f"Historical row {index} does not match the released row")
            repaired, actions = repair_row(row, historical, index)
            result.append((index, row["SubTask"], repaired, actions))
    return result


def csv_reader(file):
    reader = csv.DictReader(file)
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError(f"Unexpected CSV columns in {file.name}")
    return reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("released_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("report_tsv", type=Path)
    parser.add_argument("--historical-csv", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    paths = [args.released_csv, args.output_csv, args.report_tsv]
    if args.historical_csv:
        paths.append(args.historical_csv)
    if len(set(path.resolve() for path in paths)) != len(paths):
        parser.error("The input and output paths must be distinct")
    if args.workers < 1:
        parser.error("--workers must be positive")

    counts = Counter()
    output_index = 0
    with ExitStack() as stack:
        released = csv_reader(stack.enter_context(args.released_csv.open(newline="", encoding="utf-8")))
        history = (csv_reader(stack.enter_context(args.historical_csv.open(newline="", encoding="utf-8")))
                   if args.historical_csv else ())
        output_path = Path(stack.enter_context(TemporaryDirectory(dir=args.output_csv.parent))) / args.output_csv.name
        report_path = Path(stack.enter_context(TemporaryDirectory(dir=args.report_tsv.parent))) / args.report_tsv.name
        output = stack.enter_context(output_path.open("w", newline="", encoding="utf-8"))
        report = stack.enter_context(report_path.open("w", newline="", encoding="utf-8"))
        csv_out = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
        audit = csv.writer(report, delimiter="\t", lineterminator="\n")
        csv_out.writeheader()
        audit.writerow(("original_index", "output_index", "task", "action"))
        rows = enumerate(zip_longest(released, history))
        chunks = iter(lambda: list(islice(rows, 2048)), [])
        if args.workers > 1:
            pool = stack.enter_context(Pool(args.workers))
            edits = pool.imap(edit_chunk, chunks)
        else:
            edits = map(edit_chunk, chunks)
        for chunk in edits:
            for original_index, task, row, actions in chunk:
                if actions:
                    action = "+".join(actions)
                    counts[task, action] += 1
                    audit.writerow((original_index, output_index if row is not None else "", task, action))
                if row is not None:
                    csv_out.writerow(row)
                    output_index += 1
        output.close()
        report.close()
        output_path.replace(args.output_csv)
        report_path.replace(args.report_tsv)
    print(f"Wrote {output_index} rows")
    for (task, action), n in sorted(counts.items()):
        print(f"{task}\t{action}\t{n}")


if __name__ == "__main__":
    main()
