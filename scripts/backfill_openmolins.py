"""Fill excluded training indices with validated edits from a PubChem CID-SMILES pool."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
import random

from rdkit import Chem, rdBase

from scripts.repair_openmolins import OPT_PROPERTIES, optimization_products, repair_row
from scripts.repair_subcomponent import FIELDS
from utils.component_edit import DELETE_QUERIES, deletion_products, is_editable
from utils.evaluation import mol_prop
from utils.substitution import GROUP_QUERIES, substitution_products


SIZES = ("light", "small", "medium", "large", "xlarge")
ELEMENTS = {5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}


def structural_key(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def key_batch(smiles_batch):
    keys = set()
    with rdBase.BlockLogs():
        for smiles in smiles_batch:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and mol.GetNumAtoms():
                keys.add(structural_key(mol))
    return keys


def forbidden_smiles(training_csv, benchmarks, zinc):
    with training_csv.open(newline="") as file:
        for row in csv.DictReader(file):
            yield row["molecule"]
            if row["SubTask"] not in {"AtomNum", "BondNum", "FunctionalGroup"}:
                yield row["Instruction"].split("the molecule", 1)[1].split()[0].removesuffix(".")
    for benchmark in sorted(benchmarks.glob("*.csv")):
        with benchmark.open(newline="") as file:
            reader = csv.DictReader(file)
            if "molecule" not in (reader.fieldnames or ()):
                continue
            for row in reader:
                yield row["molecule"]
    with zinc.open(newline="") as file:
        for row in csv.DictReader(file):
            yield row["smiles"].strip()


def make_candidate(mol, task, preferred_direction, rng):
    source = Chem.MolToSmiles(mol)
    if task == "SubComponent":
        groups = list(GROUP_QUERIES)
        removed_groups = [g for g in groups if mol.HasSubstructMatch(GROUP_QUERIES[g])]
        rng.shuffle(removed_groups)
        for removed in removed_groups:
            rng.shuffle(groups)
            for added in groups:
                products = list(substitution_products(mol, removed, added))
                if products:
                    _, target = rng.choice(products)
                    instruction = f"Substitute a {removed} in the molecule {source} with a {added}."
                    return dict(zip(FIELDS, (task, instruction, target)))
    elif task == "DelComponent":
        groups = [g for g, q in DELETE_QUERIES.items() if mol.HasSubstructMatch(q)]
        rng.shuffle(groups)
        for group in groups:
            target = next(deletion_products(mol, group), None)
            if target:
                instruction = f"Remove a {group} from the molecule {source}."
                return dict(zip(FIELDS, (task, instruction, target)))
    elif task in OPT_PROPERTIES:
        prop = OPT_PROPERTIES[task]
        start = mol_prop(mol, prop)
        for target in optimization_products(mol):
            delta = mol_prop(target, prop) - start
            if preferred_direction * delta > 0:
                change = "increase" if preferred_direction > 0 else "decrease"
                instruction = f"Modify the molecule {source} to {change} its {task} value."
                return dict(zip(FIELDS, (task, instruction, target)))
    elif task == "BondNum":
        counts = [(kind, mol_prop(mol, f"num_{kind}_bonds"))
                  for kind in ("single", "double", "triple", "rotatable", "aromatic")]
        parts = [f"{n} {kind} {'bond' if n == 1 else 'bonds'}" for kind, n in counts if n]
        if parts:
            instruction = "Please generate a molecule with " + ", ".join(parts) + "."
            return dict(zip(FIELDS, (task, instruction, source)))
    else:
        raise ValueError(f"Unsupported backfill task {task!r}")
    return None


def read_report(path):
    with path.open(newline="") as file:
        return {int(row["original_index"]): row for row in csv.DictReader(file, delimiter="\t")}


def build_pool(candidates, required, blocked, seed, qed_direction):
    rng = random.Random(seed)
    candidates = list(candidates)
    rng.shuffle(candidates)
    pool = defaultdict(list)
    with rdBase.BlockLogs():
        for cid, smiles in candidates:
            vacant = [task for task, count in required.items() if len(pool[task]) < count]
            if not vacant:
                break
            mol = Chem.MolFromSmiles(smiles)
            if (not is_editable(mol) or not 8 <= mol.GetNumHeavyAtoms() <= 60
                    or any(atom.GetAtomicNum() not in ELEMENTS for atom in mol.GetAtoms())):
                continue
            key = structural_key(mol)
            if key in blocked:
                continue
            rng.shuffle(vacant)
            for task in vacant:
                row = make_candidate(mol, task, qed_direction, rng)
                if row is None:
                    continue
                product = Chem.MolFromSmiles(row["molecule"])
                if product is None:
                    continue
                product_key = structural_key(product)
                if product_key in blocked or (task != "BondNum" and product_key == key):
                    continue
                validated, actions = repair_row(row, None, -1)
                if validated != row or actions:
                    continue
                pool[task].append((cid, Chem.MolToSmiles(mol), row))
                blocked.update((key, product_key))
                break
    actual = Counter({task: len(items) for task, items in pool.items()})
    if actual != required:
        raise ValueError(f"External pool covered {actual}, required {required}")
    return pool


def write_size(size, train, repairs, output, pool):
    output.mkdir(parents=True, exist_ok=True)
    used = Counter()
    with (train / "train.csv").open(newline="") as infile, \
            (output / "train.csv").open("w", newline="") as outfile, \
            (output / "repair-changes.tsv").open("w", newline="") as report, \
            (output / "pubchem-backfill.tsv").open("w", newline="") as provenance:
        existing = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=FIELDS, lineterminator="\n")
        audit = csv.writer(report, delimiter="\t", lineterminator="\n")
        sources = csv.writer(provenance, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        audit.writerow(("original_index", "output_index", "task", "action"))
        sources.writerow(("original_index", "output_index", "task", "pubchem_cid", "source_smiles", "original_exclusion_reason"))
        retained_index = -1
        output_index = 0
        while True:
            entry = repairs.get(output_index)
            if entry and not entry["output_index"]:
                task = entry["task"]
                cid, source, row = pool[task][used[task]]
                used[task] += 1
                sources.writerow((output_index, output_index, task, cid, source, entry["action"]))
                audit.writerow((output_index, output_index, task, "replaced_from_pubchem"))
            else:
                row = next(existing, None)
                if row is None:
                    break
                retained_index += 1
                if entry:
                    if int(entry["output_index"]) != retained_index or entry["task"] != row["SubTask"]:
                        raise ValueError(f"{size}: report does not align with retained rows at {output_index}")
                    audit.writerow((output_index, output_index, row["SubTask"], entry["action"]))
            writer.writerow(row)
            output_index += 1
        if repairs and max(repairs) >= output_index:
            raise ValueError(f"{size}: repair log extends beyond training data")
    print(f"{size}\t{output_index}\t{dict(used)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repaired_root", type=Path)
    parser.add_argument("pubchem_tsv", type=Path)
    parser.add_argument("benchmark_root", type=Path)
    parser.add_argument("zinc_csv", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--qed-direction", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()

    if args.output_root.resolve() == args.repaired_root.resolve():
        parser.error("Use a separate output directory")
    reports = {size: read_report(args.repaired_root / size / "repair-changes.tsv") for size in SIZES}
    required = Counter()
    for report in reports.values():
        required |= Counter(row["task"] for row in report.values() if not row["output_index"])
    smiles = forbidden_smiles(args.repaired_root / "xlarge" / "train.csv", args.benchmark_root, args.zinc_csv)
    chunks = iter(lambda: list(islice(smiles, 4096)), [])
    blocked = set()
    with get_context("fork").Pool(args.workers) as workers:
        for keys in workers.imap_unordered(key_batch, chunks):
            blocked.update(keys)
    print(f"Loaded {len(blocked)} unique training and benchmark structures", flush=True)

    with args.pubchem_tsv.open(newline="") as file:
        pool = build_pool(csv.reader(file, delimiter="\t"), required, blocked, args.seed, args.qed_direction)
    for size, report in reports.items():
        write_size(size, args.repaired_root / size, report, args.output_root / size, pool)


if __name__ == "__main__":
    main()
