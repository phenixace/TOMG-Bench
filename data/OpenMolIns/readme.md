## OpenMolIns training data

The corrected release is hosted on Hugging Face. Each version provides `train.csv`
and a `metadata/` directory with the row-level changelog and PubChem provenance.
The release fills excluded rows at their original zero-based data-row indices,
preserving the original sizes, per-task counts, and prefix relationship across variants.

| Size | Published rows | Source SMILES restored | Targets corrected | PubChem backfills |
| --- | ---: | ---: | ---: | ---: |
| [light](https://huggingface.co/datasets/phenixace/OpenMolIns-light/tree/9da9872fb41cc8ed500845483fe823cc9a3e922b) | 4,500 | 57 | 179 | 19 |
| [small](https://huggingface.co/datasets/phenixace/OpenMolIns-small/tree/da9e1980fc97595a532e9f93c4ee800feb2c5146) | 18,000 | 216 | 695 | 85 |
| [medium](https://huggingface.co/datasets/phenixace/OpenMolIns-medium/tree/ec9b51396b62534a275e7e054b196b6f8253a095) | 45,000 | 547 | 1,697 | 242 |
| [large](https://huggingface.co/datasets/phenixace/OpenMolIns-large/tree/e2c7f096ac4b2094076dd7174a07224575fb5df6) | 90,000 | 1,077 | 3,388 | 474 |
| [xlarge](https://huggingface.co/datasets/phenixace/OpenMolIns-xlarge/tree/be97cf4e4eaff594ebf433bf489848112c47029e) | 1,200,000 | 14,364 | 45,518 | 6,402 |

Source restoration and target corrections can count the same row. Backfills use the original
subtask and replace rows without a validated repair.

### Repair rules

- **SubComponent** recovers missing sources from the historical CSV after matching the
  original row and target. The generator uses concrete SMILES fragments, attaches an
  aldehyde through its carbonyl carbon, and attaches a nitro group through nitrogen.
  A repair preserves the original edit site and halogen when the legacy edit can be
  reproduced. The repaired pair must be a single local replacement with the removed
  group decreasing by one and the added group increasing by one.
- **AddComponent and DelComponent** require the requested group count to change by exactly
  one. If the published target fails, the repair tries a valid edit of the same source
  that satisfies the same instruction.
- **LogP, MR, and QED** require a valid SMILES and a strict property change in the direction
  stated in the instruction. Invalid targets and tied values are repaired when a local
  edit can satisfy the requested direction.
- **AtomNum, BondNum, and FunctionalGroup** require a valid target that satisfies the
  explicit counts in the instruction. A row is excluded when an authoritative target
  cannot be recovered.

For SubComponent, the hydroxyl pattern `[OX2H]` includes the O–H in a carboxyl group.
Swapping a hydroxyl and a carboxyl therefore leaves the hydroxyl count unchanged and
fails the substitution count check.
[Functional-group definitions](https://github.com/phenixace/S2-TOMG-Bench/blob/main/utils/evaluation.py#L168-L208) ·
[SubComponent scoring](https://github.com/phenixace/S2-TOMG-Bench/blob/main/evaluate.py#L223-L242)

### Generating new training data

Provide a ZINC reference CSV with a `smiles` column at
`data/sources/zinc250k/zinc250k_selfies.csv` and a PubChem source dataset with a
`train` split and a `smiles` column at `data/sources/pubchem10m/`. Run the generator from
the repository root with RDKit, pandas, datasets, tqdm, and PyTorch installed.

```sh
python generation.py --task InstructionTuning --num_samples 90000 --seed 42
```

The generator writes `data/instruction_tuning/train.csv`. The legacy training
entry point reads `data/instruction_tuning/<size>/train.csv`. Place a downloaded
release there and select the matching size when training.

### Reproducing a repair

Download `train.csv` from the corresponding original Hugging Face release. For light,
small, medium, or large, retrieve its historical CSV from Git. Replace `large` with the
desired size.

```sh
git show fff3f123fbf29b7d2e969d96a1657a0ef16932b9:data/instruction_tuning/large/train.csv > historical-train.csv
python -m scripts.repair_openmolins released-train.csv repaired-train.csv repair-changes.tsv --historical-csv historical-train.csv --workers 4
```

For xlarge, use the [historical Git LFS CSV](https://media.githubusercontent.com/media/phenixace/TOMG-Bench/9f02ed4f7ed296770dea7cae9554d6eaf95f9f7a/data/OpenMolIns/xlarge/train.csv)
as the historical input, with SHA-256
`4313493312b122aa4be9b314217251e718009bba3569668164dc0b6698eeee98`.

Place the five intermediate CSVs and reports in separate size directories as
`train.csv` and `repair-changes.tsv`. Use the first 150,000 complete rows of the
November 19, 2026 PubChem CID-SMILES dump. The extracted two-column TSV has SHA-256
`ca6444ba5291437bad111d5fbdc0fc172be599e6e40aba1e3b388f5380f39795`.
Use the published S²-Bench CSVs at revision `74746861d1c36d772dce0fc484f0ba62d554632a`
and the ZINC250K CSV. Source and target structures are screened for duplicates against
these references and retained OpenMolIns rows. [PubChem downloads](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) ·
[S²-Bench CSVs](https://huggingface.co/datasets/phenixace/S2-TOMG-Bench/tree/74746861d1c36d772dce0fc484f0ba62d554632a) ·
[ZINC250K](https://github.com/aspuru-guzik-group/chemical_vae/blob/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv)

```sh
python -m scripts.backfill_openmolins repaired-root pubchem-cid-smiles.tsv s2-bench-csvs zinc250k.csv release-root
```

The release was generated and checked with RDKit 2026.03.1.
