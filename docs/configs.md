# Configurations and seeds

The runner reads the scientific fields in the registered JSON files. `configs/frozen/science_inputs.json` pins the distributed inputs. `configs/frozen/science_sources.json` records the source hashes. The [source commitments](../preregistration/source_commitments.json) identify the original protocols and registrations.

The YAML files expose the platform admissions, initial banks' hashes, excitation levels, analysis rules and selected controller or network settings. Each YAML view links to the frozen JSON source or the module that defines the constants. The runner reads the pinned JSON, the scientific constants and the frozen task and seed identities.

```sh
.venv-analysis/bin/python -B -m pytest tests/test_release_config.py
```

The seed streams keep the high byte and the original identity and substream strings. E10 production uses stream 44 and its BLAKE2b namespace. E11 uses stream 48 with its distinct production hash. The CSVs in `configs/seeds/` list the experimental units and original seeds. Gating, frozen E4/E5 inputs and the smoke run use separate identities.
