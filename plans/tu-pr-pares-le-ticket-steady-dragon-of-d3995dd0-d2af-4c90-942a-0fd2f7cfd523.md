# Ticket #34: valider les arguments CLI de loadgen.py et set_alias.py

## Context
`--window 0` boucle sans fin dans `p95_by_window` (scripts/loadgen.py:87-90). `--rate 0` lève ZeroDivisionError dans le thread (loadgen.py:51). `set_alias.py:11` déstructure `sys.argv[1:3]` sans contrôle. Modèle à suivre : scripts/export_model.py:27-28 et tests/unit/test_registry.py:84-87.

## Changements (patch estimé ~35 lignes, limite 80)

1. scripts/loadgen.py
   - Ajouter `import math` si absent.
   - Ajouter un type argparse unique `positive(s)` avant le bloc `__main__`: `float(s)`, puis `argparse.ArgumentTypeError` si `not math.isfinite(v) or v <= 0`. argparse préfixe déjà « argument --window: », donc le nom de l'argument est cité sans paramètre `name`.
   - Lignes 97-99 : `type=positive` pour `--rate`, `--duration`, `--window` (défauts inchangés).
   - Pas de réutilisation de `sensor_failure.predict.number` : ce module importe joblib et pandas via features, et loadgen.py n'importe rien de `sensor_failure` aujourd'hui.
   - `parse_args()` s'exécute avant `LoadGen(...).start()` : aucune requête envoyée, code de sortie 2.

2. scripts/set_alias.py
   - Remplacer la ligne 11 par un contrôle avant tout appel mlflow: `if len(sys.argv) != 3 or not sys.argv[2].isdigit(): sys.exit("usage: python scripts/set_alias.py <alias> <version number>")`, puis `alias, version = sys.argv[1:3]`.

3. tests/unit/test_loadgen.py (ajouter `import runpy`, `from pathlib import Path`, `ROOT`)
   - Test paramétré sur `["--window","0"]`, `["--rate","0"]`, `["--rate","-1"]`, `["--duration","-1"]`, `["--rate","inf"]` : `monkeypatch.setattr("sys.argv", ["loadgen.py", *args])`, `pytest.raises(SystemExit) as e` autour de `runpy.run_path(ROOT/"scripts"/"loadgen.py", run_name="__main__")`, assertions `e.value.code == 2` et nom de l'argument dans `capsys.readouterr().err`. `match=` ne s'applique pas à un code entier.

4. tests/unit/test_registry.py
   - Test paramétré sur `["set_alias.py"]` et `["set_alias.py","champion","latest"]` : `pytest.raises(SystemExit, match="usage")` + `runpy.run_path`, même motif que `test_export_cli_rejects_non_number`. La fixture `reg` n'est pas nécessaire.

## Contraintes
- Aucun commentaire ni docstring ajouté (CLAUDE.md global). Ne pas toucher aux existants (loadgen.py:48, 68, 83).
- Aucun CLAUDE.md, guards.txt ni feature-map.md dans le dépôt. Ruff : E,F,I,B,UP, ligne 100.
- Ne pas modifier les tests existants.

## Vérification
- `bash ~/.claude/scripts/run_tests.sh tests/unit/test_loadgen.py tests/unit/test_registry.py`, puis suite complète : 117 existants verts + 7 nouveaux.
- `ruff check .`
- Preuve d'exécution : `time python scripts/loadgen.py --window 0` (code 2, < 5 s, stderr cite `--window`), `python scripts/set_alias.py` et `python scripts/set_alias.py champion latest` (message `usage`, pas de traceback).

## Limites connues (hors périmètre)
- `--window 1e-10` reste valide (> 0) mais `t0 += window` ne change plus `t0` pour des horodatages ~1.7e9 : boucle sans fin possible. Voie de montée : plancher sur `--window` ou itération par `int((ts - t0) / window)`.
- `--rate 1e308` reste accepté (pas de plafond demandé).
