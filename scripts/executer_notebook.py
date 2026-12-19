#!/usr/bin/env python3
"""Exécuter le notebook autonome dans un dossier isolé, sans écraser les résultats livrés."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def compare_results(reference, reproduced):
    """Comparer les résultats scientifiques, en excluant les durées de calcul."""
    import numpy as np
    import pandas as pd
    keys=['method','seed','fraction','domain']
    a=pd.read_csv(Path(reference)/'metrics.csv').sort_values(keys).reset_index(drop=True)
    b=pd.read_csv(Path(reproduced)/'metrics.csv').sort_values(keys).reset_index(drop=True)
    if not a[keys].equals(b[keys]):
        raise ValueError('Les combinaisons des modèles/domaines diffèrent de la référence.')
    if a.duplicated(keys).any() or not np.isfinite([a.macro_f1, b.macro_f1]).all():
        raise ValueError('Scores F1 non finis ou clés dupliquées.')
    metric_rows = len(a)
    f1_difference=float(np.max(np.abs(a.macro_f1-b.macro_f1)))
    a=pd.read_csv(Path(reference)/'predictions.csv',dtype={'window_id':str})
    b=pd.read_csv(Path(reproduced)/'predictions.csv',dtype={'window_id':str})
    common=keys+['window_id']
    merged=a.merge(b,on=common,suffixes=('_reference','_reproduction'),validate='one_to_one')
    if len(merged)!=len(a) or len(merged)!=len(b):
        raise ValueError('Les identifiants des prédictions diffèrent de la référence.')
    same_classes=bool(np.array_equal(merged.pred_reference,merged.pred_reproduction))
    if not np.array_equal(merged.true_reference,merged.true_reproduction):
        raise ValueError('Les étiquettes de test diffèrent de la référence.')
    probabilities = [f'p_{i}' for i in range(4)]
    for frame in (a, b):
        values = frame[probabilities].to_numpy()
        if not np.isfinite(values).all() or not np.array_equal(values.argmax(1), frame.pred):
            raise ValueError("Probabilités et classes incompatibles")
    max_probability_difference = float(np.max(np.abs(
        merged[[col + '_reference' for col in probabilities]].to_numpy() -
        merged[[col + '_reproduction' for col in probabilities]].to_numpy())))
    return {'reference_metric_rows': metric_rows,
            'prediction_rows_compared':len(merged),'max_macro_f1_absolute_difference':f1_difference,
            'predicted_classes_exact_match':same_classes,
            'classes_differentes_par_methode':{
                method: int((g.pred_reference != g.pred_reproduction).sum())
                for method, g in merged.groupby('method')},
            'max_probability_absolute_difference':max_probability_difference,
            'scientific_results_match_reference':same_classes and f1_difference<=1e-12,
            'timings_compared':False}


def compare_transfer_results(reference, reproduced):
    """Comparer chaque identifiant, cible et prédiction des deux transferts."""
    import pandas as pd
    specifications = [
        ("outputs/resultats_rul_brut", "predictions.csv.gz",
         ["domain", "pli", "graine", "budget", "methode", "bearing", "age_min"]),
        ("outputs/resultats_mfpt", "predictions.csv", ["domain", "method", "seed", "fraction", "row"]),
        ("outputs/resultats_transfert_reprise/comparaison", "predictions.csv.gz", ["domain","method","seed","fraction","row"]),
        ("outputs/resultats_cwru_acquisitions", "predictions.csv.gz", ["method","seed","domain","fraction","window_id"]),
        ("outputs/resultats_xjtu_trajectoires", "predictions.csv.gz", ["methode","budget","graine","bearing","age_min"]),
        ("outputs/resultats_xjtu_complets", "predictions.csv.gz", ["methode","budget","graine","bearing","age_min"]),
    ]
    checks = {}
    for folder, filename, keys in specifications:
        left = pd.read_csv(reference / folder / filename)
        right = pd.read_csv(reproduced / folder / filename)
        checks[folder] = compare_predictions(left, right, keys)
    return checks


def compare_predictions(left, right, keys):
    """Aligner les observations et quantifier les écarts par méthode."""
    import numpy as np

    a = left.set_index(keys, verify_integrity=True).sort_index()
    b = right.set_index(keys, verify_integrity=True).sort_index()
    if not a.index.equals(b.index) or not len(a):
        raise ValueError("Cohortes différentes ou vides")
    diagnostic = "method" in keys
    truth, pred = ("true", "pred") if diagnostic else ("rul_min", "prediction_min")
    for frame in (a, b):
        if not np.isfinite(frame[[truth, pred]]).all().all():
            raise ValueError("Cible ou prédiction non finie")
    np.testing.assert_allclose(a[truth], b[truth], rtol=0, atol=1e-12)
    diff = (a[pred] - b[pred]).abs()
    tolerance = 0 if diagnostic else 1e-4
    groups = diff.groupby(level="method" if diagnostic else "methode")
    return {
        "predictions": len(diff), "match_reference": bool((diff <= tolerance).all()),
        "tolerance_absolue": tolerance, "max_difference": float(diff.max()),
        "par_methode": {
            name: {"n": len(g), "hors_tolerance": int((g > tolerance).sum()),
                   "ecart_moyen_absolu": float(g.mean()), "ecart_max": float(g.max())}
            for name, g in groups
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reentrainer', action='store_true', help='Réapprendre les 60 modèles et les six encodeurs. Par défaut : relire les résultats fournis.')
    parser.add_argument('--sortie', type=Path, help='Dossier nouveau ou vide. Par défaut : reproductions/<mode>_<date>.')
    args = parser.parse_args()
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    root = ROOT
    mode = 'entrainement' if args.reentrainer else 'lecture'
    output = (args.sortie or root/'reproductions'/f'{mode}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}').resolve()
    if output == root or (output.exists() and any(output.iterdir())):
        raise SystemExit('La sortie doit être un dossier nouveau ou vide, distinct du dépôt.')
    # Reject an ancestor of the source, too: copying into it would mix the delivery and audit.
    if root.is_relative_to(output):
        raise SystemExit('La sortie ne doit pas être un parent du dépôt.')
    for protected in ['data', 'outputs', 'reports', 'notebooks', 'scripts', 'extensions', 'docs', 'tests', '.git']:
        if output.is_relative_to(root/protected):
            raise SystemExit(f'La sortie ne doit pas se trouver dans {protected}/. Utiliser reproductions/ ou un dossier extérieur.')
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root/'data/csv', output/'data/csv')
    if not args.reentrainer:
        shutil.copytree(root/'outputs/sorties_experience', output/'outputs/sorties_experience')
    for name in ["data/donnees_transfert","outputs/sorties_rul","outputs/resultats_rul_brut","outputs/resultats_mfpt"]:
        shutil.copytree(root/name,output/name)
    if args.reentrainer:
        shutil.copytree(root/'data/donnees_xjtu_completes', output/'data/donnees_xjtu_completes')
    else:
        for folder, names in [('outputs/resultats_cwru_acquisitions', ['scores.csv', 'performance.png']),
                              ('outputs/resultats_transfert_reprise/comparaison', ['scores.csv']),
                              ('outputs/resultats_xjtu_complets', ['scores.csv','performance.png']),
                              ('outputs/resultats_xjtu_trajectoires', ['scores.csv','performance.png'])]:
            (output/folder).mkdir(parents=True)
            for name in names:
                shutil.copy2(root/folder/name, output/folder/name)
    source = root/'notebooks/Maintenance_predictive_IND2_complet.ipynb'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    notebook = nbformat.read(source, as_version=4)
    training_switches = 0
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        cell.source, count = re.subn(r'^REENTRAINER\s*=\s*(True|False)\s*$', f'REENTRAINER = {args.reentrainer}', cell.source, flags=re.MULTILINE)
        cell.source = re.sub(r'^REENTRAINER_TRANSFERT = (True|False)$', f'REENTRAINER_TRANSFERT = {args.reentrainer}', cell.source, flags=re.MULTILINE)
        training_switches += count
        cell.source = re.sub(r'^UTILISER_GOOGLE_DRIVE\s*=\s*(True|False)\s*$', 'UTILISER_GOOGLE_DRIVE = False', cell.source, flags=re.MULTILINE)
        cell.outputs = []
        cell.execution_count = None
    if training_switches != 1:
        raise SystemExit('Un unique paramètre REENTRAINER est attendu dans le notebook.')
    code_total = sum(c.cell_type == 'code' for c in notebook.cells)
    started = time.perf_counter()
    def progress(cell, cell_index, **kwargs):
        if cell.cell_type == 'code':
            print(f'Cellule {cell_index + 1}/{len(notebook.cells)} : {cell.source.splitlines()[0][:100]}', flush=True)
    print(f'Mode : {mode}. Python : {sys.executable}. Sortie : {output}', flush=True)
    # Inline is required to keep plots in the executed notebook. Agg alone saves
    # files correctly but plt.show() would leave the notebook without figures.
    os.environ['MPLBACKEND'] = 'module://matplotlib_inline.backend_inline'
    with tempfile.TemporaryDirectory(prefix='ind2-kernel-') as directory:
        kernel = Path(directory)/'ind2-current'
        kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'], 'display_name':'IND2 Python courant', 'language':'python'}))
        manager = KernelManager(kernel_name='ind2-current', kernel_spec_manager=KernelSpecManager(kernel_dirs=[directory]))
        client = NotebookClient(notebook, km=manager, timeout=2400, allow_errors=False,
                                resources={'metadata':{'path':str(output)}}, on_cell_start=progress)
        try:
            client.execute()
        except Exception:
            nbformat.write(notebook, output/'notebook_echec.ipynb')
            raise
    executed = sum(c.execution_count is not None for c in notebook.cells if c.cell_type == 'code')
    if executed != code_total:
        raise RuntimeError(f'{executed}/{code_total} cellules exécutées seulement.')
    figures=sum('image/png' in output.get('data',{}) for cell in notebook.cells for output in cell.get('outputs',[]))
    if figures < 6:
        raise RuntimeError(f'Seulement {figures} figures intégrées au notebook ; au moins six sont attendues.')
    nbformat.write(notebook, output/'Maintenance_predictive_IND2_complet_execute.ipynb')
    report = {'status':'passed','mode':mode,'completed_utc':datetime.now(timezone.utc).isoformat(),
              'python':sys.version.split()[0], 'elapsed_seconds':time.perf_counter()-started,
              'notebook_source_sha256':source_hash,
              'code_cells':code_total,'executed_cells':executed,'embedded_png_figures':figures,'isolated':True,
              'retrained_cwru_and_transfers':args.reentrainer,'refit_historical_rul_baselines':True,'original_results_overwritten':False}
    if args.reentrainer:
        report['comparison_to_supplied_results']=compare_results(root/'outputs/sorties_experience',output/'outputs/sorties_experience')
        transfer_runs = list(output.glob("transfert_reproduction_*"))
        if len(transfer_runs) != 1:
            raise ValueError("Le réentraînement doit produire une expérience de transfert.")
        report["comparison_transfers"] = compare_transfer_results(root,transfer_runs[0])
        import pandas as pd
        (historical_rul,) = output.glob("rul_reproduction_*")
        report["comparison_transfers"]["sorties_rul"] = compare_predictions(
            pd.read_csv(root / "outputs/sorties_rul/predictions.csv.gz"),
            pd.read_csv(historical_rul / "predictions.csv.gz"),
            ["methode", "graine", "budget", "bearing", "age_min"])
        if not (report['comparison_to_supplied_results']['scientific_results_match_reference']
                and all(check['match_reference'] for check in report['comparison_transfers'].values())):
            report['status'] = 'executed_with_differences'
    (output/'execution.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
