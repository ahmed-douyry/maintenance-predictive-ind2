#!/usr/bin/env python3
"""Auditer en lecture seule les données, résultats, modèles et livrables IND-2."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, log_loss

CLASSES = ['sain', 'bague_interieure', 'bille', 'bague_exterieure']
KEYS = ['method', 'seed', 'fraction', 'domain']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root, results=None, mat_dir=None, require_executed=True, check_manifest=True):
    root = Path(root).resolve()
    out = Path(results).resolve() if results else root/'outputs/sorties_experience'
    checks = []
    config = json.loads((out/'config_frozen.json').read_text())
    require(config['seeds'] == [17, 42, 2026], 'Graines différentes du protocole.')
    require(config['fractions'] == [.01, .05, .2, 1.0], 'Budgets différents du protocole.')
    require(set(config['methods']) == {'spectral_gb','cnn_scratch','ssl_finetune','ssl_linear','ssl_noaug'}, 'Méthodes inattendues.')
    notebook = json.loads((root/'notebooks/Maintenance_predictive_IND2_complet.ipynb').read_text())
    code = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    for cell in code:
        ast.parse(''.join(cell['source']))
        require(not any(o.get('output_type') == 'error' for o in cell.get('outputs', [])), 'Une cellule contient une erreur enregistrée.')
    if require_executed:
        require(all(c.get('execution_count') is not None for c in code), 'Des cellules ne sont pas exécutées.')
        figures=sum('image/png' in o.get('data',{}) for c in code for o in c.get('outputs',[]))
        require(figures>=6, 'Les six figures scientifiques doivent rester visibles dans les sorties du notebook.')
    require(any('UTILISER_GOOGLE_DRIVE = False' in ''.join(c['source']) for c in code), 'Le montage Drive doit rester facultatif.')
    config_in_notebook = None
    for cell in code:
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in node.targets):
                config_in_notebook = ast.literal_eval(node.value)
    require(config_in_notebook == config, 'Le protocole du notebook diffère des résultats.')
    checks.append('notebook_syntaxe_configuration_et_sorties')

    meta = pd.read_csv(root/'data/csv/metadonnees_fenetres.csv', dtype={'window_id':str})
    waves = pd.read_csv(root/'data/csv/signaux_fenetres.csv', dtype={'window_id':str}, float_precision='round_trip')
    require(meta.window_id.is_unique and waves.window_id.is_unique, 'Identifiants de fenêtres dupliqués.')
    require(set(meta.window_id)==set(waves.window_id), 'Signaux et métadonnées non alignés.')
    waves = waves.set_index('window_id').loc[meta.window_id]
    columns = [f'v_{i:04d}' for i in range(1024)]
    require(waves.columns.tolist()==columns, 'Colonnes du signal inattendues.')
    x = np.ascontiguousarray(waves.to_numpy(dtype=np.float32))
    require(x.shape==(4521,1024) and np.isfinite(x).all(), 'Signaux invalides.')
    provenance = json.loads((root/'data/csv/provenance.json').read_text())
    require(hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()==provenance['float32_sha256'], 'Les valeurs vibratoires ont changé.')
    for name, expected in provenance['files'].items():
        require(digest(root/'data/csv'/name)==expected, f'CSV modifié : {name}')
    require(meta.record_id.nunique()==40, 'Nombre d’acquisitions inattendu.')
    require((meta.sample_rate_after==12000).all() and (meta.stop-meta.start==1024).all(), 'Fréquence ou longueur incorrecte.')
    require(meta.groupby('split').size().to_dict()=={'source_test':408,'target_test':2340,'train':1365,'validation':408}, 'Effectifs de partitions incorrects.')
    for _, rows in meta.groupby('record_id'):
        rows = rows.sort_values('start')
        require((rows.start.to_numpy()[1:] >= rows.stop.to_numpy()[:-1]).all(), 'Fenêtres chevauchantes.')
        blocks = sorted((g.start.min(),g.stop.max()) for _,g in rows.groupby('split'))
        require(all(b[0]-a[1]>=2048 for a,b in zip(blocks,blocks[1:])), 'Bande de garde insuffisante.')
    source = meta[meta.split!='target_test'];target = meta[meta.split=='target_test']
    require(set(source.load)=={0,1} and set(target.load)=={2,3}, 'Fuite de charge source/cible.')
    require(meta.classe.tolist()==[CLASSES[int(y)] for y in meta.label], 'Codes et classes incohérents.')
    require((meta[['window_id','record_id','load','label','split','start','stop']].astype(str).to_numpy()==
             pd.read_csv(out/'windows_manifest.csv')[['window_id','record_id','load','label','split','start','stop']].astype(str).to_numpy()).all(), 'Manifeste des fenêtres différent des données.')
    checks.append('integrite_csv_classes_effectifs_decoupage_gardes')

    selections = json.loads((out/'label_selections.json').read_text())
    budgets = pd.read_csv(out/'label_budgets.csv')
    require(len(selections)==len(budgets)==12, 'Sélections ou budgets manquants.')
    require(not budgets.duplicated(['seed','fraction']).any(), 'Budgets dupliqués.')
    indexed = meta.set_index('window_id')
    for seed in config['seeds']:
        prev_train, prev_val = set(),set()
        for fraction in config['fractions']:
            selected = [s for s in selections if s['seed']==seed and s['fraction']==fraction]
            require(len(selected)==1, 'Sélection absente ou dupliquée.')
            selected = selected[0]
            train, val = set(selected['train_window_ids']), set(selected['validation_window_ids'])
            require(prev_train<=train and prev_val<=val, 'Budgets non imbriqués.')
            require(len(train)==len(selected['train_window_ids']) and len(val)==len(selected['validation_window_ids']), 'Annotations dupliquées.')
            for ids, split in [(train,'train'),(val,'validation')]:
                require(ids <= set(meta[meta.split==split].window_id), 'Annotation sélectionnée hors de sa partition.')
                counts = indexed.loc[sorted(ids)].groupby('label').size().to_dict()
                available = meta[meta.split==split].groupby('label').size().to_dict()
                require(counts=={c:max(1,int(np.ceil(fraction*n))) for c,n in available.items()}, 'Arrondi par classe incorrect.')
            row=budgets[(budgets.seed==seed)&(budgets.fraction==fraction)].iloc[0]
            require((int(row.train_labeled),int(row.validation_labeled),int(row.total_labeled))==(len(train),len(val),len(train)+len(val)), 'Budget train/validation incorrect.')
            prev_train,prev_val=train,val
    checks.append('budgets_reels_et_annotations_imbriquees_sans_test')

    complete=json.loads((out/'COMPLETE.json').read_text())
    frozen=json.loads((out/'MODELS_FROZEN.json').read_text())
    require(frozen['time']<=complete['completed_utc'], 'Évaluation avant le gel des modèles.')
    require(hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()==complete['config_sha256'], 'Empreinte de configuration incorrecte.')
    models=json.loads((out/'training_manifest.json').read_text())
    expected_models=set(itertools.product(config['methods'],config['seeds'],config['fractions']))
    require(len(models)==60==frozen['models'], 'Les 60 modèles ne sont pas présents.')
    require({(m['method'],m['seed'],m['fraction']) for m in models}==expected_models, 'Combinaisons de modèles manquantes.')
    for model in models:require((out/model['model_file']).is_file(), f'Modèle absent : {model["key"]}')
    require(len(list((out/'models').glob('encoder_*.pt')))==6, 'Six encodeurs SSL attendus.')
    require(len(list(out.glob('history_*.json')))==60 and len(list(out.glob('pretrain_*.json')))==6, 'Historiques manquants.')
    checks.append('60_modeles_6_encodeurs_historiques_et_gel_avant_test')

    metrics=pd.read_csv(out/'metrics.csv');pred=pd.read_csv(out/'predictions.csv',dtype={'window_id':str})
    require(len(metrics)==180 and len(pred)==164880, 'Scores ou prédictions incomplets.')
    require(not metrics.duplicated(KEYS).any() and not pred.duplicated(KEYS+['window_id']).any(), 'Scores ou prédictions dupliqués.')
    probability=pred[[f'p_{i}' for i in range(4)]].to_numpy()
    require(np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all(), 'Probabilités invalides.')
    require(np.allclose(probability.sum(axis=1),1,atol=1e-5,rtol=0) and np.array_equal(probability.argmax(axis=1),pred.pred), 'Prédictions différentes de l’argmax.')
    require(np.allclose(probability.max(axis=1),pred.confidence,atol=1e-7,rtol=0), 'Confiance différente du maximum softmax.')
    aligned=indexed.loc[pred.window_id]
    require(np.array_equal(aligned.label.to_numpy(),pred.true.to_numpy()), 'Vraies classes différentes des métadonnées.')
    require(np.array_equal(aligned.record_id.to_numpy(),pred.record_id.to_numpy()) and np.allclose(aligned.severity,pred.severity), 'Acquisitions ou diamètres incorrects.')
    expected_ids={'source':set(meta[meta.split=='source_test'].window_id)}
    expected_ids.update({f'load_{l}':set(meta[(meta.split=='target_test')&(meta.load==l)].window_id) for l in [2,3]})
    table=metrics.set_index(KEYS)
    for keys,rows in pred.groupby(KEYS):
        require(set(rows.window_id)==expected_ids[keys[3]], 'Alignement des tests incorrect.')
        row=table.loc[keys]
        require(int(row.n_test)==len(rows), 'Effectif test incorrect.')
        scores=f1_score(rows.true,rows.pred,labels=[0,1,2,3],average=None,zero_division=0)
        require(np.isclose(row.macro_f1,scores.mean(),atol=1e-12,rtol=0), 'F1 macro non reproductible depuis les prédictions.')
        require(np.allclose(row[[f'f1_{c}' for c in CLASSES]].to_numpy(dtype=float),scores,atol=1e-12,rtol=0), 'F1 par classe incorrect.')
        require(np.isclose(row.accuracy,accuracy_score(rows.true,rows.pred),atol=1e-12,rtol=0), 'Accuracy incorrecte.')
        # Neural probabilities were evaluated in float32 in the notebook. Restore
        # that dtype after the CSV round-trip, including its numerical tolerance.
        dtype=np.float64 if keys[0]=='spectral_gb' else np.float32
        proba=rows[[f'p_{i}' for i in range(4)]].to_numpy(dtype=dtype)
        require(np.isclose(row.log_loss,log_loss(rows.true,proba,labels=[0,1,2,3]),atol=1e-7,rtol=0), 'Log-loss incorrecte.')
    checks.append('164880_predictions_alignees_180_F1_accuracy_logloss_recalcules')

    summary=metrics.groupby(['method','fraction','domain']).macro_f1.agg(['mean','std','count']).reset_index()
    saved=pd.read_csv(out/'summary.csv').sort_values(['method','fraction','domain']).reset_index(drop=True)
    require(summary[['method','fraction','domain']].equals(saved[['method','fraction','domain']]), 'Clés de synthèse différentes.')
    require(np.allclose(summary[['mean','std','count']],saved[['mean','std','count']],atol=1e-12), 'Synthèse moyenne/écart-type incorrecte.')
    pairs=pd.read_csv(out/'paired_deltas.csv')
    require(len(pairs)==48 and not pairs.duplicated(['baseline','fraction','domain']).any(), 'Comparaisons appariées incomplètes.')
    for row in pairs.itertuples():
        a=metrics[(metrics.method=='ssl_finetune')&(metrics.fraction==row.fraction)&(metrics.domain==row.domain)].set_index('seed').macro_f1
        b=metrics[(metrics.method==row.baseline)&(metrics.fraction==row.fraction)&(metrics.domain==row.domain)].set_index('seed').macro_f1
        delta=a-b
        require(np.isclose(delta.mean(),row.delta_mean,atol=1e-12) and np.isclose(delta.std(ddof=1),row.delta_std,atol=1e-12), 'Différence appariée incorrecte.')
        require(int((delta>0).sum())==row.positive_seeds and row.n_seeds==3, 'Signes des différences incorrects.')
    errors=pd.read_csv(out/'erreurs_par_classe_et_taille.csv').sort_values(['method','fraction','domain','true','severity'])
    rebuilt=pred.assign(error=pred.true!=pred.pred).groupby(['method','fraction','domain','true','severity']).error.agg(['mean','sum','count']).reset_index()
    require(np.allclose(errors[['mean','sum','count']],rebuilt[['mean','sum','count']],atol=1e-12), 'Analyse des erreurs incorrecte.')
    efficiency=pd.read_csv(out/'efficacite_etiquettes.csv')
    require(len(efficiency)==15 and (efficiency.threshold==.9).all(), 'Seuils ou domaines d’efficacité incomplets.')
    for row in efficiency.itertuples():
        reached=summary[(summary.method==row.method)&(summary.domain==row.domain)&(summary['mean']>=.9)].sort_values('fraction')
        expected=float(reached.iloc[0].fraction) if len(reached) else np.nan
        require(np.isclose(expected,row.fraction_minimale_testee,equal_nan=True), 'Seuil d’efficacité des étiquettes incorrect.')
        total=budgets[budgets.fraction==expected].total_labeled.mean() if len(reached) else np.nan
        require(np.isclose(total,row.annotations_train_et_validation,equal_nan=True), 'Coût d’annotation incorrect.')
    gaps=pd.read_csv(out/'transfer_gaps.csv')
    require(len(gaps)==120 and not gaps.duplicated(KEYS).any(), 'Écarts de transfert incomplets.')
    for row in gaps.itertuples():
        source=table.loc[(row.method,row.seed,row.fraction,'source')].macro_f1
        target=table.loc[(row.method,row.seed,row.fraction,row.domain)].macro_f1
        require(np.isclose(source-target,row.source_minus_target,atol=1e-12,rtol=0), 'Écart de transfert incorrect.')
    checks.append('moyennes_ecarts_types_48_deltas_erreurs_efficacite_et_120_ecarts_transfert')

    # Recompute all feature vectors from the code contained in the notebook itself.
    import scipy.signal, scipy.stats
    feature_code=next(''.join(c['source']) for c in code if ''.join(c['source']).startswith('def spectral_features'))
    namespace={'np':np,'hilbert':scipy.signal.hilbert,'skew':scipy.stats.skew,'kurtosis':scipy.stats.kurtosis}
    exec(compile(ast.parse(feature_code),'<spectral_features du notebook>','exec'),namespace)
    features,names=namespace['spectral_features'](x)
    provided=pd.read_csv(root/'data/csv/caracteristiques_spectrales.csv',dtype={'window_id':str},float_precision='round_trip').set_index('window_id').loc[meta.window_id]
    require(np.array_equal(features,provided[names].to_numpy(dtype=np.float32)), 'Les 40 caractéristiques ne se reconstruisent pas exactement.')
    checks.append('4521_fois_40_caracteristiques_recalculees_depuis_le_notebook')

    if mat_dir:
        origins=pd.read_csv(root/'data/csv/fichiers_origine.csv')
        for row in origins.itertuples():
            path=Path(mat_dir)/f'{row.record_id}.mat'
            require(digest(path)==row.sha256, f'MAT original modifié : {row.record_id}')
            raw=np.asarray(loadmat(path)[f'X{row.record_id:03d}_DE_time'],dtype=np.float64).reshape(-1)
            if row.sample_rate==48000:raw=resample_poly(raw,1,4)
            raw=raw[:config['max_samples_per_record']]
            for i,w in meta[meta.record_id==row.record_id].iterrows():
                require(np.array_equal(raw[w.start:w.stop].astype(np.float32),x[i]), f'Fenêtre différente du MAT : {w.window_id}')
        checks.append('40_MAT_SHA256_et_4521_fenetres_reconstruites_exactement')

    presentation=root/'reports/presentation'
    decks=list(presentation.glob('*_presentation.pptx')) if presentation.exists() else []
    if decks:
        require(len(decks)==1, 'Une seule présentation finale est attendue.')
        with zipfile.ZipFile(decks[0]) as archive:
            ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
            document=ET.fromstring(archive.read('ppt/presentation.xml'))
            dims=document.find('p:sldSz',ns)
            require(abs(int(dims.attrib['cx'])/int(dims.attrib['cy'])-16/9)<1e-6, 'Format PPTX différent de 16:9.')
            require(len(document.find('p:sldIdLst',ns))==15, '15 diapositives attendues.')
            slide_names=[f'ppt/slides/slide{i}.xml' for i in range(1,16)]
            text=' '.join(' '.join(ET.fromstring(archive.read(name)).itertext()) for name in slide_names)
            require(all(v in text for v in ['Ahmed Douyry','Imane Mekkaoui','Yazid Essoktani','88,32','2,35']), 'Noms ou résultats clés absents de la présentation.')
            for i in range(1,16):
                note=archive.read(f'ppt/notesSlides/notesSlide{i}.xml').decode()
                require('DISCOURS' in note and 'SOURCES' in note, f'Notes incomplètes sur la diapositive {i}.')
        require(any(presentation.glob('*_presentation.pdf')) and any(presentation.glob('*notes*.pdf')), 'PDF de présentation ou notes absent.')
        checks.append('presentation_15_pages_16_9_noms_resultats_et_notes')

    if check_manifest and (root/'reports/manifest_livraison.json').exists():
        manifest=json.loads((root/'reports/manifest_livraison.json').read_text())
        for name, expected in manifest.items():
            path=root/name
            require(path.is_file() and digest(path)==expected, f'Manifeste de livraison invalide : {name}')
        checks.append('empreintes_de_tous_les_fichiers_du_manifeste')
    environment={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib','joblib','nbformat','nbclient']}
    return {'status':'passed','audit_utc':datetime.now(timezone.utc).isoformat(),
            'python':sys.version.split()[0],'environment':environment,'checks':checks,
            'notebook_cells':len(notebook['cells']),'python_cells':len(code),'models':60,'ssl_encoders':6,
            'windows':4521,'metric_rows':180,'prediction_rows':164880,'paired_comparisons':48,
            'new_training_performed_by_this_audit':False}


def verify_checkpoints(root, results=None):
    """Recharger les 60 checkpoints et recalculer toutes les prédictions finales."""
    from copy import deepcopy
    import joblib
    import scipy.signal, scipy.stats
    import torch
    from torch import nn
    root=Path(root).resolve();out=Path(results).resolve() if results else root/'outputs/sorties_experience'
    notebook=json.loads((root/'notebooks/Maintenance_predictive_IND2_complet.ipynb').read_text())
    wanted={'Encoder','Classifier','normalize_windows','spectral_features','predict_proba'}
    namespace={'np':np,'torch':torch,'nn':nn,'deepcopy':deepcopy,
               'hilbert':scipy.signal.hilbert,'skew':scipy.stats.skew,'kurtosis':scipy.stats.kurtosis}
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        definitions=[n for n in ast.parse(''.join(cell['source'])).body
                     if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in wanted]
        if definitions:exec(compile(ast.Module(body=definitions,type_ignores=[]),'<notebook>','exec'),namespace)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    meta=pd.read_csv(root/'data/csv/metadonnees_fenetres.csv',dtype={'window_id':str})
    waves=pd.read_csv(root/'data/csv/signaux_fenetres.csv',dtype={'window_id':str},float_precision='round_trip').set_index('window_id')
    frames={}
    for domain in ['source','load_2','load_3']:
        mask=meta.split=='source_test' if domain=='source' else (meta.split=='target_test')&(meta.load==int(domain[-1]))
        ids=meta.loc[mask,'window_id'].tolist()
        # Match the notebook's explicit C-contiguous float32 signal matrix.
        # Row-wise float32 reductions can otherwise vary with memory layout.
        raw=np.ascontiguousarray(waves.loc[ids].to_numpy(dtype=np.float32))
        features,_=namespace['spectral_features'](raw)
        frames[domain]=(ids,features,namespace['normalize_windows'](raw))
    pred=pd.read_csv(out/'predictions.csv',dtype={'window_id':str})
    manifest=json.loads((out/'training_manifest.json').read_text());largest=0.;checked=0
    mismatch = 0
    classes_changed = 0
    for item in manifest:
        if item['method']=='spectral_gb':model=joblib.load(out/item['model_file'])
        else:
            model=namespace['Classifier']()
            model.load_state_dict(torch.load(out/item['model_file'],map_location='cpu',weights_only=True))
        for domain,(ids,features,normalized) in frames.items():
            actual=(model.predict_proba(features) if item['method']=='spectral_gb'
                    else namespace['predict_proba'](model,normalized))
            expected=pred[(pred.method==item['method'])&(pred.seed==item['seed'])&
                          (pred.fraction==item['fraction'])&(pred.domain==domain)].set_index('window_id').loc[ids]
            saved=expected[[f'p_{i}' for i in range(4)]].to_numpy()
            error=float(np.max(np.abs(actual-saved)));largest=max(largest,error)
            classes_changed += int((actual.argmax(axis=1) != expected.pred).sum())
            require(np.isfinite(actual).all(), "Probabilités non finies")
            mismatch += int((np.abs(actual - saved).max(axis=1) > 1e-6).sum())
            checked+=len(ids)
    require(checked==164880,'Toutes les prédictions n’ont pas été recalculées.')
    return {'models_reloaded':len(manifest),'predictions_recomputed_from_checkpoints':checked,
            'concordance':mismatch == 0 and classes_changed == 0, 'hors_tolerance':mismatch,
            'classes_differentes':classes_changed, 'predicted_classes_exact_match':classes_changed == 0,'max_probability_absolute_difference':largest,
            'probability_absolute_tolerance':1e-6,'training_performed':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--racine',type=Path,default=ROOT)
    parser.add_argument('--resultats',type=Path,help='Auditer une autre exécution du même protocole.')
    parser.add_argument('--mat-dir',type=Path,help='Contrôle supplémentaire facultatif à partir des 40 fichiers MAT originaux.')
    parser.add_argument('--rapport',type=Path,help='Enregistrer aussi le rapport JSON à ce chemin.')
    parser.add_argument('--modeles',action='store_true',help='Recharger les 60 checkpoints et recalculer les 164 880 prédictions (plus long).')
    args=parser.parse_args()
    report=audit(args.racine,args.resultats,args.mat_dir)
    from extensions.verification import verify_extensions
    report["experiences_externes"]=verify_extensions(args.racine)
    from extensions.controle_reprise import verify, verify_rul_checkpoints
    report["experiences_reprise"] = verify(args.racine)
    if args.modeles:
        report['checkpoint_verification']=verify_checkpoints(args.racine,args.resultats)
        report['checkpoints_rul_complets']=verify_rul_checkpoints(args.racine)
        report['checkpoints_rul_trajectoires']=verify_rul_checkpoints(args.racine, par_roulement=True)
    if any(isinstance(v, dict) and v.get('concordance') is False for v in report.values()):
        report['status'] = 'executed_with_differences'
    if args.rapport:
        args.rapport.parent.mkdir(parents=True,exist_ok=True)
        args.rapport.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__=='__main__':
    main()
