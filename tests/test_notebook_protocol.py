"""Tests des vraies définitions du notebook, sans réentraîner les modèles."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
CELLS=json.loads((ROOT/'notebooks/Maintenance_predictive_IND2_complet.ipynb').read_text())['cells']
NAMES={'nested_subset','normalize_windows','intervals','make_windows','audit_splits',
       'read_signal','Encoder','Classifier','augment','nt_xent','seed_everything'}
NAMESPACE={'np':np,'pd':pd,'torch':torch,'nn':nn,'F':F,'deepcopy':deepcopy,
           'random':random,'resample_poly':resample_poly,
           'CLASS_NAMES':['sain','bague_interieure','bille','bague_exterieure']}
from scipy.io import loadmat
NAMESPACE['loadmat']=loadmat
for cell in CELLS:
    if cell['cell_type']!='code':continue
    tree=ast.parse(''.join(cell['source']))
    definitions=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in NAMES]
    if definitions:exec(compile(ast.Module(body=definitions,type_ignores=[]),'<notebook>','exec'),NAMESPACE)


class NotebookProtocol(unittest.TestCase):
    def test_budget_nested_and_rounding_per_class(self):
        y=np.repeat(np.arange(4),[105,420,420,420]);previous=set()
        for fraction,n in [(.01,17),(.05,69),(.2,273),(1.,1365)]:
            ids=NAMESPACE['nested_subset'](y,fraction,17)
            self.assertEqual(len(ids),n);self.assertTrue(previous<=set(ids))
            self.assertEqual(set(y[ids]),set(range(4)));previous=set(ids)

    def test_split_guard_and_duplicate_detection(self):
        cfg=dict(window=128,guard_windows=2,train_end=.6,validation_end=.8,max_samples_per_record=10000,source_loads=[0,1])
        rows=[]
        for label in range(4):
            for load in [0,2]:
                _,r=NAMESPACE['make_windows'](np.arange(10000),dict(record_id=10*load+label,label=label,load=load,sample_rate=12000),cfg)
                rows.extend(r)
        frame=pd.DataFrame(rows);NAMESPACE['audit_splits'](frame,cfg)
        with self.assertRaisesRegex(ValueError,'dupliquées'):
            NAMESPACE['audit_splits'](pd.concat([frame,frame.iloc[:1]]),cfg)

    def test_exact_mat_channel_99(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'99.mat';savemat(path,{'X098_DE_time':np.ones(5000),'X099_DE_time':np.full(5000,2.)})
            self.assertTrue(np.all(NAMESPACE['read_signal'](path,99)==2))
            with self.assertRaises(ValueError):NAMESPACE['read_signal'](path,100)

    def test_normalization_is_per_window(self):
        x=np.arange(2048,dtype=np.float32).reshape(2,1024)
        fn=NAMESPACE['normalize_windows']
        self.assertTrue(np.array_equal(fn(x)[0],fn(x[:1])[0]))
        self.assertTrue(np.isfinite(fn(np.zeros_like(x))).all())

    def test_encoder_dimensions_and_parameters(self):
        model=NAMESPACE['Classifier']();x=torch.zeros(2,1,1024)
        self.assertEqual(tuple(model.encoder(x).shape),(2,64))
        self.assertEqual(tuple(model(x).shape),(2,4))
        self.assertEqual(sum(p.numel() for p in model.parameters()),23108)

    def test_contrastive_gradient_and_invalid_batch(self):
        torch.manual_seed(17);z=torch.randn(4,32,requires_grad=True)
        loss=NAMESPACE['nt_xent'](z,z+.01*torch.randn_like(z));loss.backward()
        self.assertTrue(torch.isfinite(loss).all() and torch.isfinite(z.grad).all())
        with self.assertRaises(ValueError):NAMESPACE['nt_xent'](z[:1],z[:1])

    def test_augmentations_shape_and_mask(self):
        torch.manual_seed(17);x=torch.ones(4,1,1024)
        augmented=NAMESPACE['augment'](x)
        self.assertEqual(tuple(augmented.shape),tuple(x.shape))
        self.assertTrue(torch.isfinite(augmented).all())
        self.assertTrue(torch.all((augmented==0).sum(dim=2)==51))


if __name__=='__main__':unittest.main()
