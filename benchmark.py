"""Measure retrieval overhead separately from inference using synthetic data."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from engine import Index
import numpy as np

index = Index(':memory:',Path('no-model'))
rng = np.random.default_rng(42)
query = rng.standard_normal(384,dtype=np.float32)
query /= np.linalg.norm(query)
index.model = SimpleNamespace(encode=lambda text:query,
    chunks=lambda body:[query if ' 4242 ' in body else rng.standard_normal(384,dtype=np.float32)])
for i in range(8000):
    index.add(f'record_{i}.txt',f'Invoice number {i} for item {i%31}')
assert len(index.search('invoice 4242'))==1
assert not index.search('invoice 99999')
for label, model, text in [('FTS',None,'invoice 4242'),('Hybrid excluding inference',index.model,'invoice 4242')]:
    index.model = model
    times = []
    for _ in range(200):
        start = perf_counter()
        assert len(index.search(text))==1
        times.append(1000*(perf_counter()-start))
    print(label,'p50/p95 ms',np.round(np.percentile(times,[50,95]),3))
