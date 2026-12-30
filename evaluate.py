"""Evaluate labeled queries against an existing local index, without altering it."""
import argparse
import json
from statistics import median
from time import perf_counter
from urllib.request import urlopen
from urllib.parse import urlencode

parser = argparse.ArgumentParser()
parser.add_argument('labels',help='JSON object mapping queries to relevant file IDs')
parser.add_argument('--port',type=int,default=8765)
args = parser.parse_args()
with open(args.labels) as stream:
    labels = json.load(stream)
base = f'http://127.0.0.1:{args.port}/api/'
with urlopen(base+'status') as response:
    print(json.load(response))
tp = fp = misses = false_answers = negatives = 0
times = []
for query, expected in labels.items():
    start = perf_counter()
    with urlopen(base+'search?'+urlencode({'q':query})) as response:
        found = {r['id'] for r in json.load(response)['results']}
    times.append(1000*(perf_counter()-start))
    relevant = set(expected)
    tp += len(found & relevant)
    fp += len(found - relevant)
    misses += len(relevant - found)
    if not relevant:
        negatives += 1
        false_answers += bool(found)
    if found != relevant:
        print(query,'unexpected',sorted(found-relevant),'missing',sorted(relevant-found))
print('Precision',tp/(tp+fp) if tp+fp else None,'Recall',tp/(tp+misses) if tp+misses else None)
print('False answers on negative queries',false_answers,'of',negatives)
if times:
    print('Median HTTP latency (ms)',round(median(times),2))
