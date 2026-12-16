"""Compresse un modèle TF.js (graph model) : poids float32 -> uint8 (format de quantification natif de TF.js).
Usage : python tools/quantize.py <dossier_source> <dossier_sortie>"""
import json, sys, pathlib
import numpy as np

src, dst = map(pathlib.Path, sys.argv[1:3])
dst.mkdir(parents=True, exist_ok=True)
model = json.loads((src / 'model.json').read_text())
out = bytearray()
for group in model['weightsManifest']:
    data = b''.join((src / p).read_bytes() for p in group['paths'])
    off = 0
    for w in group['weights']:
        assert 'quantization' not in w, 'déjà quantifié'
        n = int(np.prod(w['shape'])) if w['shape'] else 1
        size = n * 4  # float32 et int32 font 4 octets
        raw = data[off:off + size]; off += size
        if w['dtype'] != 'float32':
            out += raw; continue
        a = np.frombuffer(raw, np.float32)
        lo, hi = float(a.min()), float(a.max())
        scale = (hi - lo) / 255 or 1.0
        q = np.round((a - lo) / scale).astype(np.uint8)
        # TF.js reconstruit : valeur = q * scale + min
        assert np.abs(q * scale + lo - a).max() <= scale, 'erreur de quantification trop grande'
        w['quantization'] = {'dtype': 'uint8', 'min': lo, 'scale': scale}
        out += q.tobytes()
    assert off == len(data), 'taille des poids incohérente'
# Un seul manifeste, découpé en fichiers de 4 Mo.
CH = 4 << 20
shards = [out[i:i + CH] for i in range(0, len(out), CH)]
weights = [w for g in model['weightsManifest'] for w in g['weights']]
model['weightsManifest'] = [{'paths': [f'shard{i + 1}.bin' for i in range(len(shards))], 'weights': weights}]
for i, s in enumerate(shards):
    (dst / f'shard{i + 1}.bin').write_bytes(s)
(dst / 'model.json').write_text(json.dumps(model))
print(f'{len(out) / 1e6:.1f} Mo en {len(shards)} fichiers')
