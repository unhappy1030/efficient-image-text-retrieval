"""각 데이터셋 5장 랜덤 샘플링 → 이미지 + 원본/재캡션 병렬 비교 HTML."""
import base64
import html as htmllib
import io
import json
import random
import tarfile
from pathlib import Path

from PIL import Image

DATA = Path('/home/unhappy1030/repo/Track1/track1_datasets')
OUT = Path('/home/unhappy1030/repo/Track1/caption_preview.html')
DATASETS = ['flickr30k', 'docci', 'mscoco', 'visual_genome', 'nocaps', 'pascal50s',
            'cc3m', 'cc12m', 'redcaps', 'sbu', 'coyo700m', 'pixelprose', 'sa-1b']
N = 5
SEED = 7


def load_image(ref: str, tar_cache: dict):
    try:
        if ref.startswith('TAR::'):
            _, rel, entry = ref.split('::', 2)
            abs_path = str(DATA / rel)
            if abs_path not in tar_cache:
                if len(tar_cache) >= 8:
                    k, old = next(iter(tar_cache.items()))
                    old.close()
                    del tar_cache[k]
                tar_cache[abs_path] = tarfile.open(abs_path, 'r')
            tf = tar_cache[abs_path]
            data = tf.extractfile(tf.getmember(entry)).read()
            return Image.open(io.BytesIO(data)).convert('RGB')
        p = DATA / ref if not ref.startswith('/') else Path(ref)
        return Image.open(p).convert('RGB')
    except Exception as e:
        return None


def img_to_b64(img: Image.Image, max_side=320) -> str:
    w, h = img.size
    if max(w, h) > max_side:
        if w >= h:
            img = img.resize((max_side, int(h * max_side / w)), Image.BICUBIC)
        else:
            img = img.resize((int(w * max_side / h), max_side), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=80)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def load_recaps(ds_name: str) -> dict:
    out = {}
    for p in sorted((DATA / ds_name).glob('recaptions_rank*.jsonl')):
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                out[r['key']] = [str(c).strip() for c in r.get('captions', []) if str(c).strip()]
    return out


def pick_samples(ds_name: str, n=N):
    manifest = DATA / ds_name / 'manifest.jsonl'
    with open(manifest) as f:
        lines = f.readlines()
    rng = random.Random(SEED + hash(ds_name) % 10000)
    picks = rng.sample(lines, min(n, len(lines)))
    return [json.loads(l) for l in picks]


def esc(s: str) -> str:
    return htmllib.escape(str(s))


CSS = """
body{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:1400px;margin:20px auto;padding:10px;background:#fafafa}
h1{border-bottom:3px solid #222;padding-bottom:6px}
h2{margin-top:48px;padding:8px 12px;background:#222;color:#fff;border-radius:4px}
table{border-collapse:collapse;width:100%;margin:8px 0;background:#fff}
td{vertical-align:top;padding:10px;border-bottom:1px solid #e0e0e0}
td:first-child{width:340px}
img{max-width:320px;max-height:320px;display:block;border:1px solid #ccc}
.caps{font-size:13px;line-height:1.5}
.key{color:#888;font-size:11px;margin-bottom:6px;font-family:monospace}
.lbl{font-weight:bold;margin-top:8px;display:block}
.orig li{color:#444}
.recap li{color:#0a3c6e}
.recap{background:#eef4ff;padding:6px 10px;border-left:3px solid #4a7cc2;border-radius:2px;margin-top:4px}
.orig{background:#fff7ee;padding:6px 10px;border-left:3px solid #c29a4a;border-radius:2px;margin-top:4px}
ul{margin:4px 0;padding-left:20px}
.miss{color:#999;font-style:italic}
"""


def main():
    parts = [
        '<!DOCTYPE html><html><head><meta charset="utf-8">',
        f'<title>Caption Preview</title><style>{CSS}</style></head><body>',
        f'<h1>Caption preview — {len(DATASETS)} datasets × {N} samples</h1>',
    ]
    for ds in DATASETS:
        recaps = load_recaps(ds)
        samples = pick_samples(ds)
        tar_cache = {}
        parts.append(f'<h2>{esc(ds)} <span style="font-weight:normal;font-size:13px">({len(recaps):,} recap entries)</span></h2>')
        parts.append('<table>')
        for r in samples:
            ref = r.get('image_ref') or r.get('image_path') or ''
            img = load_image(ref, tar_cache)
            if img is not None:
                b64 = img_to_b64(img)
                img_html = f'<img src="data:image/jpeg;base64,{b64}" alt="">'
            else:
                img_html = f'<div class="miss">(image load failed)<br><small>{esc(ref)}</small></div>'
            key = r['key']
            orig = r.get('captions', []) or []
            syn = recaps.get(key, [])
            orig_html = ('<ul>' + ''.join(f'<li>{esc(c)}</li>' for c in orig) + '</ul>') \
                        if orig else '<span class="miss">(no original)</span>'
            syn_html = ('<ul>' + ''.join(f'<li>{esc(c)}</li>' for c in syn) + '</ul>') \
                        if syn else '<span class="miss">(no recap)</span>'
            parts.append(
                f'<tr><td>{img_html}</td>'
                f'<td class="caps"><div class="key">{esc(key)}</div>'
                f'<span class="lbl">Original ({len(orig)})</span>'
                f'<div class="orig">{orig_html}</div>'
                f'<span class="lbl">Recaption ({len(syn)})</span>'
                f'<div class="recap">{syn_html}</div></td></tr>'
            )
        parts.append('</table>')
        for tf in tar_cache.values():
            try:
                tf.close()
            except Exception:
                pass

    parts.append('</body></html>')
    OUT.write_text('\n'.join(parts), encoding='utf-8')
    print(f'wrote {OUT} ({OUT.stat().st_size/1024:.1f} KB)')


if __name__ == '__main__':
    main()
