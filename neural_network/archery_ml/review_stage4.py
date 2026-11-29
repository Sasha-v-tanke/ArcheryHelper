"""Local, read-only review desk for Stage 3 to Stage 4 impact ownership."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from neural_network.archery_ml.contracts import load_manifest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_queue(manifest: Path, geometry_results: Path | None,
                data_root: Path) -> tuple[list[dict], dict[str, Path]]:
    """Show raw image points; optional geometry provides face previews."""
    root = data_root.resolve()
    manifest = manifest.resolve()
    if not manifest.is_file() or not manifest.is_relative_to(root):
        raise ValueError("manifest must be a file inside data root")
    if geometry_results is not None:
        geometry_results = geometry_results.resolve()
        if not geometry_results.is_file() or not geometry_results.is_relative_to(root):
            raise ValueError("geometry results must be a file inside data root")
    geometries = (json.loads(geometry_results.read_text(encoding="utf-8"))
                  if geometry_results else {})
    if not isinstance(geometries, dict):
        raise ValueError("Stage 3 geometry results must be keyed by original SHA256")
    geometry_hash = _sha256(geometry_results) if geometry_results else None
    assets: dict[str, Path] = {}
    queue: list[dict] = []
    for sample in load_manifest(manifest):
        original = (sample.image_path if sample.image_path.is_absolute()
                    else root.parent / sample.image_path).resolve()
        if not original.is_file() and not sample.image_path.is_absolute():
            original = (manifest.parent / sample.image_path).resolve()
        if not original.is_file() or not original.is_relative_to(root):
            raise ValueError(f"original image unavailable or outside data root: {sample.id}")
        original_hash = _sha256(original)
        with Image.open(original) as image:
            orientation = image.getexif().get(274, 1)
        asset_id = f"image-{len(queue)}"
        assets[asset_id] = original
        geometry = geometries.get(original_hash)
        reasons = []
        if orientation != 1:
            reasons.append("EXIF orientation is not 1; register a coordinate-preserving derivative first")
        if geometry is None:
            reasons.append("No selected Stage 3 geometry for these exact original bytes")
        elif (geometry.get("original_id") != original_hash
              or geometry.get("status") != "READY"
              or geometry.get("quality_status") != "READY"
              or geometry.get("selection_status") != "USER_CONFIRMED"
              or geometry.get("ownership_confirmed") is not True):
            reasons.append("Stage 3 geometry is not confirmed READY for this original")
        faces = []
        if geometry is not None and not reasons:
            face_records = geometry.get("faces", [])
            count = 3 if sample.target_metadata and sample.target_metadata.format == "TRIPLE" else 1
            if (len(face_records) != count
                    or {face.get("face_index") for face in face_records} != set(range(count))
                    or (count == 3 and geometry.get("physical_face_order_verified") is not True)):
                reasons.append("Face identities/order do not match the source target")
            else:
                for face in sorted(face_records, key=lambda item: item["face_index"]):
                    if not isinstance(face.get("crop_path"), str):
                        reasons.append(f"Face {face['face_index']} has no crop path")
                        break
                    crop = (geometry_results.parent / face["crop_path"]).resolve()
                    if not crop.is_file() or not crop.is_relative_to(root):
                        reasons.append(f"Face {face['face_index']} crop is missing or outside data root")
                        break
                    with Image.open(crop) as image:
                        if image.mode != "RGB" or image.size != (512, 512):
                            reasons.append(f"Face {face['face_index']} is not a canonical RGB crop")
                            break
                    crop_id = f"crop-{len(queue)}-{face['face_index']}"
                    assets[crop_id] = crop
                    faces.append({"index": face["face_index"], "url": f"/asset/{crop_id}"})
        raw_labels = [item.to_dict() for item in sample.raw_annotations]
        labels_hash = hashlib.sha256(json.dumps(
            raw_labels, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()
        queue.append({
            "id": sample.id, "split": sample.split, "original_url": f"/asset/{asset_id}",
            "original_sha256": original_hash, "raw_annotations_sha256": labels_hash,
            "raw": raw_labels, "faces": faces, "reasons": reasons,
            "geometry_path": str(geometry_results) if geometry_results else None,
            "geometry_sha256": geometry_hash,
            "selected_candidate_ids": geometry.get("candidate_ids", []) if geometry else [],
        })
    return queue, assets


PAGE = r'''<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Проверка координат попаданий</title>
<style>
body{font:16px system-ui;margin:20px auto;max-width:1250px;color:#202531}button,select,input{font:inherit;padding:6px;margin:3px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:18px}#viewport{overflow:auto;max-height:75vh}
.photo{position:relative;width:100%}.photo img{display:block;width:100%;height:auto}
.pin{position:absolute;transform:translate(-50%,-50%);border:2px solid rgba(238,38,58,.78);background:transparent;
border-radius:50%;width:23px;height:23px;box-shadow:0 0 2px white,inset 0 0 2px white;pointer-events:none}
.pin.corrected{border-color:rgba(23,175,91,.9)}.pin span{position:absolute;left:18px;top:-18px;background:rgba(20,24,30,.65);
color:white;border-radius:3px;font:bold 12px system-ui;padding:1px 3px}
.faces{display:flex;gap:10px;flex-wrap:wrap}.faces img{width:210px;max-width:100%}.card{border:1px solid #aaa;padding:8px}
.warning{background:#ffe5c6;padding:10px}.ok{background:#d8f4e3;padding:10px}textarea{width:100%;height:90px}
</style>
<h1>Проверка координат попаданий</h1>
<p>Сейчас вы проверяете <b>исходную разметку</b>: центр каждого кольца должен совпадать с реальным попаданием на фото. Это ещё не проверка обнаружения моделью — обученной production-модели пока нет. Красные кольца показывают исходные координаты, зелёные — предложенные вами исправления. Середина кольца прозрачна.</p>
<nav><button id="prev">←</button><select id="samples"></select><button id="next">→</button> <span id="progress"></span></nav>
<div id="status"></div><h2 id="title"></h2><div class="layout"><div><label>Масштаб <input id="zoom" type="range" min="1" max="4" step="0.25" value="1"></label>
<div id="viewport"><div class="photo" id="photo"></div></div>
<h3>Canonical crops (если готовы)</h3><div id="faces" class="faces"></div></div><aside>
<label>Результат <select id="verdict"><option value="">Не проверено</option><option value="ok">Все координаты верны</option>
<option value="fix">Есть ошибки / исправления</option><option value="uncertain">Не уверен</option></select></label>
<p>Для исправления выберите точку и нажмите на её правильный центр на фото:</p><label>Точка <select id="point"></select></label>
<button id="reset">Сбросить исправление</button><div id="coordinates"></div>
<label>Замечания <textarea id="notes" placeholder="Например: точка 2 — чужая мишень"></textarea></label></aside></div>
<p><button id="export">Скачать результаты проверки JSON</button><button id="import">Загрузить результаты JSON</button><input id="file" type="file" accept="application/json" hidden></p>
<p>Исправленные координаты сохраняются как предложения с SHA256 исходного фото. Экспорт не меняет датасет и не является одобрением Stage 4 или тестом качества модели.</p>
<script>
const queue=__QUEUE__, key='impact-coordinate-audit:'+__MANIFEST_SHA__, $=id=>document.getElementById(id);
let state={};try{state=JSON.parse(localStorage.getItem(key)||'{}')}catch(_){}let current=0;
function entry(q){return state[q.id]??={verdict:'',notes:'',corrections:{}}}
function persist(){localStorage.setItem(key,JSON.stringify(state))}
function save(){let s=entry(queue[current]);s.verdict=$('verdict').value;s.notes=$('notes').value;persist();progress()}
function progress(){$('progress').textContent=`${queue.filter(q=>entry(q).verdict).length}/${queue.length} просмотрено`}
function draw(){let q=queue[current],s=entry(q),photo=$('photo');photo.replaceChildren();
let img=new Image();img.src=q.original_url;img.alt='Исходное фото';photo.append(img);
q.raw.forEach((p,i)=>{let point=s.corrections[i]||[p.x_fraction,p.y_fraction],pin=document.createElement('span');
pin.className='pin'+(s.corrections[i]?' corrected':'');pin.style.left=(100*point[0])+'%';pin.style.top=(100*point[1])+'%';
let badge=document.createElement('span');badge.textContent=String(i+1);pin.append(badge);photo.append(pin)});
let index=Number($('point').value),old=q.raw[index],newPoint=s.corrections[index];
$('coordinates').textContent=old?`Исходно: (${old.x_fraction.toFixed(5)}, ${old.y_fraction.toFixed(5)})`+
 (newPoint?` → исправлено: (${newPoint[0].toFixed(5)}, ${newPoint[1].toFixed(5)})`:''):''}
function render(){let q=queue[current],s=entry(q);$('samples').value=String(current);
$('title').textContent=`${current+1}. ${q.id} (${q.split})`;
$('status').className=q.reasons.length?'warning':'ok';$('status').textContent=q.reasons.length?
 'Для следующего этапа пока нет Stage 3 canonical crop. Проверять исходные координаты можно сейчас.':
 'Canonical crops доступны для осмотра. Здесь проверяются только исходные координаты.';
$('point').replaceChildren();q.raw.forEach((_,i)=>$('point').add(new Option(`Точка ${i+1}`,String(i))));
$('verdict').value=s.verdict||'';$('notes').value=s.notes||'';$('faces').replaceChildren();
q.faces.forEach(f=>{let card=document.createElement('div');card.className='card';let label=document.createElement('div');label.textContent='Грань '+f.index;
let image=new Image();image.src=f.url;image.alt='Canonical face '+f.index;card.append(label,image);$('faces').append(card)});
draw();progress()}
function download(name,data){let url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));
let a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
$('samples').replaceChildren();queue.forEach((q,i)=>$('samples').add(new Option(`${i+1}: ${q.id.slice(0,50)}`,String(i))));
$('samples').onchange=()=>{save();current=Number($('samples').value);render()};
$('prev').onclick=()=>{save();current=Math.max(0,current-1);render()};
$('next').onclick=()=>{save();current=Math.min(queue.length-1,current+1);render()};
$('verdict').onchange=save;$('notes').onchange=save;$('point').onchange=draw;
$('zoom').oninput=()=>{$('photo').style.width=(Number($('zoom').value)*100)+'%'};
$('photo').onclick=e=>{let q=queue[current],index=Number($('point').value);if(!q.raw[index])return;
let rect=$('photo').getBoundingClientRect(),x=(e.clientX-rect.left)/rect.width,y=(e.clientY-rect.top)/rect.height;
if(x<0||x>1||y<0||y>1)return;entry(q).corrections[index]=[x,y];$('verdict').value='fix';save();draw()};
$('reset').onclick=()=>{delete entry(queue[current]).corrections[Number($('point').value)];persist();draw()};
$('export').onclick=()=>{save();let results={};for(const q of queue){let s=entry(q);if(!s.verdict&&!s.notes&&!Object.keys(s.corrections).length)continue;
results[q.id]={original_sha256:q.original_sha256,raw_annotations_sha256:q.raw_annotations_sha256,verdict:s.verdict,
notes:s.notes,corrections:Object.entries(s.corrections).map(([index,point])=>({index:Number(index),
old:[q.raw[index].x_fraction,q.raw[index].y_fraction],suggested:point}))}}
download('impact-coordinate-audit.json',{schema_version:1,manifest_sha256:__MANIFEST_SHA__,results})};
$('import').onclick=()=>$('file').click();$('file').onchange=async()=>{try{let d=JSON.parse(await $('file').files[0].text());
if(d.manifest_sha256!==__MANIFEST_SHA__||!d.results||typeof d.results!=='object')throw Error('Другой manifest или неверный файл');
let next={};for(const q of queue){let r=d.results[q.id];if(!r)continue;
if(r.original_sha256!==q.original_sha256||r.raw_annotations_sha256!==q.raw_annotations_sha256)throw Error('Исходное фото или координаты изменились: '+q.id);
let corrections={};for(const c of r.corrections||[]){if(!Number.isInteger(c.index)||c.index<0||c.index>=q.raw.length||
 !Array.isArray(c.suggested)||c.suggested.length!==2||c.suggested.some(v=>!Number.isFinite(v)||v<0||v>1))throw Error('Некорректное исправление: '+q.id);
corrections[c.index]=c.suggested}next[q.id]={verdict:r.verdict||'',notes:r.notes||'',corrections}}
state=next;persist();render()}catch(e){alert(e.message)}$('file').value=''};render();
</script></html>'''


def serve(manifest: Path, geometry_results: Path | None, data_root: Path, port: int = 0,
          open_browser: bool = False) -> None:
    queue, assets = build_queue(manifest, geometry_results, data_root)
    digest = _sha256(manifest)
    page = PAGE.replace("__QUEUE__", json.dumps(queue, ensure_ascii=False).replace("<", "\\u003c"))
    page = page.replace("__MANIFEST_SHA__", json.dumps(digest)).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            if path == "/":
                content, mime = page, "text/html; charset=utf-8"
            elif path.startswith("/asset/") and path[7:] in assets:
                source = assets[path[7:]]
                content = source.read_bytes()
                mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; img-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Review {len(queue)} samples at {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Stage 4 independent impact review desk")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/dataset_manifest.json"))
    parser.add_argument("--geometry-results", type=Path,
                        help="Optional selected Stage 3 geometry for canonical crop previews")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    serve(args.manifest, args.geometry_results, args.data_root, args.port, args.open_browser)


if __name__ == "__main__":
    main()
