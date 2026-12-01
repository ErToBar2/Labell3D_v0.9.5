"""Optional local HTML review of numeric images, vectors, masks and shared splits."""
from pathlib import Path
import argparse,http.server,functools,sys,webbrowser
from . import ROOT

# Sampling and execution defaults.
VIEWER_PARAM_MAIN_PORT = 8085



class ViewerHandler(http.server.SimpleHTTPRequestHandler):
    # Keep browser transfers open through the complete Content-Length body.
    # HTTP/1.0 connection closure can truncate large manifests on Windows.
    protocol_version='HTTP/1.1'

HTML='''<!doctype html><html><meta charset="utf-8"><title>Dataset viewer</title>
<style>body{font:15px system-ui;margin:24px;background:#18212b;color:#edf3f8}select,button,input{font:inherit;padding:7px;margin:3px}a{color:#9bd4ff}header{position:sticky;top:0;background:#18212b;padding:8px 0}#pair{display:flex;gap:16px}figure{width:50%;margin:0}canvas,img{width:100%;height:auto}pre{white-space:pre-wrap}#status{color:#ffcd7b}</style>
<h1>Dataset viewer</h1><header><select id="dataset"><option>A</option><option>B</option><option selected>C</option></select>
<select id="split"><option>train</option><option>valid</option><option>test</option></select>
<select id="bridge"><option value="">All bridges</option></select>
<button id="prev">Previous</button><input id="position" type="number" min="1" value="1" style="width:90px"><button id="next">Next</button>
<select id="mode"><option value="vectors">Polygon outlines</option><option value="mask">Semantic mask</option><option value="rgb">RGB only</option></select>
<span id="status"></span></header><h2 id="title"></h2><p id="sharing"></p>
<div id="pair"><figure><figcaption>Native RGB crop</figcaption><img id="rgb"></figure><figure><figcaption>Green: damage; orange: ignored</figcaption><canvas id="canvas"></canvas></figure></div>
<pre id="details"></pre><script>
const $=id=>document.getElementById(id),cache={},variants={A:'A_OriginalOnly',B:'B_ProjectedAll',C:'C_QualityFilter'};
let rows=[],index=0,version=0;
async function manifest(v){if(!cache[v]){const r=await fetch('Meta/'+variants[v]+'/manifest.json');if(!r.ok)throw Error('Missing manifest '+v);cache[v]=await r.json()}return cache[v]}
async function load(){try{const requested=$('dataset').value,role=$('split').value,m=await manifest(requested),owner=role==='valid'&&m.shared_validation?m.shared_validation.dataset:requested,source=await manifest(owner);
$('sharing').textContent=owner!==requested?'Validation is shared from dataset '+owner+'.':'';
const bridge=$('bridge').value;rows=source.tiles.filter(r=>r.role===role&&(!bridge||r.bridge===bridge)).sort((a,b)=>Number(a.numeric_id)-Number(b.numeric_id));index=0;show(0)}catch(e){$('status').textContent=e.message}}
function image(url){return new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(Error('Cannot load '+url));im.src=url})}
async function show(i){const token=++version;if(!rows.length){$('status').textContent='No crops in this selection';$('rgb').removeAttribute('src');$('canvas').width=0;return}
index=(i+rows.length)%rows.length;const row=rows[index];$('position').value=index+1;$('status').textContent=(index+1)+' / '+rows.length;
$('title').textContent=row.numeric_id+' · '+row.bridge;$('details').textContent=JSON.stringify(row,null,2);$('rgb').src=row.files.images;
try{const im=await image(row.files.images);if(token!==version)return;const c=$('canvas');c.width=im.naturalWidth;c.height=im.naturalHeight;const ctx=c.getContext('2d');ctx.drawImage(im,0,0);
if($('mode').value==='mask'){const mask=await image(row.files.masks);if(token!==version)return;const off=document.createElement('canvas');off.width=c.width;off.height=c.height;const ox=off.getContext('2d');ox.drawImage(mask,0,0);const pixels=ox.getImageData(0,0,c.width,c.height);for(let j=0;j<pixels.data.length;j+=4){const v=pixels.data[j];pixels.data[j]=v===255?255:0;pixels.data[j+1]=v===255?155:240;pixels.data[j+2]=v===255?0:90;pixels.data[j+3]=v===0?0:190}ox.putImageData(pixels,0,0);ctx.drawImage(off,0,0)}
else if($('mode').value==='vectors'){const response=await fetch(row.files.labels),text=await response.text();if(!response.ok)throw Error('Cannot load labels');if(token!==version)return;for(const line of text.trim().split(/\\r?\\n/)){if(!line)continue;const f=line.trim().split(/\\s+/).map(Number);ctx.strokeStyle=f[0]===255?'#ff9b00':'#00f05a';ctx.lineWidth=2;ctx.beginPath();for(let j=1;j<f.length;j+=2){const x=f[j]*c.width,y=f[j+1]*c.height;if(j===1)ctx.moveTo(x,y);else ctx.lineTo(x,y)}ctx.closePath();ctx.stroke()}}
}catch(e){$('status').textContent=e.message}}
$('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);$('position').onchange=()=>show(Number($('position').value)-1);$('mode').onchange=()=>show(index);
for(const id of ['dataset','split','bridge'])$(id).onchange=load;
document.onkeydown=e=>{if(e.target.tagName==='INPUT')return;if(e.key==='ArrowRight')show(index+1);if(e.key==='ArrowLeft')show(index-1)};
(async()=>{if(location.protocol==='file:'){$('status').textContent='Start View Dataset.ps1 to enable the local viewer';return}const m=await manifest('C');for(const b of [...new Set(m.tiles.map(r=>r.bridge))].sort())$('bridge').add(new Option(b,b));await load()})();
</script></html>'''


def create_viewer(output):
    output=Path(output);(output/'viewer.html').write_text(HTML,encoding='utf-8')
    quote=lambda p:str(p).replace("'","''")
    (output/'View Dataset.ps1').write_text("$env:PYTHONPATH='"+quote(ROOT/'code')+"'\n& '"+quote(sys.executable)+"' -m final_datasets.viewer --root $PSScriptRoot --open\n",encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--port',type=int,default=VIEWER_PARAM_MAIN_PORT);parser.add_argument('--open',action='store_true')
    args=parser.parse_args();root=args.root.resolve()
    if not (root/'viewer.html').exists():create_viewer(root)
    handler=functools.partial(ViewerHandler,directory=str(root))
    with http.server.ThreadingHTTPServer(('127.0.0.1',args.port),handler) as server:
        url=f'http://127.0.0.1:{args.port}/viewer.html';print(url,flush=True)
        if args.open:webbrowser.open(url)
        server.serve_forever()


if __name__=='__main__':main()
