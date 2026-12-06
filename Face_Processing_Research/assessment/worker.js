// Local browser-only scientific computation. No participant score upload.
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v0.29.1/full/pyodide.mjs';
const CDN='https://cdn.jsdelivr.net/pyodide/v0.29.1/full/';
const emit=(type,detail={})=>self.postMessage({type,...detail});
let pyodide=null,initialPromise=null;
async function initialize(){
 emit('progress',{message:'Starting the in-browser Python engine…'});
 pyodide=await loadPyodide({indexURL:CDN});
 emit('progress',{message:'Loading scientific libraries…'});
 await pyodide.loadPackage(['numpy','pandas','scipy']);
 emit('progress',{message:'Loading the PLATEAU_70 posterior export…'});
 pyodide.FS.mkdirTree('/home/pyodide/app');pyodide.FS.mkdirTree('/home/pyodide/data');
 pyodide.FS.writeFile('/home/pyodide/app/__init__.py','');
 const paths=['app/model.py','data/plateau70_draws.csv','data/plateau70_age_basis.csv','data/plateau70_metadata.csv'];
 await Promise.all(paths.map(async p=>{const r=await fetch(new URL('./'+p,import.meta.url),{cache:'no-store'});if(!r.ok)throw Error('Required PLATEAU_70 file missing: '+p);pyodide.FS.writeFile('/home/pyodide/'+p,new Uint8Array(await r.arrayBuffer()));}));
 await pyodide.runPythonAsync(`import sys, json
sys.path.insert(0,'/home/pyodide')
from app import model`);
 const state=pyodide.runPython(`json.dumps({'draws':len(model.DRAWS),'age_scope':model.AGE_SCOPE,'min_age':min(model.SUPPORTED_AGES),'max_age':max(model.SUPPORTED_AGES)})`);
 emit('ready',JSON.parse(state));
}
self.onmessage=async({data})=>{try{if(!initialPromise)initialPromise=initialize();await initialPromise;if(data.type==='estimate'){pyodide.globals.set('json_request',JSON.stringify(data.payload));const result=await pyodide.runPythonAsync(`json.dumps(model.estimate(**json.loads(json_request)), allow_nan=False)`);emit('result',{requestId:data.requestId,result:JSON.parse(result)});}}catch(err){emit('error',{requestId:data.requestId||null,message:String(err?.message||err)});}};
