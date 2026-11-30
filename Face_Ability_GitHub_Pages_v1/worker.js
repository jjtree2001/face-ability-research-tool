// Run the original fitted Bayesian Python inference engine inside the browser.
// No participant scores are uploaded to any server.
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v0.29.1/full/pyodide.mjs';

const PYODIDE_CDN = 'https://cdn.jsdelivr.net/pyodide/v0.29.1/full/';
const emit = (type, detail={}) => self.postMessage({type,...detail});
let pyodide=null;
let initialPromise=null;
const resource = path => new URL(path, import.meta.url);

async function initialize(){
  emit('progress',{message:'Starting the in-browser Python engine…'});
  pyodide=await loadPyodide({indexURL:PYODIDE_CDN});
  emit('progress',{message:'Loading scientific libraries (NumPy, pandas and SciPy)…'});
  await pyodide.loadPackage(['numpy','pandas','scipy']);
  emit('progress',{message:'Loading the fitted model and posterior draws…'});
  const [full,cutoffResponse,modelResponse]=await Promise.all([
    fetch(resource('./data/part2_posterior_all_ages.csv')),
    fetch(resource('./data/part3_bottom_2_5_cutoff_draws.csv')),
    fetch(resource('./app/model.py'))
  ]);
  if(!full.ok)throw Error('The full-age 6–100 posterior export is missing.');
  if(!cutoffResponse.ok)throw Error('The posterior population-cutoff file is missing.');
  if(!modelResponse.ok)throw Error('Unable to load the model code.');
  const [pySource,csvData,cutoffData]=await Promise.all([modelResponse.text(),full.arrayBuffer(),cutoffResponse.arrayBuffer()]);
  pyodide.FS.mkdirTree('/home/pyodide/app');
  pyodide.FS.mkdirTree('/home/pyodide/data');
  pyodide.FS.writeFile('/home/pyodide/app/__init__.py','');
  pyodide.FS.writeFile('/home/pyodide/app/model.py',pySource);
  pyodide.FS.writeFile('/home/pyodide/data/part2_posterior_all_ages.csv',new Uint8Array(csvData));
  pyodide.FS.writeFile('/home/pyodide/data/part3_bottom_2_5_cutoff_draws.csv',new Uint8Array(cutoffData));
  await pyodide.runPythonAsync(`import sys, json
sys.path.insert(0, '/home/pyodide')
from app import model`);
  const state=pyodide.runPython(`json.dumps({'draws':len(model.DRAWS),'age_scope':model.AGE_SCOPE,'min_age':min(model.SUPPORTED_AGES),'max_age':max(model.SUPPORTED_AGES)})`);
  emit('ready',{...JSON.parse(state),full_age_ready:true,pooled_percentile_ready:true});
}

self.onmessage=async ({data})=>{
  try{
    if(data.type==='init'){
      if(!initialPromise)initialPromise=initialize();
      await initialPromise;
    }else if(data.type==='estimate'){
      if(!initialPromise)initialPromise=initialize();
      await initialPromise;
      pyodide.globals.set('json_request', JSON.stringify(data.payload));
      const resultJson=await pyodide.runPythonAsync(`json.dumps(model.estimate(**json.loads(json_request)))`);
      emit('result',{requestId:data.requestId,result:JSON.parse(resultJson)});
    }
  }catch(err){emit('error',{requestId:data.requestId||null,message:String(err?.message||err)});}
};
