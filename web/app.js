'use strict';
const el=id=>document.getElementById(id);
const fileInput=el('file'), analyze=el('analyze'), drop=el('drop'), status=el('status');
let selected=null, previewUrl=null, report=null, busy=false;
const maxBytes=10*1024*1024;
function message(value,error=false){status.textContent=value;status.className=error?'error':'';}
function select(file){
  if(busy)return;
  report=null;el('results').hidden=true;el('empty').hidden=false;
  if(previewUrl){URL.revokeObjectURL(previewUrl);previewUrl=null;}
  el('preview').hidden=true;el('preview').removeAttribute('src');selected=null;analyze.disabled=true;el('filename').textContent='';
  if(!file)return;
  if(file.size===0||file.size>maxBytes||!['image/jpeg','image/png','image/webp'].includes(file.type)){message('Choose a non-empty JPEG, PNG or WebP under 10 MiB.',true);return;}
  selected=file;previewUrl=URL.createObjectURL(file);
  el('preview').src=previewUrl;el('preview').hidden=false;
  el('filename').textContent=file.name+' • '+(file.size/1024).toFixed(1)+' KiB';analyze.disabled=false;message('');
}
fileInput.addEventListener('change',()=>select(fileInput.files[0]));
drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('active');});
drop.addEventListener('dragleave',()=>drop.classList.remove('active'));
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('active');select(e.dataTransfer.files[0]);});
el('form').addEventListener('submit',async e=>{
  e.preventDefault();if(!selected||busy)return;
  busy=true;analyze.disabled=true;fileInput.disabled=true;report=null;el('results').hidden=true;el('empty').hidden=false;
  message('Analyzing image. The first request may initialize the model…');
  try{
    const payload=new FormData();payload.append('image',selected);
    const response=await fetch('/v1/predict',{method:'POST',body:payload,signal:AbortSignal.timeout(120000)});
    const json=await response.json();
    if(!response.ok)throw Error(json.error||'Analysis failed');
    if(!Number.isFinite(json.score))throw Error('Invalid score in response');
    report=json;el('verdict').textContent=json.is_anomaly?'Statistical outlier':'Within learned distribution';
    el('verdict').className='eyebrow '+(json.is_anomaly?'anomaly':'');
    el('score').textContent=json.score.toFixed(5);el('threshold').textContent=json.threshold;
    el('model').textContent=json.model_version;el('request').textContent=json.request_id;
    el('results').hidden=false;el('empty').hidden=true;message(json.disclaimer);
  }catch(error){message(error.message,true);}
  finally{busy=false;analyze.disabled=!selected;fileInput.disabled=false;}
});
el('download').addEventListener('click',()=>{
  if(!report)return; const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='verity-report.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
