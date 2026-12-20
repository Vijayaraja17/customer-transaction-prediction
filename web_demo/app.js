"use strict";
let model, selectedExample=null, batchRows=[];
const $=id=>document.getElementById(id);
const setText=(id,value)=>{$(id).textContent=value;};
function navigate(section){
  document.querySelectorAll(".view").forEach(el=>el.classList.toggle("hidden",el.id!==section));
  document.querySelectorAll(".nav-btn").forEach(el=>el.classList.toggle("active",el.dataset.section===section));
  setText("crumb",document.querySelector('[data-section="'+section+'"]').textContent.trim().replace(/^[^a-zA-Z]+/,""));window.scrollTo(0,0);
}
document.querySelectorAll("[data-go],[data-section]").forEach(el=>el.addEventListener("click",()=>navigate(el.dataset.go||el.dataset.section)));
function predict(values,m){
  if(values.length!==200||values.some(v=>!Number.isFinite(v)||!Number.isFinite(Math.fround(v))))throw Error("Exactly 200 finite numbers are required.");
  const logs=m.prior.map((prior,c)=>{
    let sum=Math.log(prior);
    for(let i=0;i<200;i++){
      const d=Math.fround(values[i])-m.mean[c][i], v=m.variance[c][i];
      sum-=.5*(Math.log(2*Math.PI*v)+d*d/v);
    }
    return sum;
  });
  return 1/(1+Math.exp(logs[0]-logs[1]));
}
function parseValues(raw){
 const trimmed=raw.trim(); if(!trimmed)return [];
 if(trimmed.startsWith("[")){const arr=JSON.parse(trimmed);if(!Array.isArray(arr)||arr.some(x=>typeof x!=="number"))throw Error("JSON must contain only numbers.");return arr;}
 const arr=trimmed.includes(",")?trimmed.split(","):trimmed.split(/\s+/);return arr.map(x=>x.trim()===""?NaN:Number(x));
}
function countFeatures(){try{const v=parseValues($("features").value);setText("feature-count",v.length+" / 200 values");return v;}catch(e){setText("feature-count","Invalid input");return [];}}
$("features").addEventListener("input",()=>{selectedExample=null;setText("example-note","");setText("single-error","");countFeatures();});
function loadExample(i){selectedExample=model.examples[i];$("features").value=selectedExample.values.join(", ");countFeatures();setText("example-note","Synthetic example");setText("single-error","");}
$("low").onclick=()=>loadExample(0);$("high").onclick=()=>loadExample(1);
$("clear").onclick=()=>{$("features").value="";selectedExample=null;countFeatures();setText("example-note","");setText("single-error","");setText("score-value","—");setText("result-label","Awaiting input");setText("result-desc","Enter customer features to get a model prediction.");$("result-ring").style.setProperty("--score","0%");};
$("score").onclick=()=>{try{
 const p=predict(parseValues($("features").value),model);const yes=p>=model.threshold;
 setText("score-value",(100*p).toFixed(2)+"%");$("result-ring").style.setProperty("--score",(100*p)+"%");
 setText("result-label",yes?"Likely to transact (1)":"Unlikely to transact (0)");
 $("result-label").style.color=yes?"#11796d":"#41596f";
 setText("result-desc",yes?"The score meets the validation-selected threshold.":"The score is below the validation-selected threshold.");
 setText("single-error","");
}catch(e){setText("single-error",e.message);}};
function parseCSV(text){
 const rows=[];let row=[],cell="",q=false;
 for(let i=0;i<text.length;i++){
  const c=text[i];
  if(q){if(c==='"'){if(text[i+1]==='"'){cell+='"';i++;}else q=false;}else cell+=c;}
  else if(c==='"'&&cell==="")q=true;
  else if(c===','){row.push(cell);cell="";}
  else if(c==="\n"||c==="\r"){if(c==="\r"&&text[i+1]==="\n")i++;row.push(cell);if(row.some(s=>s.trim()!==""))rows.push(row);row=[];cell="";}
  else cell+=c;
 }
 if(q)throw Error("Unclosed quoted CSV field.");
 row.push(cell);if(row.some(s=>s.trim()!==""))rows.push(row);return rows;
}
function csvCell(val){const s=String(val);return '"'+s.replace(/"/g,'""')+'"';}
function downloadCSV(name,rows){const blob=new Blob([rows.map(r=>r.map(csvCell).join(",")).join("\n")],{type:"text/csv;charset=utf-8"});const u=URL.createObjectURL(blob),a=document.createElement("a");a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
$("sample").onclick=()=>downloadCSV("transactiq-example.csv", [["ID_code",...model.features],...model.examples.map((e,i)=>["example_"+(i+1),...e.values])]);
$("csv").onchange=()=>{$("run-batch").disabled=!model||!$("csv").files.length;setText("batch-error","");$("batch-results").classList.add("hidden");};
$("run-batch").onclick=async()=>{
  const file=$("csv").files[0];if(!file||!model)return;
  $("run-batch").disabled=true;$("batch-results").classList.add("hidden");setText("batch-error","");setText("batch-status","Reading and scoring CSV…");
  try{
    if(file.size>100*1024*1024)throw Error("CSV exceeds the 100 MB limit.");
    await new Promise(r=>setTimeout(r,30));
    const rows=parseCSV(await file.text());const header=rows.shift()?.map(x=>x.trim().replace(/^\uFEFF/,""))||[];
    if(new Set(header).size!==header.length)throw Error("CSV contains duplicate column names.");
    const cols=model.features.map(f=>header.indexOf(f));
    const missing=model.features.filter((f,i)=>cols[i]<0);
    if(missing.length)throw Error("Missing columns: "+missing.slice(0,12).join(", ")+(missing.length>12?" and "+(missing.length-12)+" more":""));
    if(!rows.length||rows.length>50000)throw Error("CSV must contain 1 to 50,000 customer rows.");
    const idcol=header.indexOf("ID_code");batchRows=[];
    for(let i=0;i<rows.length;i++){
      const r=rows[i];if(r.length!==header.length)throw Error("Row "+(i+2)+" has an incorrect number of columns.");
      const vals=cols.map(c=>r[c].trim()===""?NaN:Number(r[c]));
      if(vals.some(v=>!Number.isFinite(v)))throw Error("Row "+(i+2)+" has a missing or invalid numeric feature.");
      const p=predict(vals,model);batchRows.push({id:idcol>=0?r[idcol]:"customer_"+(i+1),p,classification:p>=model.threshold?1:0});
      if(i%1000===0){setText("batch-status","Scoring "+(i+1).toLocaleString()+" / "+rows.length.toLocaleString()+" customers…");await new Promise(r=>setTimeout(r,0));}
    }
    batchRows.sort((a,b)=>b.p-a.p);
    const positive=batchRows.filter(r=>r.classification===1).length;
    $("batch-summary").replaceChildren(...[batchRows.length.toLocaleString()+" scored",positive.toLocaleString()+" likely to transact",(batchRows.length-positive).toLocaleString()+" unlikely"].map(s=>{const span=document.createElement("span");span.textContent=s;return span;}));
    $("batch-table").replaceChildren(...batchRows.slice(0,50).map(r=>{const tr=document.createElement("tr");[r.id,(r.p*100).toFixed(2)+"%",r.classification?"1 · Likely":"0 · Unlikely"].forEach(v=>{const td=document.createElement("td");td.textContent=v;tr.append(td);});return tr;}));
    $("batch-results").classList.remove("hidden");setText("batch-status","Scoring complete. No customer data was uploaded.");
  }catch(e){setText("batch-error",e.message);setText("batch-status","Scoring stopped. Check the CSV and try again.");batchRows=[];}
  finally{$("run-batch").disabled=false;}
};
$("download").onclick=()=>{if(batchRows.length)downloadCSV("transactiq-predictions.csv",[["ID_code","transaction_score","predicted_target"],...batchRows.map(r=>[(/^[=+\-@\t\r]/.test(r.id)?"'":"")+r.id,r.p.toFixed(8),r.classification])]);};
fetch("model.json").then(r=>{if(!r.ok)throw Error("Model unavailable");return r.json();}).then(m=>{model=m;["low","high","score","sample"].forEach(id=>$(id).disabled=false);$("run-batch").disabled=!$("csv").files.length;}).catch(e=>{setText("single-error","Model could not be loaded.");setText("batch-error","Model could not be loaded.");});
