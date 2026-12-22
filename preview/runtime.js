const realFetch=window.fetch.bind(window);
const reply=(data,status=200)=>new Response(JSON.stringify(data),{status,headers:{'Content-Type':'application/json'}});
async function raster(file,max=1024){
 if(!file||file.size>25*1024*1024||!(/\.(png|jpe?g)$/i.test(file.name)))throw Error("The browser preview supports PNG and JPEG only.");
 const bitmap=await createImageBitmap(file);
 const width=bitmap.width,height=bitmap.height;
 if(width*height>25000000){bitmap.close();throw Error("Image exceeds 25 megapixels.");}
 const scale=Math.min(1,max/Math.max(width,height));
 const canvas=document.createElement("canvas");canvas.width=Math.max(1,Math.round(width*scale));canvas.height=Math.max(1,Math.round(height*scale));
 const ctx=canvas.getContext("2d",{willReadFrequently:true});ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);bitmap.close();
 return {canvas,ctx,width,height};
}
function resized(a,w,h){const c=document.createElement("canvas");c.width=w;c.height=h;const ctx=c.getContext("2d");ctx.drawImage(a.canvas,0,0,w,h);return ctx.getImageData(0,0,w,h);}
window.fetch=async function(url,options={}){
 const endpoint=typeof url==="string"?url:"";
 if(endpoint==="/api/health")return reply({status:"ok",ai_dependencies:false,fusion_checkpoint:false,preview:true});
 if(endpoint!=="/api/preview"&&endpoint!=="/api/ask")return realFetch(url,options);
 try{
  const start=performance.now(), body=options.body;
  if(endpoint==="/api/preview"){const a=await raster(body.get("image"),768);return reply({src:a.canvas.toDataURL("image/png"),width:a.width,height:a.height});}
  let task=body.get("task"), query=String(body.get("query")||"");
  if(task==="auto")task=/(?:green (?:cover|excess|pixels)|excess green)/i.test(query)?"green":/pixel (?:difference|change)/i.test(query)?"difference":/brightness|contrast|statistics/i.test(query)?"statistics":/composite/i.test(query)?"composite":"unavailable";
  if(!["statistics","green","difference","composite"].includes(task))return reply({error:"Trained AI specialists are not hosted in this preview. Choose one of the four local measurements."},503);
  const a=await raster(body.get("image1")),w=a.canvas.width,h=a.canvas.height,n=w*h;
  let pixels=a.ctx.getImageData(0,0,w,h),data=pixels.data, sum=0,sum2=0,diff=0,marked=0,rgb=[0,0,0],low=255,high=0;
  const b=["difference","composite"].includes(task)?await raster(body.get("image2")):null;
  const second=b?resized(b,w,h).data:null,light=(r,g,b)=>Math.round(.299*r+.587*g+.114*b);
  let answer="",definition="",metrics={"Source":a.width+" × "+a.height,"Analysis grid":w+" × "+h};
  for(let i=0;i<data.length;i+=4){
   const r=data[i],g=data[i+1],b=data[i+2],l=light(r,g,b);rgb[0]+=r;rgb[1]+=g;rgb[2]+=b;sum+=l;sum2+=l*l;low=Math.min(low,l);high=Math.max(high,l);
   if(task==="statistics")continue;
   if(task==="composite"){const l2=light(second[i],second[i+1],second[i+2]),firstSar=body.get("modality1")==="SAR";data[i]=firstSar?l:l2;data[i+1]=data[i+2]=firstSar?l2:l;continue;}
   let on=false,base=[r,g,b],color=[63,255,166];
   if(task==="green"){on=2*g-r-b>30;}
   else{const d=(Math.abs(r-second[i])+Math.abs(g-second[i+1])+Math.abs(b-second[i+2]))/3;diff+=d;on=d>30;base=[second[i],second[i+1],second[i+2]];color=[255,126,50];}
   if(on)marked++;
   for(let j=0;j<3;j++)data[i+j]=on?Math.round(.686*color[j]+.314*base[j]):base[j];
  }
  if(task==="statistics"){answer="Average brightness is "+(sum/n).toFixed(1)+" on a 0–255 scale. Standard deviation "+Math.sqrt(Math.max(0,sum2/n-(sum/n)**2)).toFixed(1)+".";metrics["Mean RGB"]=rgb.map(v=>(v/n).toFixed(1)).join(" / ");metrics.Darkest=low;metrics.Brightest=high;definition="Computed on the browser-decoded RGB display preview. No reflectance calibration.";}
  else if(task==="composite"){answer="Red shows radar intensity; cyan shows optical brightness.";definition="Browser false-color composite; channels have different scales. Not a land-cover prediction.";}
  else{answer=(100*marked/n).toFixed(2)+"% of preview pixels "+(task==="green"?"show excess green.":"exceed the change threshold.");metrics["Marked pixels"]=marked.toLocaleString()+" / "+n.toLocaleString();if(task==="difference")metrics["Mean difference"]=(diff/n).toFixed(1)+" / 255";definition=task==="green"?"Mint marks 2G − R − B > 30. Color cannot establish vegetation health.":"Orange marks RGB mean absolute difference > 30; resizing does not align scenes.";}
  a.ctx.putImageData(pixels,0,0);
  return reply({answer,metrics,confidence:null,confidence_definition:definition,evidence_image:a.canvas.toDataURL("image/png"),trace:{task_detected:task,model_used:"Browser preview measurement",router_confidence:null,input_images:b?2:1,validation_status:"passed",warnings:["Browser-only display-space measurement; trained inference is not available."],latency_ms:performance.now()-start,timestamp_utc:new Date().toISOString()}});
 }catch(e){return reply({error:e.message||"Unable to read image."},422);}
};
