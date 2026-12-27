
from __future__ import annotations
import json, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader
from src.data.dataset import ScenarioDataset
from src.train import load_graph, set_seed
from src.models.gat_tcn_timemixer import EdgeGATLayer, WindowTCN, TimeMixer

VARIANTS={
 'gat_only':(True,False,False),
 'tcn_only':(False,True,False),
 'timemixer_only':(False,False,True),
 'gat_tcn':(True,True,False),
 'gat_timemixer':(True,False,True),
 'tcn_timemixer':(False,True,True),
}

class AblationNet(nn.Module):
 def __init__(self,dyn_dim,bus_dim,gen_dim,edge_dim,gen_count,flags,hidden=64,heads=4,dropout=.1):
  super().__init__(); self.use_gat,self.use_tcn,self.use_tm=flags; self.gen_count=gen_count
  self.bus_embed=nn.Linear(dyn_dim*2+bus_dim,hidden)
  self.gat=nn.ModuleList([EdgeGATLayer(hidden,hidden//heads,edge_dim,heads,dropout) for _ in range(2)]) if self.use_gat else nn.ModuleList()
  self.tcn=WindowTCN(hidden,hidden,24,dropout) if self.use_tcn else None
  self.tm=TimeMixer(hidden,(1,2,4)) if self.use_tm else None
  self.gen_embed=nn.Linear(gen_dim,hidden); self.fuse=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.LayerNorm(hidden))
  self.status_head=nn.Linear(hidden*2,1); self.power_head=nn.Linear(hidden*2,1); self.ren_head=nn.Sequential(nn.Linear(hidden,hidden//2),nn.GELU(),nn.Linear(hidden//2,2))
 def forward(self,dynamic,bus_static,gen_static,gen_idx,edge_index,edge_attr,pmin=None,pmax=None,
             carbon_condition=None,gen_pmin=None,gen_pmax=None):
  if gen_pmin is not None: pmin=gen_pmin
  if gen_pmax is not None: pmax=gen_pmax
  if bus_static.dim()==3: bus_static=bus_static[0]
  if gen_static.dim()==3: gen_static=gen_static[0]
  if gen_idx.dim()==2: gen_idx=gen_idx[0]
  b,t,_=dynamic.shape; n=bus_static.shape[0]; inj=bus_static[:,-3:].clamp_min(0.0)
  gb=dynamic[:,:,None,:].expand(-1,-1,n,-1); local=gb*inj[None,None]
  s=bus_static[None,None].expand(b,t,-1,-1)
  x=torch.cat([gb,local,s],-1); h=self.bus_embed(x).reshape(b*t,n,-1)
  for layer in self.gat: h=layer(h,edge_index,edge_attr)
  h=h.view(b,t,n,-1).permute(0,2,1,3)
  h=h[:,gen_idx]
  branches=[]
  if self.tcn is not None: branches.append(self.tcn(h))
  if self.tm is not None: branches.append(self.tm(h))
  if branches: h=sum(branches)/len(branches)
  gen_h=h
  gs=self.gen_embed(gen_static)[None,:,None].expand(b,-1,t,-1)
  z=self.fuse(gen_h)+gs
  status=self.status_head(torch.cat([self.fuse(gen_h),gs],-1)).squeeze(-1)
  p_on=pmin[None,:,None]+torch.sigmoid(self.power_head(torch.cat([self.fuse(gen_h),gs],-1)).squeeze(-1))*(pmax[None,:,None]-pmin[None,:,None])
  power_prob=torch.sigmoid(status); power=power_prob*p_on
  ren=torch.sigmoid(self.ren_head(h.mean(1)))
  return {'status_logit':status,'power_norm':power/pmax[None,:,None].clamp_min(1e-6),
          'power_mw':power,'power_if_on_mw':p_on,'renewable_ratio':ren}

def loss_fn(out,batch,device,pmin,pmax):
 status=nn.functional.binary_cross_entropy_with_logits(out['status_logit'],batch['status'].to(device))
 pt=batch['power_mw'].to(device)/pmax[None,:,None].clamp_min(1)
 power=nn.functional.huber_loss(out['power_norm'],pt)
 tr=torch.stack([batch['wind_used_mw'],batch['solar_used_mw']],-1).to(device); av=batch['dynamic_raw'].to(device)[:,:,1:3]; rp=av*out['renewable_ratio']
 ws=tr[:,:,0].abs().mean().clamp_min(1); ss=tr[:,:,1].abs().mean().clamp_min(1)
 wind=nn.functional.huber_loss(rp[:,:,0]/ws,tr[:,:,0]/ws); solar=nn.functional.huber_loss(rp[:,:,1]/ss,tr[:,:,1]/ss)
 load=batch['dynamic_raw'].to(device)[:,:,0]; bal=((out['power_mw'].sum(1)+rp.sum(-1)-load).abs()/load.abs().mean().clamp_min(1)).mean()
 total=status+power+2*wind+solar+bal
 return total, {'status':status,'power':power,'wind':wind,'solar':solar,'balance':bal}

def metrics(model,loader,device,pmin,pmax,edge,attr):
 model.eval(); Ps=[]; Pt=[]; Ws=[]; Wt=[]; Ss=[]; St=[]; Us=[]; Ut=[]; loss_sum=0; count=0
 with torch.no_grad():
  for batch in loader:
   out=model(batch['dynamic'].to(device),batch['bus_static'].to(device),batch['gen_static'].to(device),batch['gen_bus_index'][0].to(device),edge,attr,pmin,pmax)
   lo,_=loss_fn(out,batch,device,pmin,pmax); loss_sum+=float(lo)*batch['dynamic'].shape[0]; count+=batch['dynamic'].shape[0]
   prob=torch.sigmoid(out['status_logit']); u=(prob>=.5).float(); p=torch.where(u>0,pmin[None,:,None]+out['power_norm']*(pmax[None,:,None]-pmin[None,:,None]),torch.zeros_like(out['power_norm']))
   av=batch['dynamic_raw'].to(device)[:,:,1:3]; rr=av*out['renewable_ratio']
   Ps.append(p.cpu().numpy()); Pt.append(batch['power_mw'].numpy()); Ws.append(rr[:,:,0].cpu().numpy()); Wt.append(batch['wind_used_mw'].numpy()); Ss.append(rr[:,:,1].cpu().numpy()); St.append(batch['solar_used_mw'].numpy()); Us.append(u.cpu().numpy()); Ut.append(batch['status'].numpy())
 p,pt,w,wt,s,st,u,ut=map(np.concatenate,[Ps,Pt,Ws,Wt,Ss,St,Us,Ut])
 def mr(a,b):
  e=a-b; return float(np.abs(e).mean()),float(np.sqrt((e*e).mean()))
 out={};
 for key,a,b in [('power',p,pt),('wind',w,wt),('solar',s,st)]: out[key+'_mae_mw'],out[key+'_rmse_mw']=mr(a,b)
 out['commitment_accuracy']=float((u==ut).mean()); out['test_loss']=float(loss_sum/max(count,1))
 out['wind_consumption_rate_percent']=float(w.sum()/np.maximum(Wt and np.concatenate(Wt),1).sum()*100) if False else float(w.sum()/np.maximum(np.concatenate([x for x in Wt]),1e-9).sum()*100)
 out['wind_true_rate_percent']=float(wt.sum()/np.maximum(np.concatenate([x for x in [batch['wind_used_mw'].numpy() for batch in []]]),1).sum()*100) if False else np.nan
 return out

def run_variant(name,flags,root,out,device,epochs=20):
 set_seed(42); data=root/'data'/'processed'; lp=root/'outputs'/'gurobi'/'solver_labels.npz'; tr=ScenarioDataset(data,None,0,254,label_path=lp,include_injection_weights=True); va=ScenarioDataset(data,None,255,309,fit_stats=tr.stats,label_path=lp,include_injection_weights=True); te=ScenarioDataset(data,None,310,364,fit_stats=tr.stats,label_path=lp,include_injection_weights=True)
 edge,attr=load_graph(data.parent/'raw'); edge,attr=edge.to(device),attr.to(device); pmin=torch.as_tensor(tr.gen.pmin.to_numpy(np.float32),device=device); pmax=torch.as_tensor(tr.gen.pmax.to_numpy(np.float32),device=device)
 model=AblationNet(3,tr.bus_static.shape[1],tr.gen_static.shape[1],attr.shape[1],len(tr.gen),flags).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5); tl=DataLoader(tr,batch_size=4,shuffle=True); vl=DataLoader(va,batch_size=4); tel=DataLoader(te,batch_size=1)
 od=out/name; od.mkdir(parents=True,exist_ok=True); best=1e9; wait=0; hist=[]
 for ep in range(1,epochs+1):
  model.train(); tsum=0; n=0; st=time.perf_counter()
  for batch in tl:
   lo,parts=loss_fn(model(batch['dynamic'].to(device),batch['bus_static'].to(device),batch['gen_static'].to(device),batch['gen_bus_index'][0].to(device),edge,attr,pmin,pmax),batch,device,pmin,pmax); opt.zero_grad(); lo.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); tsum+=float(lo)*batch['dynamic'].shape[0]; n+=batch['dynamic'].shape[0]
  model.eval(); vs=0; vn=0
  with torch.no_grad():
   for batch in vl:
    lo,_=loss_fn(model(batch['dynamic'].to(device),batch['bus_static'].to(device),batch['gen_static'].to(device),batch['gen_bus_index'][0].to(device),edge,attr,pmin,pmax),batch,device,pmin,pmax); vs+=float(lo)*batch['dynamic'].shape[0]; vn+=batch['dynamic'].shape[0]
  row={'epoch':ep,'train_loss':tsum/max(n,1),'val_loss':vs/max(vn,1),'epoch_time_s':time.perf_counter()-st}; hist.append(row); print(name,row,flush=True)
  if row['val_loss']<best: best=row['val_loss']; wait=0; torch.save({'model':model.state_dict(),'best_epoch':ep},od/'best.pt')
  else: wait+=1
  if wait>=8: break
 pd.DataFrame(hist).to_csv(od/'loss_history.csv',index=False,encoding='utf-8-sig'); model.load_state_dict(torch.load(od/'best.pt',map_location=device,weights_only=False)['model']); res=metrics(model,tel,device,pmin,pmax,edge,attr); res.update({'model':name,'best_epoch':int(pd.DataFrame(hist).loc[pd.DataFrame(hist).val_loss.idxmin(),'epoch']),'train_loss_at_best':float(pd.DataFrame(hist).loc[pd.DataFrame(hist).val_loss.idxmin(),'train_loss']),'val_loss_at_best':float(best)}); (od/'metrics.json').write_text(json.dumps(res,indent=2),encoding='utf-8'); return res

def main():
 root=Path(__file__).resolve().parents[1]; out=root/'runs-ablation'; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows=[]
 for name,flags in VARIANTS.items(): rows.append(run_variant(name,flags,root,out,device,epochs=20)); pd.DataFrame(rows).to_csv(out/'ablation_summary.csv',index=False,encoding='utf-8-sig')
 # add existing full model row from original runs
 tm=pd.read_csv(root/'runs'/'test_metrics.csv');
 def val(t,c): return float(tm.loc[tm.target==t,c].iloc[0])
 full={'model':'gat_tcn_timemixer_full','power_mae_mw':val('power_postprocessed_mw','mae'),'power_rmse_mw':val('power_postprocessed_mw','rmse'),'wind_mae_mw':val('wind_postprocessed_mw','mae'),'wind_rmse_mw':val('wind_postprocessed_mw','rmse'),'solar_mae_mw':val('solar_postprocessed_mw','mae'),'solar_rmse_mw':val('solar_postprocessed_mw','rmse'),'commitment_accuracy':val('commitment_dispatch_01','accuracy'),'test_loss':np.nan,'best_epoch':np.nan,'train_loss_at_best':np.nan,'val_loss_at_best':np.nan}
 allrows=pd.concat([pd.DataFrame(rows),pd.DataFrame([full])],ignore_index=True); allrows.to_csv(out/'ablation_summary_with_full_model.csv',index=False,encoding='utf-8-sig'); (out/'README.md').write_text('# 2383 消融实验\n六个消融模型使用相同数据划分、batch size=4和2383损失函数；完整模型行引用原runs测试结果。\n',encoding='utf-8')
if __name__=='__main__': main()
