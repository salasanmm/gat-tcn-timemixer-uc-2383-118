from __future__ import annotations
import json, time
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
import gurobipy as gp
from torch.utils.data import DataLoader
from src import train as trainmod
from src.data.dataset import ScenarioDataset
from src.run_ablation import AblationNet, VARIANTS


def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--models',nargs='*',default=list(VARIANTS)); ap.add_argument('--fallback-time-limit',type=float,default=30.0); args=ap.parse_args()
 original_model=gp.Model
 def limited_model(*a,**kw):
  model=original_model(*a,**kw); model.Params.TimeLimit=args.fallback_time_limit; return model
 gp.Model=limited_model
 root=Path(__file__).resolve().parents[1]; out=root/'runs-ablation'; cfg=yaml.safe_load((root/'configs'/'default.yaml').read_text(encoding='utf-8'))
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); tr=cfg['training']; data=root/'data'/'processed'; labels=root/'outputs'/'gurobi'/'solver_labels.npz'
 train_ds=ScenarioDataset(data,None,0,254,label_path=labels,include_injection_weights=True)
 val_ds=ScenarioDataset(data,None,255,309,fit_stats=train_ds.stats,label_path=labels,include_injection_weights=True)
 test_ds=ScenarioDataset(data,None,310,364,fit_stats=train_ds.stats,label_path=labels,include_injection_weights=True)
 full_ds=ScenarioDataset(data,None,0,364,fit_stats=train_ds.stats,label_path=labels,include_injection_weights=True)
 val_loader=DataLoader(val_ds,batch_size=4,shuffle=False,num_workers=0); test_loader=DataLoader(test_ds,batch_size=1,shuffle=False,num_workers=0)
 edge,attr=trainmod.load_graph(data.parent/'raw'); edge,attr=edge.to(device),attr.to(device)
 pmin=torch.as_tensor(train_ds.gen.pmin.to_numpy(np.float32),device=device); pmax=torch.as_tensor(train_ds.gen.pmax.to_numpy(np.float32),device=device)
 constraints=trainmod.load_dispatch_constraints(data.parent/'raw',train_ds.gen)
 scales={'power':max(float(np.mean(np.abs(train_ds.labels['power_mw']))),1.0),'wind':max(float(np.mean(np.abs(train_ds.labels['wind_used_mw']))),1.0),'solar':max(float(np.mean(np.abs(train_ds.labels['solar_used_mw']))),1.0)}
 constraints['metric_scales']={k:scales[k]/max(float(cfg.get('postprocess_weight_multipliers',{}).get(k,1.0)),1e-6) for k in scales}
 constraints['preserve_renewable_predictions']=cfg.get('preserve_renewable_predictions',False); constraints['dispatch_objective']=cfg.get('dispatch_objective','mae')
 results=[]
 for name in args.models:
  flags=VARIANTS[name]
  print(f'[{name}] calibrate + threshold tune on validation, then common PTDF postprocess on test (fallback cap {args.fallback_time_limit:g}s)',flush=True)
  ckpt_path=out/name/'best.pt'; ckpt=torch.load(ckpt_path,map_location=device,weights_only=False)
  model=AblationNet(3,train_ds.bus_static.shape[1],train_ds.gen_static.shape[1],attr.shape[1],len(train_ds.gen),flags).to(device)
  model.load_state_dict(ckpt['model']); model.eval()
  calibration=trainmod.fit_renewable_calibration(model,val_loader,edge,attr,device,cfg.get('carbon_condition_value',0.0),pmin,pmax)
  calibration['fit_split']='validation_only'
  thresholds, val_acc=trainmod.tune_commitment_thresholds(model,val_loader,edge,attr,device,cfg.get('carbon_condition_value',0.0),pmin,pmax,None)
  od=out/name/'postprocessed'; od.mkdir(parents=True,exist_ok=True); torch.save(ckpt,od/'best.pt')
  start=time.perf_counter()
  metrics,timing=trainmod.evaluate_test_set(model,test_loader,edge,attr,device,cfg.get('carbon_condition_value',0.0),pmin,pmax,root,list(test_ds.days),od,thresholds,constraints,full_ds.labels,calibration)
  elapsed=time.perf_counter()-start; lookup=metrics.set_index('target')
  row={'model':name,'postprocess':'common_dispatch_PTDF','validation_commitment_accuracy':val_acc,'postprocessed_test_loss':np.nan}
  for target,key in [('power_postprocessed_mw','power'),('wind_postprocessed_mw','wind'),('solar_postprocessed_mw','solar')]:
   row[key+'_mae_mw']=float(lookup.loc[target,'mae']); row[key+'_rmse_mw']=float(lookup.loc[target,'rmse'])
  row['commitment_model_accuracy']=float(lookup.loc['commitment_model_01','accuracy']); row['commitment_dispatch_accuracy']=float(lookup.loc['commitment_dispatch_01','accuracy'])
  row['line_overload_slots']=int(pd.read_csv(od/'test_predictions.csv').line_overload_slots_after.sum())
  row['max_line_loading_ratio']=float(pd.read_csv(od/'test_predictions.csv').max_ptdf_line_loading_ratio.max())
  row['end_to_end_total_time_s']=float(timing[0]['end_to_end_total_time_s']); row['end_to_end_average_day_s']=float(timing[0]['end_to_end_average_time_per_day_s']); row['elapsed_wall_s']=elapsed
  results.append(row); pd.DataFrame(results).to_csv(out/'ablation_postprocessed_summary.csv',index=False,encoding='utf-8-sig')
  print(row,flush=True)
 # Main full model row: existing full test already ran the same project postprocessing pipeline.
 full=pd.read_csv(root/'runs'/'test_metrics.csv'); timing=pd.read_csv(root/'runs'/'test_timing.csv'); lookup=full.set_index('target'); nt=timing[timing.method.str.startswith('neural')].iloc[0]
 fr={'model':'gat_tcn_timemixer_full','postprocess':'common_dispatch_PTDF','validation_commitment_accuracy':np.nan,'commitment_model_accuracy':float(lookup.loc['commitment_model_01','accuracy']),'commitment_dispatch_accuracy':float(lookup.loc['commitment_dispatch_01','accuracy']),'line_overload_slots':int(pd.read_csv(root/'runs'/'test_predictions.csv').line_overload_slots_after.sum()),'max_line_loading_ratio':float(pd.read_csv(root/'runs'/'test_predictions.csv').max_ptdf_line_loading_ratio.max()),'end_to_end_total_time_s':float(nt['end_to_end_total_time_s']),'end_to_end_average_day_s':float(nt['end_to_end_average_time_per_day_s'])}
 for target,key in [('power_postprocessed_mw','power'),('wind_postprocessed_mw','wind'),('solar_postprocessed_mw','solar')]: fr[key+'_mae_mw']=float(lookup.loc[target,'mae']); fr[key+'_rmse_mw']=float(lookup.loc[target,'rmse'])
 results.append(fr); pd.DataFrame(results).to_csv(out/'ablation_postprocessed_summary_with_full_model.csv',index=False,encoding='utf-8-sig')
 print('finished; summaries in',out,flush=True)
if __name__=='__main__': main()
