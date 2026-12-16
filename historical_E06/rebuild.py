#!/usr/bin/env python3
"""Rebuild paper tables and figures from immutable E02-E05 archives; no image data required."""
from pathlib import Path
import hashlib, json, tarfile, tempfile, itertools, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
T=R/'tables'; F=R/'figures'; T.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
M=['FAMeLeS','Otsu','SALMA']; MAIN='salma benchmark dataset / main dataset'; S=['raw','lcc','filled','px075','px15','px3','relative005']; SL=['Raw','LCC','Fill','0.75','1.5','3','Relative']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','figure.dpi':140,'axes.labelsize':9,'legend.fontsize':8})
styles=['o-','s--','^-.' ]; colors=['#0072B2','#D55E00','#009E73']
H=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def save(d,n):
    pd.DataFrame(d).to_csv(T/(n+'.csv'),index=False,float_format='%.12g'); return pd.DataFrame(d)
def fig(f,n):
    f.tight_layout(); f.savefig(F/(n+'.svg'),bbox_inches='tight'); f.savefig(F/(n+'.png'),dpi=600,bbox_inches='tight'); plt.close(f)
def med(x):return float(x.median())
def bar(ax,labels,a,b,la='Raw',lb='Processed',ylabel='Percent'):
    x=np.arange(len(labels));ax.bar(x-.18,a,.36,label=la,color='#AAB4C0',edgecolor='#444444',linewidth=.4);ax.bar(x+.18,b,.36,label=lb,color='#0072B2',edgecolor='#444444',linewidth=.4);ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend(frameon=False)
with tempfile.TemporaryDirectory() as tmp:
    P=Path(tmp)
    for f in sorted((R/'frozen').glob('*_results.tar.gz')):
        with tarfile.open(f) as z:
            for m in z.getmembers():
                if m.isfile() and m.name.endswith(('.csv','.json')):
                    dest=(P/m.name).resolve(); assert dest.is_relative_to(P.resolve());dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.extractfile(m).read())
    E2=P/'CS_V2_E02A_R_Lite';E3=P/'MQ_E03_R_Lite';E4=P/'MQ_E04_Lite';E5=P/'MQ_E05_Lite';SC=P/'MQ_E05_Scan_Audit'
    rd=lambda d,n:pd.read_csv(d/(n+'.csv'))
    js=lambda d:json.loads((d/'summary.json').read_text())
    j2,j3,j4,j5=map(js,[E2,E3,E4,E5]); assert H(E2/'metrics.csv')==j3['baseline_sha256']==j5['baseline_sha256'];assert H(E3/'stage_metrics.csv')==j5['e03_stage_sha256'];assert j3['salma_sha256']==j5['salma_sha256']==rd(E2,'sources').sha256.iloc[0];assert j4['sha256']==js(P/'MQ_EFD_R_Audit')['sha256']
    a=rd(E2,'metrics');m=rd(E3,'mechanism_pairs');s=rd(E3,'stage_metrics');e=rd(E4,'mechanism_pairs');es=rd(E4,'stage_metrics');c=rd(E5,'controlled_topology');r=rd(E5,'resolution_sensitivity');b=rd(E5,'rank_label_bootstrap');rank=rd(E5,'rank_fixed_pairs_px3');st=rd(E3,'rank_stability');scan=rd(SC,'scan_candidate_links');frame=rd(E4,'frame_audit')
    assert set(e.method)=={'EFD_auto_Otsu'};e["method"]="Otsu"  # EFD published auto Otsu; normalize display label only
    assert len(a)==28742 and m.key.nunique()==3365 and len(m)==10095 and not m.duplicated(['key','method']).any();assert set(m.method)==set(M) and (m.groupby('key').size()==3).all();assert len(s)==len(m)*7 and not s.duplicated(['key','method','stage']).any();assert len(e)==762 and len(es)==762*7 and not es.duplicated(['key','stage']).any();assert len(c)==372 and (c.components==1).all() and (c.hole_area==0).all();assert (c.groupby(['key','target_iou']).actual_iou.nunique()==1).all();assert (c.groupby(['key','target_iou']).deleted.nunique()==1).all();assert (c.groupby(['key','target_iou']).size()==3).all()
    j=s[s.stage=='raw'].merge(a,on=['key','method'],validate='one_to_one',suffixes=('_stage','_e02'));assert len(j)==10095
    checks=[]
    for c0,c1 in [('original_iou','iou'),('ref_p_crofton','ref_perim_crofton'),('pred_p_crofton','pred_perim_crofton'),('ref_p_cv','ref_perim_cv'),('pred_p_cv','pred_perim_cv'),('ref_area_stage','ref_area_e02'),('pred_area_stage','pred_area_e02'),('ref_c_crofton','ref_circ_crofton'),('pred_c_crofton','pred_circ_crofton'),('ref_c_cv','ref_circ_cv'),('pred_c_cv','pred_circ_cv')]:
        v=float((j[c0]-j[c1]).abs().max());assert v<1e-8;checks.append(dict(e03_field=c0,e02_field=c1,matched_rows=len(j),max_abs_difference=v))
    save(checks,'S16_baseline_replay')
    closure=max(m.filter(regex='_closure$').abs().max().max(),e.filter(regex='_closure$').abs().max().max());assert closure<1e-12
    counts=[]
    for group,g in m.groupby('group'):counts.append(dict(dataset='SALMA',group=group,leaves=g.key.nunique(),pairs=len(g),source='E03/mechanism_pairs.csv'))
    for group,g in e.groupby('group'):counts.append(dict(dataset='LeafContourEFD',group=group,leaves=g.key.nunique(),pairs=len(g),source='E04/mechanism_pairs.csv'))
    save(counts,'T1_cohorts');save([dict(file=str(f.relative_to(P)),sha256=H(f),bytes=f.stat().st_size) for f in sorted(P.rglob('*')) if f.is_file()],'S1_result_file_hashes')
    # All Fig2 values on same frozen E03 MAIN sample pool, method-specific threshold.
    base=a.merge(m[['key','method']],on=['key','method'],validate='one_to_one')
    high=base[(base.group==MAIN)&(base.iou>=.98)]; rows=[]
    for method,g in high.groupby('method'):
        for t in ['area','perim_crofton','perim_cv','circ_crofton','circ_cv','solidity']:
            v=g['rel_'+t].abs()*100;rows.append(dict(method=method,trait=t,n=len(g),median_abs_pct=med(v),q25_pct=v.quantile(.25),q75_pct=v.quantile(.75),n_gt10=int((v>10).sum()),fraction_gt10=(v>10).mean()))
    t2=save(rows,'T2_high_iou_traits');f,ax=plt.subplots(figsize=(7.1,3.3)); traits=['area','perim_crofton','circ_crofton','solidity'];x=np.arange(4)
    for i,method in enumerate(M):
        q=t2[t2.method==method].set_index('trait').loc[traits];ax.bar(x+(i-1)*.24,q.median_abs_pct,.23,label=f'{method} (n={q.n.iloc[0]})',color=colors[i],hatch=['','//','..'][i],edgecolor='white')
    ax.set_xticks(x,['Area','Perimeter','Circularity','Solidity']);ax.set_ylabel('Median absolute relative gap (%)');ax.legend(frameon=False);fig(f,'Fig2_trait_discrepancies')
    # mechanism and matched comparison at equal IoU threshold, raw denominator always.
    rows=[];dr=[]
    for dataset,d,ss in [('SALMA',m[m.group==MAIN],s[s.group==MAIN]),('EFD',e,es)]:
        for method,g in d.groupby('method'):
            for threshold in [.95,.98]:
                gg=g[g.iou>=threshold]
                for est in ['crofton','cv']:
                    for scale in ['px075','px15','px3','relative005']:
                        k=scale+'_'+est+'_';v=gg[k+'raw_gap'];w=gg[k+'residual'];ok=v.notna()&w.notna();v=v[ok];w=w[ok];rows.append(dict(dataset=dataset,method=method,min_iou=threshold,estimator=est,scale=scale,n=len(v),raw_abs_pct=med(v.abs())*100,residual_abs_pct=med(w.abs())*100,raw_signed_pct=med(v)*100,positive_fraction=(v>0).mean(),reduced_fraction=(w.abs()<v.abs()).mean(),raw_risk_gt10=int((v.abs()>.1).sum()),processed_risk_gt10=int((w.abs()>.1).sum()),**{t+'_median_pct':med(gg.loc[ok,k+t])*100 for t in ['component','hole','scale','residual']}))
                for group,z in ss[(ss.original_iou>=threshold)&(ss.method==method) if 'method' in ss else (ss.original_iou>=threshold)].groupby('group'):
                    raw=z[z.stage=='raw'].set_index('key');
                    for stage in S[1:]:
                        q=z[z.stage==stage].set_index('key').reindex(raw.index)
                        for est in ['crofton','cv']:
                            rp=q['ref_p_'+est]/raw['ref_p_'+est]-1; pp=q['pred_p_'+est]/raw['pred_p_'+est]-1;rc=q['ref_c_'+est]/raw['ref_c_'+est]-1;dr.append(dict(dataset=dataset,method=method,group=group,min_iou=threshold,stage=stage,estimator=est,n=len(q),ref_abs_p_pct=med(rp.abs())*100,pred_signed_p_pct=med(pp)*100,ref_abs_c_pct=med(rc.abs())*100,ref_self_iou=med(q.ref_self_iou)))
    t3=save(rows,'T3_mechanism');td=save(dr,'S2_reference_drift');q=t3.query('dataset=="SALMA" and min_iou==0.98 and estimator=="crofton"');f,axs=plt.subplots(1,2,figsize=(7.2,3.1));q3=q[q.scale=='px3'].set_index('method').loc[M];bar(axs[0],M,q3.raw_abs_pct,q3.residual_abs_pct,ylabel='Median absolute gap (%)');axs[0].set_title('(a) Raw and 3-px protocol');
    for i,method in enumerate(M):
        z=q[q.method==method].set_index('scale');axs[1].plot(range(4),[z.raw_abs_pct.iloc[0],*z.loc[['px075','px15','px3'],'residual_abs_pct']],styles[i],color=colors[i],label=method)
    axs[1].set_xticks(range(4),['Raw','0.75','1.5','3']);axs[1].set_xlabel('Gaussian sigma (px); after LCC and fill');axs[1].set_ylabel('Median absolute gap (%)');axs[1].set_title('(b) Scale sensitivity');axs[1].legend(frameon=False);fig(f,'Fig3_mechanism')
    # Controlled geometry and resolution
    ctl=save(c.groupby(['construction','target_iou']).agg(n=('key','size'),median_signed=('rel_p_crofton','median'),median_abs=('rel_p_crofton',lambda x:x.abs().median())).reset_index(),'S3_controlled');rr=save(r.groupby(['method','grid_factor','mode','estimator']).agg(n_valid=('relative_gap','count'),median_abs_gap=('relative_gap',lambda x:x.abs().median()),median_ref_abs_drift=('reference_drift_native',lambda x:x.abs().median()),n_empty=('pred_empty','sum')).reset_index(),'S4_resolution');f,axs=plt.subplots(1,2,figsize=(7.2,3.3)); cons=sorted(ctl.construction.unique());x=np.arange(3)
    for i,th in enumerate([.95,.98]):axs[0].bar(x+(i-.5)*.34,ctl[ctl.target_iou==th].set_index('construction').loc[cons,'median_signed']*100,.32,label=f'IoU ~ {th}',color=colors[i]);
    axs[0].set_xticks(x,[v.replace('_','\n') for v in cons],fontsize=7);axs[0].axhline(0,color='k',lw=.6);axs[0].set_ylabel('Median signed perimeter change (%)');axs[0].legend(frameon=False);axs[0].set_title('(a) Topology-preserving controls')
    for i,method in enumerate(M):
        z=rr.query('method==@method and estimator=="crofton" and mode=="raw"');axs[1].plot(z.grid_factor,z.median_abs_gap*100,styles[i],color=colors[i],label=method)
    axs[1].set_xticks([1,2,4]);axs[1].set_xlabel('Grid reduction factor');axs[1].set_ylabel('Median absolute relative gap (%)');axs[1].set_title('(b) Native vs reduced grids');axs[1].legend(frameon=False);fig(f,'Fig4_controlled_resolution')
    # Cross dataset same threshold; Otsu only, sample-specific cohorts not matched.
    q=t3.query('method=="Otsu" and min_iou==0.98 and estimator=="crofton" and scale=="px3"').set_index('dataset').loc[['SALMA','EFD']];save(q.reset_index(),'T4_external_comparison');f,axs=plt.subplots(1,2,figsize=(7.2,3.1));bar(axs[0],['SALMA\n(n=52)','EFD\n(n=739)'],q.raw_abs_pct,q.residual_abs_pct,ylabel='Median absolute gap (%)');axs[0].set_title('(a) Otsu: matched threshold, not matched leaves')
    qq=td.query('min_iou==0.98 and stage=="px3" and estimator=="crofton" and method=="Otsu"');axs[1].bar(['SALMA','EFD\nQuercus','EFD\nTriadica'],[qq[qq.dataset=='SALMA'].ref_abs_p_pct.iloc[0],qq[qq.group=='quercus'].ref_abs_p_pct.iloc[0],qq[qq.group=='triadica_sebifera'].ref_abs_p_pct.iloc[0]],color=['#AAB4C0','#0072B2','#D55E00']);axs[1].set_ylabel('Reference perimeter drift (%)');axs[1].set_title('(b) Reference itself changes');fig(f,'Fig5_external_negative')
    # fixed rank & conditional bootstrap
    q=rank.query('trait=="c_crofton"');rnk=q.groupby('method').agg(n_pairs=('raw_reversal','size'),raw=('raw_reversal','sum'),processed=('processed_reversal','sum'),ref=('reference_reversal','sum')).reset_index();bb=b.query('trait=="c_crofton" and stage=="px3" and reference_gap==0.05 and metric=="reversal_reduction"');rnk=rnk.merge(bb[['method','n_species','estimate','conditional_label_bootstrap_p025','conditional_label_bootstrap_p975','reps_valid']],on='method');assert (rnk.n_pairs==1372).all();assert np.allclose((rnk.raw-rnk.processed)/rnk.n_pairs,rnk.estimate);save(rnk,'T5_fixed_rank');f,axs=plt.subplots(1,2,figsize=(7.2,3.2));z=rnk.set_index('method').loc[M];bar(axs[0],M,z.raw/z.n_pairs*100,z.processed/z.n_pairs*100,ylabel='Reversal rate (%)');axs[0].set_title('(a) Fixed raw-reference pairs');y=np.arange(3);val=z.estimate*100;axs[1].errorbar(val,y,xerr=[val-z.conditional_label_bootstrap_p025*100,z.conditional_label_bootstrap_p975*100-val],fmt='o',color='#0072B2',capsize=3);axs[1].set_yticks(y,M);axs[1].axvline(0,color='k',lw=.6);axs[1].set_xlabel('Reduction (percentage points)');axs[1].set_title('(b) Conditional label resampling');fig(f,'Fig6_rank_stability')
    # Independently regenerate Crofton primary rank estimand and interval from E03 leaf-stage values.
    rng=np.random.default_rng(20261213); rp=[]
    d=s[s.group==MAIN];good=(d.ref_empty==0)&(d.pred_empty==0)&np.isfinite(d.ref_c_crofton)&np.isfinite(d.pred_c_crofton); cnt=d[good].groupby('key').size();d=d[d.key.isin(cnt[cnt==21].index)]
    for method,g in d.groupby('method'):
        raw=g[g.stage=='raw'].groupby('species').agg(n=('key','nunique'),r=('ref_c_crofton','median'),p=('pred_c_crofton','median'));raw=raw[raw.n>=10].sort_index();n=len(raw);ii,jj=np.triu_indices(n,1);delta=raw.r.to_numpy()[ii]-raw.r.to_numpy()[jj];draws=rng.multinomial(n,[1/n]*n,size=2000);q=g[g.stage=='px3'].groupby('species').agg(r=('ref_c_crofton','median'),p=('pred_c_crofton','median')).reindex(raw.index);ok=(np.abs(delta)>.05)&np.isfinite(q.r.to_numpy()[ii]-q.r.to_numpy()[jj])&np.isfinite(q.p.to_numpy()[ii]-q.p.to_numpy()[jj]);old=delta*(raw.p.to_numpy()[ii]-raw.p.to_numpy()[jj])<0;new=delta*(q.p.to_numpy()[ii]-q.p.to_numpy()[jj])<0;v=old[ok].astype(int)-new[ok].astype(int);w=draws[:,ii[ok]]*draws[:,jj[ok]];den=w.sum(1);z0=(w[den>0]@v)/den[den>0];lo,hi=np.quantile(z0,[.025,.975]);expected=bb[bb.method==method].iloc[0];assert np.allclose([v.mean(),lo,hi],[expected.estimate,expected.conditional_label_bootstrap_p025,expected.conditional_label_bootstrap_p975]);rp.append(dict(method=method,n_species=n,n_pairs=int(ok.sum()),estimate=v.mean(),p025=lo,p975=hi,reps_valid=len(z0)))
    save(rp,'S17_rank_independent_replay')
    # scan grouping sensitivity -- same fixed raw reference eligible pairs within subset.
    ss=s[(s.group==MAIN)&s.stage.isin(['raw','px3'])].merge(scan.query('status=="unique_exact_shape_candidate"')[['key','candidate_scan']],on='key',validate='many_to_one');scanrows=[]
    for method,g in ss.groupby('method'):
        raw=g[g.stage=='raw'];n=raw.groupby('species').agg(leaves=('key','nunique'),scans=('candidate_scan','nunique'));eligible=n[(n.leaves>=10)&(n.scans>=2)].index
        agg=g[g.species.isin(eligible)].groupby(['stage','species','candidate_scan'])[['ref_c_crofton','pred_c_crofton']].median().groupby(['stage','species']).median(); a0=agg.loc['raw'];a1=agg.loc['px3'].reindex(a0.index);ii,jj=np.triu_indices(len(a0),1);dr0=a0.ref_c_crofton.to_numpy()[ii]-a0.ref_c_crofton.to_numpy()[jj]; ok=np.abs(dr0)>.05; dp=a0.pred_c_crofton.to_numpy()[ii]-a0.pred_c_crofton.to_numpy()[jj];d1=a1.pred_c_crofton.to_numpy()[ii]-a1.pred_c_crofton.to_numpy()[jj];dref=a1.ref_c_crofton.to_numpy()[ii]-a1.ref_c_crofton.to_numpy()[jj];scanrows.append(dict(method=method,n_species=len(a0),n_pairs=int(ok.sum()),raw=int((ok&(dr0*dp<0)).sum()),processed=int((ok&(dr0*d1<0)).sum()),ref=int((ok&(dr0*dref<0)).sum())))
    save(scanrows,'S5_scan_candidate_rank');save(rd(E5,'order_summary'),'S6_order_sensitivity');save(rd(E5,'synthetic_serration'),'S7_serration');save(rd(E3,'boundary_metrics_summary'),'S8_boundary_sal');save(rd(E4,'boundary_metrics_summary'),'S9_boundary_efd');save(st,'S10_rank_all_stages');save(b,'S11_bootstrap_all');save(rd(E5,'rank_leave_one_species_out'),'S12_leave_one_label');save(rd(E3,'rank_cohort_audit'),'S13_rank_cohort');save(frame.groupby('status').size().rename('n').reset_index(),'S14_frame_status');save(s[s.pred_empty.astype(bool)|s.ref_empty.astype(bool)],'S15_empty_masks')
    # Supplementary figures: scale-matched resolution and synthetic detail retention.
    comp=[]
    for method,g in r.query('estimator=="crofton"').groupby('method'):
        base=g.query('grid_factor==1 and mode=="fixed_grid_px3"').set_index('key').relative_gap
        for mode in ['fixed_grid_px3','matched_native_px3']:
            for factor in [2,4]:
                v=g[(g.grid_factor==factor)&(g['mode']==mode)].set_index('key').relative_gap; x=(v-base).abs().dropna();comp.append(dict(method=method,mode=mode,grid_factor=factor,n=len(x),median_absolute_signed_gap_difference_pp=med(x)*100))
    cp=save(comp,'S18_resolution_matched_scale');f,ax=plt.subplots(figsize=(6.2,3.2));q=cp[cp.grid_factor==4].pivot(index='method',columns='mode',values='median_absolute_signed_gap_difference_pp').loc[M];bar(ax,M,q.fixed_grid_px3,q.matched_native_px3,'Fixed 3 grid pixels','Matched native 3 px',ylabel='Median absolute gap difference (pp)');ax.set_title('Fourfold grid reduction');fig(f,'FigS1_matched_scale')
    ser=rd(E5,'synthetic_serration').query('estimator=="crofton" and sigma==3');f,ax=plt.subplots(figsize=(5.4,3.1));
    for i,(freq,g) in enumerate(ser.groupby('frequency')):ax.plot(g.amplitude_px,g.excess_retention*100,styles[i],color=colors[i],label=f'{freq} cycles')
    ax.axhline(100,color='#888888',lw=.7,ls=':');ax.set_xticks([1,2,4,8]);ax.set_xlabel('Synthetic serration amplitude (px)');ax.set_ylabel('Excess perimeter retained (%)');ax.legend(frameon=False);fig(f,'FigS2_serration')
    # Workflow figure is schematic, no data image redistribution.
    f,ax=plt.subplots(figsize=(7.2,3.3));ax.axis('off'); boxes=[(.18,.82,'SALMA\n3,365 leaves / 3 methods'),(.82,.82,'LeafContourEFD\n762 paired masks'),(.5,.58,'Same native-grid measurement protocol\nLCC, fill, fixed and relative smoothing'),(.18,.29,'Controlled geometry\n& grid sensitivity'),(.5,.29,'Cross-dataset\nreference drift'),(.82,.29,'SALMA species-label\nrank sensitivity'),(.5,.055,'Trait comparability; protocol limits, not physical accuracy')]
    for x,y,txt in boxes:ax.text(x,y,txt,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.4',fc='#F2F4F7',ec='#526375'),transform=ax.transAxes)
    for x,y,x2,y2 in [(.18,.74,.5,.65),(.82,.74,.5,.65),(.5,.49,.18,.37),(.5,.49,.5,.37),(.5,.49,.82,.37),(.18,.20,.5,.11),(.5,.20,.5,.11),(.82,.20,.5,.11)]:ax.annotate('',xy=(x2,y2),xytext=(x,y),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#526375',lw=.9))
    fig(f,'Fig1_workflow')
    audit=dict(status='RESULT_LEVEL_AUDIT_PASSED_RAW_REPLAY_PENDING',E02_rows=len(a),E03_leaves=m.key.nunique(),E03_pairs=len(m),E03_stage_rows=len(s),E04_pairs=len(e),E04_stage_rows=len(es),E05_control_rows=len(c),E05_control_leaves=c.key.nunique(),E05_resolution_rows=len(r),max_closure=closure,scan_candidates=int((scan.status=='unique_exact_shape_candidate').sum()),rank_valid_all_stages=int(rd(E3,'rank_cohort_audit').n_valid_all_stages_methods.min()),empty_prediction_rows=int(s.pred_empty.sum()),raw_archives_available=False)
    (R/'audit_summary.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
