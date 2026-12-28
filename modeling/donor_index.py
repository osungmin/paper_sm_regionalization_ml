#!/usr/bin/env python3
"""SoMoBench Asia — Fig. 4–5: donor composition and selection.

Keep beside donor_distance.py. No other old scripts required.
    python donor_index.py --jobs 4
    python donor_index.py --sensitivity --jobs 4
    python donor_index.py --all-indices --jobs 4
    python donor_index.py correlations --all-indices --jobs 4
    python donor_index.py selection --scenario k5 --jobs 4

Default: buffer 100 km, k=3, 100 distinct random donor combinations per target
(Fig. 4 only), six final descriptors and eleven selection strategies (Fig. 5).
--all-indices additionally includes every individual climate/forcing descriptor,
raw mean precipitation, and the original 20-variable meteorological distance.
--sensitivity runs main plus one-factor-at-a-time buffer50, k5, flexible RF and
regularized RF cases. RF sensitivities use exactly the same donor plans.
--max-combinations changes the Fig. 4 cap; non-default caps use separate folders.

Dissimilarities are the arithmetic mean of individual donor–target distances,
not the difference between target and donor-group means. All random sets are
sampled independently of the descriptors and model performance. SM-based
selection is a retrospective oracle; target SM never enters model training.
Exploratory index screening and overlapping combinations do not constitute
independent validation. Outputs are CSVs; no figures are generated.
"""
from __future__ import annotations
import argparse
import itertools
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import donor_distance as base

VERSION='4.0-clean'
MAX_COMBINATIONS=100
METRICS=base.METRICS
KEYS=['test_id','strategy','donor_n']
REDUCED_COLS=tuple(f'{stat}_{var}_lag1' for var in base.MET for stat in ('mean','sd'))
# Dict insertion order is the reporting order. The main six are fixed.
MAIN_INDICES={
    'geographic':('mean_donor_distance_km','Geographic distance','GeoNear',None),
    'climate_combined':('mean_climate_distance','Climatic combined (5)','ClimateNear','GeoClimate'),
    'meteo_reduced':('mean_meteorological_reduced_distance','Meteorological combined (8)','MeteoReducedNear','GeoMeteoReduced'),
    'climate_log_precip':('mean_climate_log_precip_dissimilarity','Log precipitation','LogPrecipNear','GeoLogPrecip'),
    'climate_log_aridity':('mean_climate_log_aridity_dissimilarity','Log aridity','AridityNear','GeoAridity'),
    'soil_moisture':('mean_sm_dissimilarity','Mean soil moisture (oracle)','SMNear','GeoSM'),
}
INDEX_SCENARIOS={
    'main':dict(buffer=100.,k=3,rf='main'),
    'buffer50':dict(buffer=50.,k=3,rf='main'),
    'k5':dict(buffer=100.,k=5,rf='main'),
    'rf_flexible':dict(buffer=100.,k=3,rf='more_flexible'),
    'rf_regularized':dict(buffer=100.,k=3,rf='more_regularized'),
}


def standardized_table(out,filename,scaling_filename,ids):
    raw=base.read_table(out/'data'/filename).set_index('grid_id').loc[ids]
    scaling=base.read_table(out/'data'/scaling_filename).set_index('feature')
    z=(raw[scaling.index.tolist()]-scaling['mean'])/scaling['std'].replace(0,1)
    base.require(np.isfinite(z.to_numpy(float)).all(),f'Invalid standardized data: {filename}')
    return raw,z


def load_descriptors(out,ids,obs,all_indices=False):
    """Build the exact original descriptors plus the agreed eight-column metric."""
    climate_raw,climate=standardized_table(out,'climate_features.csv','climate_scaling.csv',ids)
    meteo_raw,meteo=standardized_table(out,'predictor_descriptors.csv','predictor_scaling.csv',ids)
    base.require(len(climate.columns)==5 and len(meteo.columns)==20,'Unexpected descriptor schema')
    reduced=meteo[list(REDUCED_COLS)]
    sm=obs.loc[ids,'obs_mean']
    definitions=dict(MAIN_INDICES)
    if all_indices:
        definitions['meteo_full']=('mean_meteorological_distance','Meteorological combined (20)','MeteoNear','GeoMeteo')
        definitions['precip_mean']=('mean_precip_mean_dissimilarity','Mean precipitation (raw)','PrecipNear','GeoPrecip')
        for c in base.CLIMATE:
            index='climate_'+c
            if index not in definitions:
                definitions[index]=('mean_'+index+'_dissimilarity',c,'Near_'+index,'Geo_'+index)
        for c in meteo_raw.columns:
            index='meteo_'+c
            definitions[index]=('mean_'+index+'_dissimilarity',c,'Near_'+index,'Geo_'+index)
    scalar={**{'climate_'+c:climate_raw[c] for c in base.CLIMATE},
            **{'meteo_'+c:meteo_raw[c] for c in meteo_raw.columns},
            'precip_mean':np.expm1(climate_raw['log_precip']), 'soil_moisture':sm}
    base.require(all(np.isfinite(x.to_numpy(float)).all() for x in scalar.values()),'Nonfinite scalar descriptors')
    base.require(scalar['precip_mean'].ge(0).all(),'Negative reconstructed precipitation')
    # Pair tables retain the original implementation's exact norm and tie-break
    # operations. Only the reduced metric uses its original pandas sum-of-squares.
    pair={}
    for t in ids:
        reduced_diff=np.sqrt(((reduced-reduced.loc[t])**2).sum(axis=1))
        for d in ids:
            if t==d: continue
            values={}
            for index in definitions:
                if index=='geographic': v=base.haversine(t,d)
                elif index=='climate_combined': v=np.linalg.norm(climate.loc[t].to_numpy()-climate.loc[d].to_numpy())
                elif index=='meteo_reduced': v=reduced_diff.loc[d]
                elif index=='meteo_full': v=np.linalg.norm(meteo.loc[t].to_numpy()-meteo.loc[d].to_numpy())
                else: v=abs(scalar[index].loc[t]-scalar[index].loc[d])
                values[index]=float(v)
            pair[t,d]=values
    return definitions,pair


def index_table(definitions):
    rows=[]
    for index,(column,label,near,geo) in definitions.items():
        rows.append(dict(index=index,predictor=column,label=label,unconstrained_strategy=near,
                         constrained_strategy=geo,main_index=index in MAIN_INDICES,
                         oracle_index=index=='soil_moisture'))
    return pd.DataFrame(rows)


def describe_set(t,donors,definitions,pair):
    return {spec[0]:float(np.mean([pair[t,d][index] for d in donors]))
            for index,spec in definitions.items()}


def unrank_combination(pool,k,rank):
    """Zero-based lexicographic rank -> combination, without full enumeration."""
    n=len(pool); base.require(0<=rank<math.comb(n,k),'Invalid combination rank')
    result=[]; start=0
    for left in range(k,0,-1):
        for j in range(start,n-left+1):
            block=math.comb(n-j-1,left-1)
            if rank<block:
                result.append(pool[j]); start=j+1; break
            rank-=block
    return tuple(result)


def sample_combinations(pool,k,cap,target):
    # Exact same seed/key and rank algorithm as donor_composition.py v1.0.
    # Therefore main and k5 reproduce the previous 100-combination samples.
    pool=tuple(sorted(pool)); total=math.comb(len(pool),k)
    if total<=cap: return total,list(enumerate(itertools.combinations(pool,k)))
    rng=random.Random(base.seed_for(base.SEED,'donor_composition_v1',target,k))
    ranks=sorted(rng.sample(range(total),cap))
    return total,[(r,unrank_combination(pool,k,r)) for r in ranks]


def eligible_rank(t,ids,scenario):
    geo=[d for d,_ in base.nearest(t,ids,scenario['buffer'])]
    base.require(len(geo)>=max(base.CANDIDATE_N,scenario['k']),f'Insufficient eligible donors: {t}')
    return geo


def combination_plan(ids,definitions,pair,scenario,cap):
    rows=[]; inventory=[]; k=scenario['k']
    for t in ids:
        geo=eligible_rank(t,ids,scenario)
        total,sampled=sample_combinations(geo,k,cap,t)
        inventory.append(dict(test_id=t,donor_n=k,n_eligible=len(geo),n_possible=total,n_sampled=len(sampled),
                              sampling='exhaustive' if total<=cap else 'uniform_without_replacement'))
        for i,(rank,ds) in enumerate(sampled,1):
            rows.append(dict(test_id=t,donor_n=k,combination_id=i,combination_rank=rank,donor_ids=';'.join(ds),
                             n_eligible=len(geo),n_possible=total,n_train=base.MIN_DAYS*k,buffer_km=scenario['buffer'],
                             oracle_target_sm_used=False,max_donor_distance_km=max(pair[t,d]['geographic'] for d in ds),
                             **describe_set(t,ds,definitions,pair)))
    plan=pd.DataFrame(rows); inventory=pd.DataFrame(inventory)
    base.require(not plan.duplicated(['test_id','donor_n','donor_ids']).any(),'Duplicate combination')
    base.require(len(plan)==int(inventory.n_sampled.sum()),'Incorrect combination count')
    return plan,inventory


def selection_plan(ids,definitions,pair,scenario):
    rows=[]; k=scenario['k']
    for t in ids:
        geo=eligible_rank(t,ids,scenario)
        for index,spec in definitions.items():
            for constrained in ((False,) if index=='geographic' else (False,True)):
                strategy=spec[3] if constrained else spec[2]
                pool=geo[:base.CANDIDATE_N] if constrained else geo
                # Geographic baseline keeps the exact distance order. All other
                # strategies rank by the selected descriptor, ties by grid ID.
                donors=pool[:k] if index=='geographic' else sorted(pool,key=lambda d:(pair[t,d][index],d))[:k]
                rows.append(dict(test_id=t,strategy=strategy,donor_n=k,donor_ids=';'.join(donors),
                                 selection_index=index,n_eligible=len(geo),candidate_n=len(pool),
                                 geographically_constrained=constrained,n_train=base.MIN_DAYS*k,buffer_km=scenario['buffer'],
                                 analysis_scope='oracle' if index=='soil_moisture' else ('main' if index in MAIN_INDICES else 'exploratory'),
                                 oracle_target_sm_used=index=='soil_moisture',main_index=index in MAIN_INDICES,
                                 mean_index_dissimilarity=float(np.mean([pair[t,d][index] for d in donors])),
                                 max_donor_distance_km=max(pair[t,d]['geographic'] for d in donors),
                                 **describe_set(t,donors,definitions,pair)))
    plan=pd.DataFrame(rows)
    base.require(not plan.duplicated(KEYS).any() and len(plan)==len(ids)*(2*len(definitions)-1),'Incomplete selection plan')
    return plan


def validate_plan(plan,ids,scenario,selection=False):
    pools={t:eligible_rank(t,ids,scenario) for t in ids}
    k=scenario['k']
    for row in plan.itertuples(index=False):
        donors=row.donor_ids.split(';'); pool=pools[row.test_id]
        if selection and row.geographically_constrained: pool=pool[:base.CANDIDATE_N]
        base.require(len(donors)==k==row.donor_n==len(set(donors)) and set(donors)<=set(pool),
                     f'Invalid donor list: {row.test_id}/{row.donor_ids}')
        base.require(row.n_train==base.MIN_DAYS*k,'Incorrect training count')
        if selection:
            base.require(row.oracle_target_sm_used==(row.selection_index=='soil_moisture'),'Oracle flag mismatch')
        else:
            base.require(donors==sorted(donors) and not row.oracle_target_sm_used,'Invalid random set order/flag')


def write_combinations(scores,definitions,folder):
    scores=scores.sort_values(['test_id','donor_n','combination_id'])
    base.save_csv(scores,folder/'scores.csv')
    predictors=[spec[0] for spec in definitions.values()]
    rows=[]
    for (target,k),part in scores.groupby(['test_id','donor_n'],sort=True):
        for predictor in predictors:
            for response in METRICS:
                rho,n=base.safe_rho(part[predictor],part[response])
                rows.append(dict(test_id=target,donor_n=k,predictor=predictor,response=response,
                                 spearman_rho=rho,n_combinations=len(part),n_valid=n,n_eligible=int(part.n_eligible.iloc[0])))
    corr=pd.DataFrame(rows)
    summary=base.rho_summary(corr,['donor_n','predictor','response'])
    base.save_csv(corr,folder/'target_correlations.csv')
    base.save_csv(summary,folder/'correlation_summary.csv')
    base.save_csv(base.metric_summary(scores,['test_id','donor_n']),folder/'target_performance_summary.csv')
    shown=summary.pivot(index='predictor',columns='response',values='median_rho').reindex(predictors)[list(METRICS)]
    print('\nFIG 4: median within-target Spearman rho\n'+shown.to_string(float_format=lambda x:f'{x:+.3f}'),flush=True)


def write_selection(scores,definitions,folder):
    scores=scores.sort_values(KEYS)
    base.save_csv(scores,folder/'scores.csv')
    base.save_csv(scores[~scores.oracle_target_sm_used],folder/'operational_scores.csv')
    base.save_csv(scores[scores.oracle_target_sm_used],folder/'oracle_scores.csv')
    summary=base.metric_summary(scores,['analysis_scope','strategy','donor_n'])
    base.save_csv(summary,folder/'strategy_summary.csv')
    keys=['test_id','donor_n']
    ref=scores[scores.strategy.eq('GeoNear')][keys+list(METRICS)].rename(columns={m:'geo_'+m for m in METRICS})
    paired=scores[~scores.strategy.eq('GeoNear')].merge(ref,on=keys,validate='many_to_one')
    base.require(len(paired)==len(scores)-len(ref),'Missing matched GeoNear baseline')
    for m in METRICS: paired['delta_'+m]=paired[m]-paired['geo_'+m]
    base.save_csv(paired,folder/'paired_comparison.csv')
    comparison=base.pair_summary(paired,['analysis_scope','strategy','donor_n'])
    base.save_csv(comparison,folder/'paired_summary.csv')
    # Paired effect of the geographic constraint itself: constrained minus
    # unrestricted, same descriptor, same target, same k and RF configuration.
    parts=[]
    for index,spec in definitions.items():
        if index=='geographic': continue
        near,geo=spec[2],spec[3]
        other=scores[scores.strategy.eq(near)][keys+['donor_ids']+list(METRICS)].rename(
              columns={c:'unrestricted_'+c for c in ['donor_ids']+list(METRICS)})
        left=scores[scores.strategy.eq(geo)]
        part=left.merge(other,on=keys,validate='one_to_one')
        base.require(len(part)==len(left)==len(other),'Missing geographic constraint comparison')
        part['unrestricted_strategy']=near
        for m in METRICS: part['delta_'+m]=part[m]-part['unrestricted_'+m]
        parts.append(part)
    constraints=pd.concat(parts,ignore_index=True)
    base.save_csv(constraints,folder/'geographic_constraint_paired.csv')
    base.save_csv(base.pair_summary(constraints,['strategy','unrestricted_strategy','donor_n']),folder/'geographic_constraint_summary.csv')
    print('\nFIG 5: absolute median performance\n'+summary[['strategy']+['median_'+m for m in METRICS]].to_string(index=False,float_format=lambda x:f'{x:.3f}'),flush=True)
    print('\nFIG 5: median paired differences and improvement frequencies vs GeoNear\n'+comparison[['strategy']+[f'median_delta_{m}' for m in METRICS]+[f'improved_pct_{m}' for m in METRICS]].to_string(index=False,float_format=lambda x:f'{x:.3f}'),flush=True)


def run_scenario(args,ids,obs,db,definitions,pair,name):
    s=INDEX_SCENARIOS[name]
    mode='all_indices' if args.all_indices else 'main_indices'
    folder=args.out/'donor_index'/name/mode
    combo_folder=folder/'combinations'
    if args.max_combinations!=MAX_COMBINATIONS:
        combo_folder=folder/f'combinations_cap{args.max_combinations}'
    base.save_csv(index_table(definitions),folder/'index_names.csv')
    config=base.fit_config(s['rf'])
    common=dict(version=VERSION,scenario=name,**s,scope=mode,metrics=list(METRICS),
                indices=list(definitions),candidate_n=base.CANDIDATE_N,donor_training_days=base.MIN_DAYS,
                seed=base.SEED,script_sha256=base.sha(__file__),data_manifest_sha256=base.sha(args.out/'data/manifest.json'),
                rf_parameters=base.SENSITIVITY_RF_PARAMS[s['rf']])
    # Immutable scenario manifests prevent accidental mixing after code changes.
    def manifest(dest,extra):
        expected={**common,**extra}; path=dest/'manifest.json'
        if path.exists(): base.require(base.read_json(path)==expected,f'Scenario configuration changed: {path}; use a new --out')
        else: base.save_json(expected,path)
    if args.stage in ('all','correlations','plan'):
        manifest(combo_folder,dict(max_combinations=args.max_combinations,random_fit_order='sorted grid IDs'))
        plan,inventory=combination_plan(ids,definitions,pair,s,args.max_combinations)
        validate_plan(plan,ids,s)
        base.save_csv(plan,combo_folder/'plan.csv'); base.save_csv(inventory,combo_folder/'sampling_summary.csv')
        print(f'{name}: {len(plan):,} Fig 4 combinations',flush=True)
        if args.stage!='plan':
            scores=base.run_plan(db,plan,args,obs,config,f'{name} / Fig 4')
            write_combinations(scores,definitions,combo_folder)
            base.save_json(dict(status='complete',n_results=len(scores),n_targets=int(scores.test_id.nunique())),combo_folder/'complete.json')
    if args.stage in ('all','selection','plan'):
        dest=folder/'selection'
        manifest(dest,dict(strategy_fit_order='descriptor rank; grid-ID tie break'))
        plan=selection_plan(ids,definitions,pair,s)
        validate_plan(plan,ids,s,selection=True)
        base.save_csv(plan,dest/'plan.csv')
        print(f'{name}: {len(plan):,} Fig 5 selection evaluations',flush=True)
        if args.stage!='plan':
            scores=base.run_plan(db,plan,args,obs,config,f'{name} / Fig 5')
            write_selection(scores,definitions,dest)
            base.save_json(dict(status='complete',n_results=len(scores),n_targets=int(scores.test_id.nunique())),dest/'complete.json')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage',nargs='?',default='all',choices=['all','correlations','selection','plan'])
    base.common_args(p)
    g=p.add_mutually_exclusive_group(); g.add_argument('--sensitivity',action='store_true'); g.add_argument('--scenario',choices=INDEX_SCENARIOS)
    p.add_argument('--all-indices',action='store_true',help='Evaluate all 31 descriptors instead of the six final descriptors')
    p.add_argument('--max-combinations',type=int,default=MAX_COMBINATIONS,help='Fig. 4 only (default 100); separate output for pilots')
    args=base.resolve_args(p.parse_args()); base.require(args.max_combinations>=3,'Combination cap must be >=3')
    ids,obs,m=base.prepare_inputs(args)
    definitions,pair=load_descriptors(args.out,ids,obs,args.all_indices)
    scenarios=list(INDEX_SCENARIOS) if args.sensitivity else [args.scenario or 'main']
    db=base.open_cache(args.out)
    try:
        base.reuse_legacy(db,args,ids,obs,m)
        for name in scenarios: run_scenario(args,ids,obs,db,definitions,pair,name)
    finally: db.close()
    print('DONE:',args.out/'donor_index',flush=True)

if __name__=='__main__':
    main()
