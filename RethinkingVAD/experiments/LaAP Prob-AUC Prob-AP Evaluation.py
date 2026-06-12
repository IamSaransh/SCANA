import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from tabulate import tabulate

from laap import get_la_score
from prob_auc_ap import prob_average_precision_score, prob_roc_auc_score


def evaluation_prob_auc_ap(gts_json_list, pkl_list, exclude_classes=None):
    # Load all annotations
    vid2spans = defaultdict(list)
    for gts_json in gts_json_list:
        with open(gts_json, 'r') as f:
            annots = json.load(f)
            for item in annots:
                spans = np.array(item['spans'])  # shape: (N, 2)
                norm_spans = spans / item['duration_s']
                vid2spans[item['vid']].append(norm_spans)  # list of (N, 2)
    

    # Load all model predictions and make GTs
    model_vid2pred, model_vid2gts, model_vidnames = {}, {}, {}
    # Iterate over each model
    for item in pkl_list:
        p = Path(item)
        model_name = p.stem.split('_')[0]  # Use the part before '_' as model name
        with open(p, 'rb') as f:
            data = pickle.load(f)

        vid2pred, vid2gts = {}, {}
        # Iterate over each video
        for i in range(len(data['vid_names'])):
            vid = data['vid_names'][i]

            # exclude classes
            if exclude_classes is not None and any(vid.startswith(c) for c in exclude_classes):
                continue

            # make preds and gts of equal length
            pred = data['preds'][i]
            vid2pred[vid] = pred
            gt = np.zeros(len(pred))
            for spans in vid2spans[vid]:  # (N, 2)
                for span in spans:  # (2)
                    gt[round(span[0] * len(gt)): round(span[1] * len(gt)) + 1] += 1
            vid2gts[vid] = gt / len(gts_json_list)  # average to get soft label

        model_vid2pred[model_name] = vid2pred
        model_vid2gts[model_name] = vid2gts
        model_vidnames[model_name] = data['vid_names']

    TABLE = [['Model', 'Prob-AUC', 'Prob-AP']]
    for name in model_vid2pred.keys():
        # AUC + AP
        gts = np.concatenate(list(model_vid2gts[name].values()))
        preds = np.concatenate(list(model_vid2pred[name].values()))
        prob_auc_score = prob_roc_auc_score(gts, preds)
        prob_ap_score = prob_average_precision_score(gts, preds)

        TABLE.append([name, prob_auc_score, prob_ap_score])

    print(tabulate(TABLE, headers='firstrow', tablefmt='grid'), '\n')
    df = pd.DataFrame(TABLE[1:], columns=TABLE[0])
    return df


def evaluation_orig_auc_ap(gts_json, pkl_list, exclude_classes=None):
    # Load annotations
    vid2spans = {}
    with open(gts_json, 'r') as f:
        annots = json.load(f)
        for item in annots:
            spans = np.array(item['spans'])  # shape: (N, 2)
            norm_spans = spans / item['duration_s']
            vid2spans[item['vid']] = norm_spans  # (N, 2)

    # Load all model predictions and make GTs
    model_vid2pred, model_vid2gts, model_vidnames = {}, {}, {}
    # Iterate over each model
    for item in pkl_list:
        p = Path(item)
        model_name = p.stem.split('_')[0]  # Use the part before '_' as model name
        with open(p, 'rb') as f:
            data = pickle.load(f)

        vid2pred, vid2gts = {}, {}
        # Iterate over each video
        for i in range(len(data['vid_names'])):
            vid = data['vid_names'][i]

            # exclude classes
            if exclude_classes is not None and any(vid.startswith(c) for c in exclude_classes):
                continue

            # make preds and gts of equal length
            pred = data['preds'][i]
            vid2pred[vid] = pred
            gt = np.zeros(len(pred))
            if vid in vid2spans:  # only process if video exists in annotations
                spans = vid2spans[vid]  # (N, 2)
                for span in spans:  # (2)
                    gt[round(span[0] * len(gt)): round(span[1] * len(gt)) + 1] = 1  # binary label
            vid2gts[vid] = gt

        model_vid2pred[model_name] = vid2pred
        model_vid2gts[model_name] = vid2gts
        model_vidnames[model_name] = data['vid_names']

    TABLE = [['Model', 'Orig-AUC', 'Orig-AP']]
    for name in model_vid2pred.keys():
        # AUC + AP
        gts = np.concatenate(list(model_vid2gts[name].values()))
        preds = np.concatenate(list(model_vid2pred[name].values()))
        
        # Calculate metrics using sklearn
        orig_auc_score = roc_auc_score(gts, preds)
        orig_ap_score = average_precision_score(gts, preds)

        TABLE.append([name, orig_auc_score, orig_ap_score])

    print(tabulate(TABLE, headers='firstrow', tablefmt='grid'), '\n')
    df = pd.DataFrame(TABLE[1:], columns=TABLE[0])
    return df


def evaluation_laap(gts_json, pkl_list, exclude_classes=None):
    # Load annotations
    vid2spans = {}
    with open(gts_json, 'r') as f:
        annots = json.load(f)
        for item in annots:
            spans = np.array(item['spans'])  # shape: (N, 2)
            norm_spans = spans / item['duration_s']
            vid2spans[item['vid']] = norm_spans  # (N, 2)

    # Load all model predictions and make GTs
    model_vid2pred, model_vid2gts, model_vidnames = {}, {}, {}
    # Iterate over each model
    for item in pkl_list:
        p = Path(item)
        model_name = p.stem.split('_')[0]  # Use the part before '_' as model name
        with open(p, 'rb') as f:
            data = pickle.load(f)

        vid2pred, vid2gts = {}, {}
        # Iterate over each video
        for i in range(len(data['vid_names'])):
            vid = data['vid_names'][i]

            # exclude classes
            if exclude_classes is not None and any(vid.startswith(c) for c in exclude_classes):
                continue

            # make preds and gts of equal length
            pred = data['preds'][i]
            vid2pred[vid] = pred
            gt = np.zeros(len(pred))
            if vid in vid2spans:  # only process if video exists in annotations
                spans = vid2spans[vid]  # (N, 2)
                for span in spans:  # (2)
                    gt[round(span[0] * len(gt)): round(span[1] * len(gt)) + 1] = 1  # binary label
            vid2gts[vid] = gt

        model_vid2pred[model_name] = vid2pred
        model_vid2gts[model_name] = vid2gts
        model_vidnames[model_name] = data['vid_names']

    TABLE = [['Model', 'LaAP']]
    for name in model_vid2pred.keys():
        la_score, _, _ = get_la_score(
            gts=list(model_vid2gts[name].values()),
            preds=list(model_vid2pred[name].values()),
            auto_threshold_samples=1000,
            interval=16,
        )

        TABLE.append([name, la_score])

    print(tabulate(TABLE, headers='firstrow', tablefmt='grid'), '\n')
    df = pd.DataFrame(TABLE[1:], columns=TABLE[0])
    return df

def main():
    # ==========================================================
    # UCF-Crime
    # ==========================================================
    pkl_list = [
        '../data/prediction_results/random_ucf_results.pkl',
        '../data/prediction_results/PEL_ucf_results.pkl',
        '../data/prediction_results/urdmu_ucf_results.pkl',
        '../data/prediction_results/vadclip_ucf_results.pkl',
        '../data/prediction_results/tevad_ucf_results.pkl',
        '../data/prediction_results/tsa_ucf_results.pkl',
        '../data/prediction_results/gvad_ucf_results.pkl',
        '../data/prediction_results/lavad_ucf_results.pkl',
        '../data/prediction_results/rtfm_ucf_results.pkl',
        '../data/prediction_results/mgfn_ucf_results.pkl',
        '../data/prediction_results/holmesVAU_ucf_results.pkl',
    ]
    annotation_files = [
        '../data/ucf/ucf_abnormal_annotation.json',
        '../data/ucf/ucfr_abnormal_annotation.json',
        '../data/ucf/a1_abnormal_annotation.json',
        '../data/ucf/a2_abnormal_annotation.json',
    ]
    laap_annotation_file_ucf = '../data/ucf/LaAP_abnormal_annotation.json'
    # Evaluate using prob AUC/AP
    print("Evaluating UCF-Crime with Prob AUC/AP...")
    result_prob_df = evaluation_prob_auc_ap(annotation_files, pkl_list, exclude_classes=('Stealing', 'Burglary', 'Shoplifting'))
    result_prob_df = result_prob_df.set_index('Model')
    result_prob_df.columns = ['Prob-AUC', 'Prob-AP']
    
    # Evaluate using original AUC/AP with the first annotation file
    print("Evaluating UCF-Crime with Original AUC/AP...")
    result_orig_df = evaluation_orig_auc_ap(annotation_files[0], pkl_list, exclude_classes=('Stealing', 'Burglary', 'Shoplifting'))
    result_orig_df = result_orig_df.set_index('Model')
    result_orig_df.columns = ['Orig-AUC', 'Orig-AP']
    
    # Evaluate using LAAP
    print("Evaluating UCF-Crime with LAAP... (It may take a while)")
    result_laap_df = evaluation_laap(laap_annotation_file_ucf, pkl_list, exclude_classes=('Stealing', 'Burglary', 'Shoplifting'))
    result_laap_df = result_laap_df.set_index('Model')
    result_laap_df.columns = ['LaAP']
    
    # Concatenate results
    combined_df = pd.concat([result_prob_df, result_orig_df, result_laap_df], axis=1)
    combined_df.to_csv('ucf_comprehensive_benchmark.csv')

    # ==========================================================
    # XD-Violence
    # ==========================================================
    pkl_list_xd = [
        '../data/prediction_results/random_xd_results.pkl',
        '../data/prediction_results/urdmu_xd_results.pkl',
        '../data/prediction_results/PEL_xd_results.pkl',
        '../data/prediction_results/vadclip_xd_results.pkl',
        '../data/prediction_results/tevad_xd_results.pkl',
        '../data/prediction_results/tsa_xd_results.pkl',
        '../data/prediction_results/lavad_xd_results.pkl',
        '../data/prediction_results/gvad_xd_results.pkl',
    ]
    annotation_files_xd = [
        '../data/xd/xd_abnormal_annotation.json',
        '../data/xd/a1_abnormal_annotation.json',
        '../data/xd/a2_abnormal_annotation.json',
        '../data/xd/a3_abnormal_annotation.json',
    ]
    # Evaluate using prob AUC/AP
    print("Evaluating XD-Violence with Prob AUC/AP...")
    result_prob_df_xd = evaluation_prob_auc_ap(annotation_files_xd, pkl_list_xd)
    result_prob_df_xd = result_prob_df_xd.set_index('Model')
    result_prob_df_xd.columns = ['Prob-AUC', 'Prob-AP']
    
    # Evaluate using original AUC/AP with the first annotation file
    print("Evaluating XD-Violence with Original AUC/AP...")
    result_orig_df_xd = evaluation_orig_auc_ap(annotation_files_xd[0], pkl_list_xd)
    result_orig_df_xd = result_orig_df_xd.set_index('Model')
    result_orig_df_xd.columns = ['Orig-AUC', 'Orig-AP']

    # Concatenate results
    combined_df_xd = pd.concat([result_prob_df_xd, result_orig_df_xd], axis=1)
    combined_df_xd.to_csv('xd_comprehensive_benchmark.csv')

    # ==========================================================
    # MSAD
    # ==========================================================
    pkl_list_msad = [
        '../data/prediction_results/random_msad_results.pkl',
        '../data/prediction_results/rtfm_msad_results.pkl',
        '../data/prediction_results/mgfn_msad_results.pkl',
        '../data/prediction_results/urdmu_msad_results.pkl',
        '../data/prediction_results/PEL_msad_results.pkl',
        '../data/prediction_results/vadclip_msad_results.pkl',
        # '../data/prediction_results/holmesVAU_msad_results.pkl',
    ]
    annotation_files_msad = [
        '../data/msad/msad_abnormal_annotation.json',
        '../data/msad/a1_abnormal_annotation.json',
        '../data/msad/a2_abnormal_annotation.json',
        '../data/msad/a3_abnormal_annotation.json',
    ]
    laap_annotation_file_msad = '../data/msad/LaAP_abnormal_annotation.json'
    # Evaluate using prob AUC/AP
    print("Evaluating MSAD with Prob AUC/AP...")
    result_prob_df_msad = evaluation_prob_auc_ap(annotation_files_msad, pkl_list_msad)
    result_prob_df_msad = result_prob_df_msad.set_index('Model')
    result_prob_df_msad.columns = ['Prob-AUC', 'Prob-AP']
    
    # Evaluate using original AUC/AP with the first annotation file
    print("Evaluating MSAD with Original AUC/AP...")
    result_orig_df_msad = evaluation_orig_auc_ap(annotation_files_msad[0], pkl_list_msad)
    result_orig_df_msad = result_orig_df_msad.set_index('Model')
    result_orig_df_msad.columns = ['Orig-AUC', 'Orig-AP']
    
    # Evaluate using LAAP
    print("Evaluating MSAD with LAAP... (It may take a while)")
    result_laap_df_msad = evaluation_laap(laap_annotation_file_msad, pkl_list_msad)
    result_laap_df_msad = result_laap_df_msad.set_index('Model')
    result_laap_df_msad.columns = ['LaAP']
    
    # Concatenate results
    combined_df_msad = pd.concat([result_prob_df_msad, result_orig_df_msad, result_laap_df_msad], axis=1)
    combined_df_msad.to_csv('msad_comprehensive_benchmark.csv')


if __name__ == '__main__':
    main()