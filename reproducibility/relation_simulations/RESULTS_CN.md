# Phase B/C/D 新独立模拟正式结果

本次采用已批准的项目Phase B/C/D原源码，源哈希通过核验。数据来自新生成器，研究对象是给定根、状态、分支和初始伪时间下的关系分析，以及受控候选图上的局部修复。既有1170组signed-LR数据和480组partial-rank校准均未重新执行，也未混入本次分母。

## 完成与失败

experiment  status  
A           COMPLETE    240
B           COMPLETE    180
C           COMPLETE    180

源协议与阈值在正式数据生成前锁定。pilot与正式种子分离。原pilot的分支列名合并错误已修正，只重算适配与评分，完整错误痕迹保留。生产失败情况以上表及all_execution_status.csv为准，没有替换不利案例。

## A 环境调整

下面完整列出三个效应等级与四个环境情景的Full/no_env核心指标。均值为独立case宏平均，Precision无调用时为NA。配对差为Full减no_env，负FPR差表示误报较少，负recall差表示召回损失。区间为5000次独立case bootstrap的描述性区间，无细胞伪重复。

```csv
scenario,effect,arm,metric,mean,ci_low,ci_high,n_valid,n_planned

clean,0.15,full,promotion_recall,0.15,0.0,0.3,20,20

clean,0.15,full,inhibition_recall,0.0,0.0,0.0,20,20

clean,0.15,full,precision,1.0,1.0,1.0,3,20

clean,0.15,full,f1,0.1,0.0,0.2,20,20

clean,0.15,full,fpr,0.0,0.0,0.0,20,20

clean,0.15,full,wrong_sign_rate,0.0,0.0,0.0,3,20

clean,0.15,full,direction_accuracy,1.0,1.0,1.0,3,20

clean,0.15,no_env,promotion_recall,0.15,0.0,0.3,20,20

clean,0.15,no_env,inhibition_recall,0.0,0.0,0.0,20,20

clean,0.15,no_env,precision,1.0,1.0,1.0,3,20

clean,0.15,no_env,f1,0.1,0.0,0.2,20,20

clean,0.15,no_env,fpr,0.0,0.0,0.0,20,20

clean,0.15,no_env,wrong_sign_rate,0.0,0.0,0.0,3,20

clean,0.15,no_env,direction_accuracy,1.0,1.0,1.0,3,20

clean,0.35,full,promotion_recall,0.45,0.25,0.65,20,20

clean,0.35,full,inhibition_recall,0.55,0.35,0.75,20,20

clean,0.35,full,precision,1.0,1.0,1.0,13,20

clean,0.35,full,f1,0.5499999999999999,0.35,0.7333333333333333,20,20

clean,0.35,full,fpr,0.0,0.0,0.0,20,20

clean,0.35,full,wrong_sign_rate,0.0,0.0,0.0,13,20

clean,0.35,full,direction_accuracy,1.0,1.0,1.0,13,20

clean,0.35,no_env,promotion_recall,0.45,0.25,0.65,20,20

clean,0.35,no_env,inhibition_recall,0.55,0.35,0.75,20,20

clean,0.35,no_env,precision,1.0,1.0,1.0,13,20

clean,0.35,no_env,f1,0.5499999999999999,0.35,0.7333333333333333,20,20

clean,0.35,no_env,fpr,0.0,0.0,0.0,20,20

clean,0.35,no_env,wrong_sign_rate,0.0,0.0,0.0,13,20

clean,0.35,no_env,direction_accuracy,1.0,1.0,1.0,13,20

clean,0.65,full,promotion_recall,0.7,0.5,0.9,20,20

clean,0.65,full,inhibition_recall,0.45,0.25,0.65,20,20

clean,0.65,full,precision,1.0,1.0,1.0,18,20

clean,0.65,full,f1,0.6833333333333332,0.5666666666666665,0.7833333333333333,20,20

clean,0.65,full,fpr,0.0,0.0,0.0,20,20

clean,0.65,full,wrong_sign_rate,0.0,0.0,0.0,18,20

clean,0.65,full,direction_accuracy,1.0,1.0,1.0,18,20

clean,0.65,no_env,promotion_recall,0.7,0.5,0.9,20,20

clean,0.65,no_env,inhibition_recall,0.45,0.25,0.65,20,20

clean,0.65,no_env,precision,1.0,1.0,1.0,18,20

clean,0.65,no_env,f1,0.6833333333333332,0.5666666666666665,0.7833333333333333,20,20

clean,0.65,no_env,fpr,0.0,0.0,0.0,20,20

clean,0.65,no_env,wrong_sign_rate,0.0,0.0,0.0,18,20

clean,0.65,no_env,direction_accuracy,1.0,1.0,1.0,18,20

measured,0.15,full,promotion_recall,0.15,0.0,0.3,20,20

measured,0.15,full,inhibition_recall,0.0,0.0,0.0,20,20

measured,0.15,full,precision,0.8333333333333334,0.5,1.0,3,20

measured,0.15,full,f1,0.0916666666666666,0.0,0.1916666666666666,20,20

measured,0.15,full,fpr,0.0,0.0,0.0,20,20

measured,0.15,full,wrong_sign_rate,0.1666666666666666,0.0,0.5,3,20

measured,0.15,full,direction_accuracy,0.8333333333333334,0.5,1.0,3,20

measured,0.15,no_env,promotion_recall,0.25,0.05,0.45,20,20

measured,0.15,no_env,inhibition_recall,0.0,0.0,0.0,20,20

measured,0.15,no_env,precision,0.9,0.7,1.0,5,20

measured,0.15,no_env,f1,0.1583333333333333,0.0333333333333333,0.2916666666666666,20,20

measured,0.15,no_env,fpr,0.0,0.0,0.0,20,20

measured,0.15,no_env,wrong_sign_rate,0.1,0.0,0.3,5,20

measured,0.15,no_env,direction_accuracy,0.9,0.7,1.0,5,20

measured,0.35,full,promotion_recall,0.4,0.2,0.6,20,20

measured,0.35,full,inhibition_recall,0.05,0.0,0.15,20,20

measured,0.35,full,precision,1.0,1.0,1.0,8,20

measured,0.35,full,f1,0.2833333333333333,0.1333333333333333,0.4499999999999999,20,20

measured,0.35,full,fpr,0.0,0.0,0.0,20,20

measured,0.35,full,wrong_sign_rate,0.0,0.0,0.0,8,20

measured,0.35,full,direction_accuracy,1.0,1.0,1.0,8,20

measured,0.35,no_env,promotion_recall,0.35,0.15,0.55,20,20

measured,0.35,no_env,inhibition_recall,0.05,0.0,0.15,20,20

measured,0.35,no_env,precision,1.0,1.0,1.0,7,20

measured,0.35,no_env,f1,0.25,0.1,0.4,20,20

measured,0.35,no_env,fpr,0.0,0.0,0.0,20,20

measured,0.35,no_env,wrong_sign_rate,0.0,0.0,0.0,7,20

measured,0.35,no_env,direction_accuracy,1.0,1.0,1.0,7,20

measured,0.65,full,promotion_recall,0.45,0.25,0.65,20,20

measured,0.65,full,inhibition_recall,0.3,0.1,0.5,20,20

measured,0.65,full,precision,0.9230769230769232,0.7692307692307693,1.0,13,20

measured,0.65,full,f1,0.45,0.2833333333333333,0.6166666666666666,20,20

measured,0.65,full,fpr,0.0,0.0,0.0,20,20

measured,0.65,full,wrong_sign_rate,0.0769230769230769,0.0,0.2307692307692307,13,20

measured,0.65,full,direction_accuracy,0.9230769230769232,0.7692307692307693,1.0,13,20

measured,0.65,no_env,promotion_recall,0.6,0.4,0.8,20,20

measured,0.65,no_env,inhibition_recall,0.25,0.1,0.45,20,20

measured,0.65,no_env,precision,0.9,0.7333333333333333,1.0,15,20

measured,0.65,no_env,f1,0.5083333333333332,0.35,0.6583333333333333,20,20

measured,0.65,no_env,fpr,0.0,0.0,0.0,20,20

measured,0.65,no_env,wrong_sign_rate,0.1,0.0,0.2666666666666666,15,20

measured,0.65,no_env,direction_accuracy,0.9,0.7333333333333333,1.0,15,20

noisy,0.15,full,promotion_recall,0.3,0.1,0.5,20,20

noisy,0.15,full,inhibition_recall,0.0,0.0,0.0,20,20

noisy,0.15,full,precision,0.75,0.375,1.0,8,20

noisy,0.15,full,f1,0.1999999999999999,0.0666666666666666,0.3333333333333333,20,20

noisy,0.15,full,fpr,0.0,0.0,0.0,20,20

noisy,0.15,full,wrong_sign_rate,0.25,0.0,0.625,8,20

noisy,0.15,full,direction_accuracy,0.75,0.375,1.0,8,20

noisy,0.15,no_env,promotion_recall,0.3,0.1,0.5,20,20

noisy,0.15,no_env,inhibition_recall,0.0,0.0,0.0,20,20

noisy,0.15,no_env,precision,0.7857142857142857,0.5,1.0,7,20

noisy,0.15,no_env,f1,0.1916666666666666,0.0666666666666666,0.325,20,20

noisy,0.15,no_env,fpr,0.0,0.0,0.0,20,20

noisy,0.15,no_env,wrong_sign_rate,0.2142857142857142,0.0,0.5,7,20

noisy,0.15,no_env,direction_accuracy,0.7857142857142857,0.5,1.0,7,20

noisy,0.35,full,promotion_recall,0.6,0.4,0.8,20,20

noisy,0.35,full,inhibition_recall,0.05,0.0,0.15,20,20

noisy,0.35,full,precision,1.0,1.0,1.0,12,20

noisy,0.35,full,f1,0.4166666666666666,0.2666666666666666,0.5666666666666665,20,20

noisy,0.35,full,fpr,0.0,0.0,0.0,20,20

noisy,0.35,full,wrong_sign_rate,0.0,0.0,0.0,12,20

noisy,0.35,full,direction_accuracy,1.0,1.0,1.0,12,20

noisy,0.35,no_env,promotion_recall,0.6,0.4,0.8,20,20

noisy,0.35,no_env,inhibition_recall,0.05,0.0,0.15,20,20

noisy,0.35,no_env,precision,1.0,1.0,1.0,12,20

noisy,0.35,no_env,f1,0.4166666666666666,0.2666666666666666,0.5666666666666665,20,20

noisy,0.35,no_env,fpr,0.0,0.0,0.0,20,20

noisy,0.35,no_env,wrong_sign_rate,0.0,0.0,0.0,12,20

noisy,0.35,no_env,direction_accuracy,1.0,1.0,1.0,12,20

noisy,0.65,full,promotion_recall,0.65,0.45,0.85,20,20

noisy,0.65,full,inhibition_recall,0.35,0.15,0.55,20,20

noisy,0.65,full,precision,1.0,1.0,1.0,16,20

noisy,0.65,full,f1,0.5999999999999999,0.4499999999999999,0.7333333333333333,20,20

noisy,0.65,full,fpr,0.0,0.0,0.0,20,20

noisy,0.65,full,wrong_sign_rate,0.0,0.0,0.0,16,20

noisy,0.65,full,direction_accuracy,1.0,1.0,1.0,16,20

noisy,0.65,no_env,promotion_recall,0.65,0.45,0.85,20,20

noisy,0.65,no_env,inhibition_recall,0.35,0.15,0.55,20,20

noisy,0.65,no_env,precision,1.0,1.0,1.0,16,20

noisy,0.65,no_env,f1,0.5999999999999999,0.4499999999999999,0.7333333333333333,20,20

noisy,0.65,no_env,fpr,0.0,0.0,0.0,20,20

noisy,0.65,no_env,wrong_sign_rate,0.0,0.0,0.0,16,20

noisy,0.65,no_env,direction_accuracy,1.0,1.0,1.0,16,20

omitted,0.15,full,promotion_recall,0.55,0.35,0.75,20,20

omitted,0.15,full,inhibition_recall,0.0,0.0,0.0,20,20

omitted,0.15,full,precision,0.8076923076923077,0.5769230769230769,1.0,13,20

omitted,0.15,full,f1,0.3583333333333333,0.225,0.4916666666666666,20,20

omitted,0.15,full,fpr,0.0,0.0,0.0,20,20

omitted,0.15,full,wrong_sign_rate,0.1923076923076923,0.0,0.4230769230769231,13,20

omitted,0.15,full,direction_accuracy,0.8076923076923077,0.5769230769230769,1.0,13,20

omitted,0.15,no_env,promotion_recall,0.65,0.45,0.85,20,20

omitted,0.15,no_env,inhibition_recall,0.0,0.0,0.0,20,20

omitted,0.15,no_env,precision,0.8333333333333334,0.6333333333333333,1.0,15,20

omitted,0.15,no_env,f1,0.4249999999999999,0.2916666666666666,0.5583333333333332,20,20

omitted,0.15,no_env,fpr,0.0,0.0,0.0,20,20

omitted,0.15,no_env,wrong_sign_rate,0.1666666666666666,0.0,0.3666666666666666,15,20

omitted,0.15,no_env,direction_accuracy,0.8333333333333334,0.6333333333333333,1.0,15,20

omitted,0.35,full,promotion_recall,0.7,0.5,0.9,20,20

omitted,0.35,full,inhibition_recall,0.0,0.0,0.0,20,20

omitted,0.35,full,precision,0.8666666666666667,0.7,1.0,15,20

omitted,0.35,full,f1,0.4499999999999999,0.3166666666666666,0.575,20,20

omitted,0.35,full,fpr,0.0,0.0,0.0,20,20

omitted,0.35,full,wrong_sign_rate,0.1333333333333333,0.0,0.3,15,20

omitted,0.35,full,direction_accuracy,0.8666666666666667,0.7,1.0,15,20

omitted,0.35,no_env,promotion_recall,0.7,0.5,0.9,20,20

omitted,0.35,no_env,inhibition_recall,0.0,0.0,0.0,20,20

omitted,0.35,no_env,precision,0.8666666666666667,0.7,1.0,15,20

omitted,0.35,no_env,f1,0.4499999999999999,0.3166666666666667,0.5666666666666665,20,20

omitted,0.35,no_env,fpr,0.0,0.0,0.0,20,20

omitted,0.35,no_env,wrong_sign_rate,0.1333333333333333,0.0,0.3,15,20

omitted,0.35,no_env,direction_accuracy,0.8666666666666667,0.7,1.0,15,20

omitted,0.65,full,promotion_recall,0.7,0.5,0.9,20,20

omitted,0.65,full,inhibition_recall,0.2,0.05,0.4,20,20

omitted,0.65,full,precision,0.9333333333333332,0.8333333333333334,1.0,15,20

omitted,0.65,full,f1,0.5333333333333332,0.375,0.6749999999999998,20,20

omitted,0.65,full,fpr,0.0,0.0,0.0,20,20

omitted,0.65,full,wrong_sign_rate,0.0666666666666666,0.0,0.1666666666666666,15,20

omitted,0.65,full,direction_accuracy,0.9333333333333332,0.8333333333333334,1.0,15,20

omitted,0.65,no_env,promotion_recall,0.7,0.5,0.9,20,20

omitted,0.65,no_env,inhibition_recall,0.2,0.05,0.4,20,20

omitted,0.65,no_env,precision,0.875,0.71875,1.0,16,20

omitted,0.65,no_env,f1,0.5333333333333332,0.375,0.6749999999999998,20,20

omitted,0.65,no_env,fpr,0.0,0.0,0.0,20,20

omitted,0.65,no_env,wrong_sign_rate,0.125,0.0,0.28125,16,20

omitted,0.65,no_env,direction_accuracy,0.875,0.71875,1.0,16,20

```

完整配对差见paired_intervals.csv。准确测量的环境proxy也含Poisson测量噪声，不能称作直接观测真环境。遗漏场景的第二环境变量从未输入算法。

## B 主要关系与附加signature

```csv
scenario,arm,metric,mean,ci_low,ci_high,n_valid,n_planned

contact_only,full,recall,,,,0,30

contact_only,full,collision_recall,,,,0,30

contact_only,full,conditional_signature_recall,,,,0,30

contact_only,full,collision_precision,,,,0,30

contact_only,full,collision_fpr,0.0,0.0,0.0,30,30

contact_only,full,branch_accuracy,,,,0,30

contact_only,no_env,recall,,,,0,30

contact_only,no_env,collision_recall,,,,0,30

contact_only,no_env,conditional_signature_recall,,,,0,30

contact_only,no_env,collision_precision,,,,0,30

contact_only,no_env,collision_fpr,0.0,0.0,0.0,30,30

contact_only,no_env,branch_accuracy,,,,0,30

contact_only,primary_only,recall,,,,0,30

contact_only,primary_only,collision_recall,,,,0,30

contact_only,primary_only,conditional_signature_recall,,,,0,30

contact_only,primary_only,collision_precision,,,,0,30

contact_only,primary_only,collision_fpr,0.0,0.0,0.0,30,30

contact_only,primary_only,branch_accuracy,,,,0,30

contact_only,spatial_proximity,recall,,,,0,30

contact_only,spatial_proximity,collision_recall,,,,0,30

contact_only,spatial_proximity,conditional_signature_recall,,,,0,30

contact_only,spatial_proximity,collision_precision,0.0,0.0,0.0,30,30

contact_only,spatial_proximity,collision_fpr,1.0,1.0,1.0,30,30

contact_only,spatial_proximity,branch_accuracy,,,,0,30

environment_signature_null,full,recall,,,,0,30

environment_signature_null,full,collision_recall,,,,0,30

environment_signature_null,full,conditional_signature_recall,,,,0,30

environment_signature_null,full,collision_precision,,,,0,30

environment_signature_null,full,collision_fpr,0.0,0.0,0.0,30,30

environment_signature_null,full,branch_accuracy,,,,0,30

environment_signature_null,no_env,recall,,,,0,30

environment_signature_null,no_env,collision_recall,,,,0,30

environment_signature_null,no_env,conditional_signature_recall,,,,0,30

environment_signature_null,no_env,collision_precision,0.0,0.0,0.0,3,30

environment_signature_null,no_env,collision_fpr,0.0166666666666666,0.0,0.0388888888888888,30,30

environment_signature_null,no_env,branch_accuracy,,,,0,30

environment_signature_null,primary_only,recall,,,,0,30

environment_signature_null,primary_only,collision_recall,,,,0,30

environment_signature_null,primary_only,conditional_signature_recall,,,,0,30

environment_signature_null,primary_only,collision_precision,,,,0,30

environment_signature_null,primary_only,collision_fpr,0.0,0.0,0.0,30,30

environment_signature_null,primary_only,branch_accuracy,,,,0,30

environment_signature_null,spatial_proximity,recall,,,,0,30

environment_signature_null,spatial_proximity,collision_recall,,,,0,30

environment_signature_null,spatial_proximity,conditional_signature_recall,,,,0,30

environment_signature_null,spatial_proximity,collision_precision,0.0,0.0,0.0,30,30

environment_signature_null,spatial_proximity,collision_fpr,1.0,1.0,1.0,30,30

environment_signature_null,spatial_proximity,branch_accuracy,,,,0,30

inhibition,full,recall,0.3666666666666666,0.2,0.5333333333333333,30,30

inhibition,full,collision_recall,,,,0,30

inhibition,full,conditional_signature_recall,,,,0,30

inhibition,full,collision_precision,,,,0,30

inhibition,full,collision_fpr,0.0,0.0,0.0,30,30

inhibition,full,branch_accuracy,1.0,1.0,1.0,11,30

inhibition,no_env,recall,0.3666666666666666,0.2,0.5333333333333333,30,30

inhibition,no_env,collision_recall,,,,0,30

inhibition,no_env,conditional_signature_recall,,,,0,30

inhibition,no_env,collision_precision,,,,0,30

inhibition,no_env,collision_fpr,0.0,0.0,0.0,30,30

inhibition,no_env,branch_accuracy,1.0,1.0,1.0,11,30

inhibition,primary_only,recall,0.3666666666666666,0.2,0.5333333333333333,30,30

inhibition,primary_only,collision_recall,,,,0,30

inhibition,primary_only,conditional_signature_recall,,,,0,30

inhibition,primary_only,collision_precision,,,,0,30

inhibition,primary_only,collision_fpr,0.0,0.0,0.0,30,30

inhibition,primary_only,branch_accuracy,1.0,1.0,1.0,11,30

inhibition,spatial_proximity,recall,1.0,1.0,1.0,30,30

inhibition,spatial_proximity,collision_recall,,,,0,30

inhibition,spatial_proximity,conditional_signature_recall,,,,0,30

inhibition,spatial_proximity,collision_precision,0.0,0.0,0.0,30,30

inhibition,spatial_proximity,collision_fpr,1.0,1.0,1.0,30,30

inhibition,spatial_proximity,branch_accuracy,0.0,0.0,0.0,30,30

inhibition_signature,full,recall,0.5333333333333333,0.3666666666666666,0.7,30,30

inhibition_signature,full,collision_recall,0.4,0.2333333333333333,0.5666666666666667,30,30

inhibition_signature,full,conditional_signature_recall,0.75,0.5625,0.9375,16,30

inhibition_signature,full,collision_precision,1.0,1.0,1.0,12,30

inhibition_signature,full,collision_fpr,0.0,0.0,0.0,30,30

inhibition_signature,full,branch_accuracy,1.0,1.0,1.0,16,30

inhibition_signature,no_env,recall,0.5666666666666667,0.4,0.7333333333333333,30,30

inhibition_signature,no_env,collision_recall,0.4,0.2333333333333333,0.5666666666666667,30,30

inhibition_signature,no_env,conditional_signature_recall,0.7058823529411765,0.4705882352941176,0.8823529411764706,17,30

inhibition_signature,no_env,collision_precision,1.0,1.0,1.0,12,30

inhibition_signature,no_env,collision_fpr,0.0,0.0,0.0,30,30

inhibition_signature,no_env,branch_accuracy,1.0,1.0,1.0,17,30

inhibition_signature,primary_only,recall,0.5333333333333333,0.3666666666666666,0.7,30,30

inhibition_signature,primary_only,collision_recall,0.0,0.0,0.0,30,30

inhibition_signature,primary_only,conditional_signature_recall,0.0,0.0,0.0,16,30

inhibition_signature,primary_only,collision_precision,,,,0,30

inhibition_signature,primary_only,collision_fpr,0.0,0.0,0.0,30,30

inhibition_signature,primary_only,branch_accuracy,1.0,1.0,1.0,16,30

inhibition_signature,spatial_proximity,recall,1.0,1.0,1.0,30,30

inhibition_signature,spatial_proximity,collision_recall,1.0,1.0,1.0,30,30

inhibition_signature,spatial_proximity,conditional_signature_recall,1.0,1.0,1.0,30,30

inhibition_signature,spatial_proximity,collision_precision,0.1666666666666667,0.1666666666666667,0.1666666666666667,30,30

inhibition_signature,spatial_proximity,collision_fpr,1.0,1.0,1.0,30,30

inhibition_signature,spatial_proximity,branch_accuracy,0.0,0.0,0.0,30,30

promotion,full,recall,0.4666666666666667,0.3,0.6333333333333333,30,30

promotion,full,collision_recall,,,,0,30

promotion,full,conditional_signature_recall,,,,0,30

promotion,full,collision_precision,,,,0,30

promotion,full,collision_fpr,0.0,0.0,0.0,30,30

promotion,full,branch_accuracy,1.0,1.0,1.0,14,30

promotion,no_env,recall,0.4666666666666667,0.3,0.6333333333333333,30,30

promotion,no_env,collision_recall,,,,0,30

promotion,no_env,conditional_signature_recall,,,,0,30

promotion,no_env,collision_precision,,,,0,30

promotion,no_env,collision_fpr,0.0,0.0,0.0,30,30

promotion,no_env,branch_accuracy,1.0,1.0,1.0,14,30

promotion,primary_only,recall,0.4666666666666667,0.3,0.6333333333333333,30,30

promotion,primary_only,collision_recall,,,,0,30

promotion,primary_only,conditional_signature_recall,,,,0,30

promotion,primary_only,collision_precision,,,,0,30

promotion,primary_only,collision_fpr,0.0,0.0,0.0,30,30

promotion,primary_only,branch_accuracy,1.0,1.0,1.0,14,30

promotion,spatial_proximity,recall,1.0,1.0,1.0,30,30

promotion,spatial_proximity,collision_recall,,,,0,30

promotion,spatial_proximity,conditional_signature_recall,,,,0,30

promotion,spatial_proximity,collision_precision,0.0,0.0,0.0,30,30

promotion,spatial_proximity,collision_fpr,1.0,1.0,1.0,30,30

promotion,spatial_proximity,branch_accuracy,0.0,0.0,0.0,30,30

promotion_signature,full,recall,0.5333333333333333,0.3666666666666666,0.7,30,30

promotion_signature,full,collision_recall,0.4,0.2333333333333333,0.5666666666666667,30,30

promotion_signature,full,conditional_signature_recall,0.75,0.5625,0.9375,16,30

promotion_signature,full,collision_precision,1.0,1.0,1.0,12,30

promotion_signature,full,collision_fpr,0.0,0.0,0.0,30,30

promotion_signature,full,branch_accuracy,0.9375,0.8125,1.0,16,30

promotion_signature,no_env,recall,0.5,0.3333333333333333,0.6666666666666666,30,30

promotion_signature,no_env,collision_recall,0.3666666666666666,0.2,0.5333333333333333,30,30

promotion_signature,no_env,conditional_signature_recall,0.7333333333333333,0.5333333333333333,0.9333333333333332,15,30

promotion_signature,no_env,collision_precision,1.0,1.0,1.0,11,30

promotion_signature,no_env,collision_fpr,0.0,0.0,0.0,30,30

promotion_signature,no_env,branch_accuracy,0.9333333333333332,0.8,1.0,15,30

promotion_signature,primary_only,recall,0.5333333333333333,0.3666666666666666,0.7,30,30

promotion_signature,primary_only,collision_recall,0.0,0.0,0.0,30,30

promotion_signature,primary_only,conditional_signature_recall,0.0,0.0,0.0,16,30

promotion_signature,primary_only,collision_precision,,,,0,30

promotion_signature,primary_only,collision_fpr,0.0,0.0,0.0,30,30

promotion_signature,primary_only,branch_accuracy,0.9375,0.8125,1.0,16,30

promotion_signature,spatial_proximity,recall,1.0,1.0,1.0,30,30

promotion_signature,spatial_proximity,collision_recall,1.0,1.0,1.0,30,30

promotion_signature,spatial_proximity,conditional_signature_recall,1.0,1.0,1.0,30,30

promotion_signature,spatial_proximity,collision_precision,0.1666666666666667,0.1666666666666667,0.1666666666666667,30,30

promotion_signature,spatial_proximity,collision_fpr,1.0,1.0,1.0,30,30

promotion_signature,spatial_proximity,branch_accuracy,0.0,0.0,0.0,30,30

```

条件signature召回只有primary正确检测的真signature对才有分母，须与端到端结果并列。所有漏检仍在端到端分母中。分支及定位状态/细胞TP/FP/FN保存在all_relation_results.csv，绝不能把拒绝行中的event_type当作正式调用。primary_only与空间参考属于辅助对照。

## C 局部结构修复

C在任何正式C数据生成前，按协议补入12个独立过渡基因，并通过独立pilot后单独锁定；基因总数为180，生成细节与哈希见C_GENERATOR_AMENDMENT.md、C_PROTOCOL_LOCK.json。这些基因由预定真实状态群生成，未按算法成本或正式结果反推。

```csv
scenario,arm,metric,mean,ci_low,ci_high,n_valid,n_planned

ambiguous,Baseline Tree,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

ambiguous,Baseline Tree,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

ambiguous,Baseline Tree,swap_precision,,,,0,30

ambiguous,Baseline Tree,correction_recall,0.0,0.0,0.0,30,30

ambiguous,Baseline Tree,false_modification,0.0,0.0,0.0,30,30

ambiguous,Full Refinement,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

ambiguous,Full Refinement,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

ambiguous,Full Refinement,swap_precision,,,,0,30

ambiguous,Full Refinement,correction_recall,0.0,0.0,0.0,30,30

ambiguous,Full Refinement,false_modification,0.0,0.0,0.0,30,30

ambiguous,Local-cost-only,edge_f1,0.9992096699209668,0.9989772198977218,0.999442119944212,30,30

ambiguous,Local-cost-only,branch_ari,0.8184745102889099,0.7650846603738835,0.8718643602039364,30,30

ambiguous,Local-cost-only,swap_precision,1.0,1.0,1.0,13,30

ambiguous,Local-cost-only,correction_recall,0.4333333333333333,0.2666666666666666,0.6,30,30

ambiguous,Local-cost-only,false_modification,0.4333333333333333,0.2666666666666666,0.6,30,30

ambiguous,Oracle-relation Refinement,edge_f1,0.9988377498837748,0.9986517898651788,0.9990237099023708,30,30

ambiguous,Oracle-relation Refinement,branch_ari,0.7330507504248676,0.6903388704928464,0.7757626303568887,30,30

ambiguous,Oracle-relation Refinement,swap_precision,1.0,1.0,1.0,5,30

ambiguous,Oracle-relation Refinement,correction_recall,0.1666666666666666,0.0333333333333333,0.3,30,30

ambiguous,Oracle-relation Refinement,false_modification,0.1666666666666666,0.0333333333333333,0.3,30,30

correct,Baseline Tree,edge_f1,1.0,1.0,1.0,30,30

correct,Baseline Tree,branch_ari,1.0,1.0,1.0,30,30

correct,Baseline Tree,swap_precision,,,,0,30

correct,Baseline Tree,correction_recall,,,,0,30

correct,Baseline Tree,false_modification,0.0,0.0,0.0,30,30

correct,Full Refinement,edge_f1,1.0,1.0,1.0,30,30

correct,Full Refinement,branch_ari,1.0,1.0,1.0,30,30

correct,Full Refinement,swap_precision,,,,0,30

correct,Full Refinement,correction_recall,,,,0,30

correct,Full Refinement,false_modification,0.0,0.0,0.0,30,30

correct,Local-cost-only,edge_f1,1.0,1.0,1.0,30,30

correct,Local-cost-only,branch_ari,1.0,1.0,1.0,30,30

correct,Local-cost-only,swap_precision,,,,0,30

correct,Local-cost-only,correction_recall,,,,0,30

correct,Local-cost-only,false_modification,0.0,0.0,0.0,30,30

correct,Oracle-relation Refinement,edge_f1,1.0,1.0,1.0,30,30

correct,Oracle-relation Refinement,branch_ari,1.0,1.0,1.0,30,30

correct,Oracle-relation Refinement,swap_precision,,,,0,30

correct,Oracle-relation Refinement,correction_recall,,,,0,30

correct,Oracle-relation Refinement,false_modification,0.0,0.0,0.0,30,30

ineligible,Baseline Tree,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

ineligible,Baseline Tree,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

ineligible,Baseline Tree,swap_precision,,,,0,30

ineligible,Baseline Tree,correction_recall,0.0,0.0,0.0,30,30

ineligible,Baseline Tree,false_modification,0.0,0.0,0.0,30,30

ineligible,Full Refinement,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

ineligible,Full Refinement,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

ineligible,Full Refinement,swap_precision,,,,0,30

ineligible,Full Refinement,correction_recall,0.0,0.0,0.0,30,30

ineligible,Full Refinement,false_modification,0.0,0.0,0.0,30,30

ineligible,Local-cost-only,edge_f1,0.999349139934914,0.99907019990702,0.999581589958159,30,30

ineligible,Local-cost-only,branch_ari,0.8505084202379258,0.786440600339894,0.9038982701529524,30,30

ineligible,Local-cost-only,swap_precision,1.0,1.0,1.0,16,30

ineligible,Local-cost-only,correction_recall,0.5333333333333333,0.3333333333333333,0.7,30,30

ineligible,Local-cost-only,false_modification,0.5333333333333333,0.3333333333333333,0.7,30,30

ineligible,Oracle-relation Refinement,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

ineligible,Oracle-relation Refinement,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

ineligible,Oracle-relation Refinement,swap_precision,,,,0,30

ineligible,Oracle-relation Refinement,correction_recall,0.0,0.0,0.0,30,30

ineligible,Oracle-relation Refinement,false_modification,0.0,0.0,0.0,30,30

null_error,Baseline Tree,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

null_error,Baseline Tree,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

null_error,Baseline Tree,swap_precision,,,,0,30

null_error,Baseline Tree,correction_recall,0.0,0.0,0.0,30,30

null_error,Baseline Tree,false_modification,0.0,0.0,0.0,30,30

null_error,Full Refinement,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

null_error,Full Refinement,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

null_error,Full Refinement,swap_precision,,,,0,30

null_error,Full Refinement,correction_recall,0.0,0.0,0.0,30,30

null_error,Full Refinement,false_modification,0.0,0.0,0.0,30,30

null_error,Local-cost-only,edge_f1,0.999395629939563,0.999163179916318,0.999628079962808,30,30

null_error,Local-cost-only,branch_ari,0.8611863902209311,0.8077965403059046,0.9145762401359576,30,30

null_error,Local-cost-only,swap_precision,1.0,1.0,1.0,17,30

null_error,Local-cost-only,correction_recall,0.5666666666666667,0.4,0.7333333333333333,30,30

null_error,Local-cost-only,false_modification,0.5666666666666667,0.4,0.7333333333333333,30,30

null_error,Oracle-relation Refinement,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

null_error,Oracle-relation Refinement,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

null_error,Oracle-relation Refinement,swap_precision,,,,0,30

null_error,Oracle-relation Refinement,correction_recall,0.0,0.0,0.0,30,30

null_error,Oracle-relation Refinement,false_modification,0.0,0.0,0.0,30,30

recoverable,Baseline Tree,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

recoverable,Baseline Tree,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

recoverable,Baseline Tree,swap_precision,,,,0,30

recoverable,Baseline Tree,correction_recall,0.0,0.0,0.0,30,30

recoverable,Baseline Tree,false_modification,0.0,0.0,0.0,30,30

recoverable,Full Refinement,edge_f1,0.9986517898651788,0.9986052998605298,0.9987447698744768,30,30

recoverable,Full Refinement,branch_ari,0.6903388704928464,0.6796609005098411,0.711694810458857,30,30

recoverable,Full Refinement,swap_precision,1.0,1.0,1.0,1,30

recoverable,Full Refinement,correction_recall,0.0333333333333333,0.0,0.1,30,30

recoverable,Full Refinement,false_modification,0.0333333333333333,0.0,0.1,30,30

recoverable,Local-cost-only,edge_f1,0.999349139934914,0.9991166899116688,0.999581589958159,30,30

recoverable,Local-cost-only,branch_ari,0.8505084202379258,0.7971185703228993,0.9038982701529524,30,30

recoverable,Local-cost-only,swap_precision,1.0,1.0,1.0,16,30

recoverable,Local-cost-only,correction_recall,0.5333333333333333,0.3666666666666666,0.7,30,30

recoverable,Local-cost-only,false_modification,0.5333333333333333,0.3666666666666666,0.7,30,30

recoverable,Oracle-relation Refinement,edge_f1,0.9988377498837748,0.9986517898651788,0.9990237099023708,30,30

recoverable,Oracle-relation Refinement,branch_ari,0.7330507504248676,0.6903388704928464,0.7757626303568887,30,30

recoverable,Oracle-relation Refinement,swap_precision,1.0,1.0,1.0,5,30

recoverable,Oracle-relation Refinement,correction_recall,0.1666666666666666,0.0333333333333333,0.3,30,30

recoverable,Oracle-relation Refinement,false_modification,0.1666666666666666,0.0333333333333333,0.3,30,30

unavailable_parent,Baseline Tree,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

unavailable_parent,Baseline Tree,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

unavailable_parent,Baseline Tree,swap_precision,,,,0,30

unavailable_parent,Baseline Tree,correction_recall,,,,0,30

unavailable_parent,Baseline Tree,false_modification,0.0,0.0,0.0,30,30

unavailable_parent,Full Refinement,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

unavailable_parent,Full Refinement,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

unavailable_parent,Full Refinement,swap_precision,,,,0,30

unavailable_parent,Full Refinement,correction_recall,,,,0,30

unavailable_parent,Full Refinement,false_modification,0.0,0.0,0.0,30,30

unavailable_parent,Local-cost-only,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

unavailable_parent,Local-cost-only,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

unavailable_parent,Local-cost-only,swap_precision,,,,0,30

unavailable_parent,Local-cost-only,correction_recall,,,,0,30

unavailable_parent,Local-cost-only,false_modification,0.0,0.0,0.0,30,30

unavailable_parent,Oracle-relation Refinement,edge_f1,0.9986052998605298,0.9986052998605298,0.9986052998605298,30,30

unavailable_parent,Oracle-relation Refinement,branch_ari,0.6796609005098411,0.6796609005098411,0.6796609005098411,30,30

unavailable_parent,Oracle-relation Refinement,swap_precision,,,,0,30

unavailable_parent,Oracle-relation Refinement,correction_recall,,,,0,30

unavailable_parent,Oracle-relation Refinement,false_modification,0.0,0.0,0.0,30,30

```

完整结构检查在topology_per_case_metrics.csv及completeness_audit.csv。Swap Precision为NA表示没有换边，不能解释为100%正确。正确初始树和不可搜索真父边的Correction Recall为NA。假修改率只在correct/null_error/ineligible/unavailable_parent这些应拒绝场景解释。

四臂使用同一根图距离规则重算顺序，结果列名pseudotime_spearman_graph_depth。该顺序与原输入tau是不同定义，不能把顺序变化都归因于边修复。直接局部算子的T1即本实验的Tfinal，本次没有评估Phase D后续孤立分量修剪阶段，也没有评价从原始计数完成建树的端到端流程。Oracle提供真关系和真分支，仍不提供真父边。

## 解释边界

任何新增模拟优势仅适用于锁定生成机制、测量面板、样本量和候选接口；任何不利条件须一同报告。单切片event-local Phase B与分组OOF signed-LR的统计单位和检验语义不同。当前乳腺接触图仍为描述性候选，模拟结果不会自动赋予真实患者的因果、谱系或促进抑制结论。


## 按实际配对结果解释

- 准确环境测量、效应0.15：Full减no_env的FPR差=0.0000 [0.0000, 0.0000]，召回差=-0.0500 [-0.1250, 0.0000]。配对区间没有支持该条件的误报下降。 Full召回=0.0750；设计中的0.8召回参考只作建议，不标作事先注册的联合成功门槛。
- 准确环境测量、效应0.35：Full减no_env的FPR差=0.0000 [0.0000, 0.0000]，召回差=0.0250 [0.0000, 0.0750]。配对区间没有支持该条件的误报下降。 Full召回=0.2250；设计中的0.8召回参考只作建议，不标作事先注册的联合成功门槛。
- 准确环境测量、效应0.65：Full减no_env的FPR差=0.0000 [0.0000, 0.0000]，召回差=-0.0500 [-0.1250, 0.0000]。配对区间没有支持该条件的误报下降。 Full召回=0.3750；设计中的0.8召回参考只作建议，不标作事先注册的联合成功门槛。
- promotion_signature：端到端signature召回=0.4000，primary正确检出后的条件召回=0.7500，正确signature检出后的分支定位准确率=0.9167。协议未为B预先设定0.8通过门槛；应描述实际端到端表现，并列报告假阳性及逐强度结果，不能用条件召回替代整体性能。
- inhibition_signature：端到端signature召回=0.4000，primary正确检出后的条件召回=0.7500，正确signature检出后的分支定位准确率=1.0000。协议未为B预先设定0.8通过门槛；应描述实际端到端表现，并列报告假阳性及逐强度结果，不能用条件召回替代整体性能。
- C recoverable：Full减Baseline的Edge F1差=0.000046 [0.000000, 0.000139]。区间没有支持稳定的正向结构改善，不能将其写成已证明的修复优势。
- C ambiguous：Full减Baseline的Edge F1差=0.000000 [0.000000, 0.000000]。区间没有支持稳定的正向结构改善，不能将其写成已证明的修复优势。
- 四臂全部结构完整性检查通过。


## 最终执行修复与主张边界

10个C实例在已接受换边后的日志路径缺少receiver_tau_start字段。该字段在原生refine_event中只用于audit字典，不参与任何候选选择、阈值或换边决策。保留初始ERROR/STATUS与未改输入哈希后，仅从原有CMI-E证据续算局部修复。缺失true-scale元数据记为null，未虚构真值起点。原生源码哈希、数据、种子、统计阈值均未修改；最终600/600完成，全部720个结构输出通过检查。pilot未覆盖这个接受换边日志路径，限制与修复均公开。

- recoverable: Full修正1/30；Local-cost-only修正16/30；Oracle修正5/30。
- ambiguous: Full修正0/30；Local-cost-only修正13/30；Oracle修正5/30。

Full在这两种修复情景下均未超过Local-cost-only，当前结果不能支持“关系引导修复整体更有效”的主张。A的两臂观察FPR均为0，不支持通过本实验归因于环境程序的误报降低；零误报的退化bootstrap区间不是总体FPR等于零的证明。B须同时报告40%端到端和75%条件signature召回，不能只展示后者。所有情景、失败历史、不利结果和NA均保留。
