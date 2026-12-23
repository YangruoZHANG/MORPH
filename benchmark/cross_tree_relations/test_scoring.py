"""Regression checks for direction, signature denominators, and graph scoring."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score_results as scorer


def frame(primary,called,prediction,signature=None,predicted_signature=None):
    n=len(primary)
    return pd.DataFrame({'primary':primary,'called':called,'predicted_primary':prediction,'signature':signature or [False]*n,'predicted_signature':predicted_signature or [False]*n,'affected_branch':['b0']*n,'truth_affected_branch':['b0']*n})


def test_wrong_sign_is_both_typed_false_positive_and_false_negative():
    t=frame(['promotion','inhibition','none'],[True,True,True],['promotion','promotion','inhibition'])
    result=scorer.summarize_counts(t)
    assert result['tp']==1 and result['fp']==2 and result['fn']==1
    assert result['fpr']==1 and result['wrong_sign_rate']==.5


def test_signature_conditional_and_end_to_end_denominators_differ():
    t=frame(['promotion','promotion'],[True,False],['promotion','none'],[True,True],[True,False])
    result=scorer.summarize_counts(t)
    assert result['collision_recall']==.5
    assert result['conditional_signature_recall']==1.


def test_abstentions_do_not_become_perfect_precision():
    result=scorer.summarize_counts(frame(['promotion','none'],[False,False],['none','none']))
    assert result['recall']==0 and result['fpr']==0
    assert np.isnan(result['precision']) and np.isnan(result['wrong_sign_rate'])


def test_null_signature_false_positive_is_retained():
    result=scorer.summarize_counts(frame(['none'],[True],['promotion'],[False],[True]))
    assert result['collision_fp']==1 and result['collision_fpr']==1.
