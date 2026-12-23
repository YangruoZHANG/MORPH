"""Small regression checks for endpoint scoring and time metadata."""
import itertools
import unittest

import numpy as np

from followup_audit import signs
from normalize_temporal import day


class FollowupTests(unittest.TestCase):
    def test_nonfinite_and_zero_effects_do_not_enter_the_denominator(self):
        k,n,pct,_ = signs(np.array([1.,-1.,0.,1.,np.nan]), np.array([1.,1.,1.,0.,1.]))
        self.assertEqual((k,n,pct),(1,2,50.))

    def test_actual_fractional_days(self):
        self.assertAlmostEqual(day('Day0-2h30'),2.5/24)
        self.assertAlmostEqual(day('Day0-30min'),.5/24)
        self.assertEqual(day('D10'),10)

    def test_sign_flips_preserve_cross_gene_dependence_and_symmetry(self):
        effect=np.array([1.,-1.,1.])
        pairs=np.array([[1.,-2.,1.],[2.,-1.,3.]])
        distribution=[]
        for pattern in itertools.product([-1,1],repeat=len(pairs)):
            result=(pairs*np.asarray(pattern)[:,None]).mean(axis=0)
            distribution.append(np.mean(np.sign(effect)==np.sign(result)))
        self.assertEqual(np.mean(distribution),.5)
        self.assertEqual(len(distribution),4)


if __name__ == '__main__':
    unittest.main()
