"""Portable C entrypoint with the documented audit-field compatibility wrapper."""
import run_transition_refinement as transition
from refinement_audit_compat import install
install(transition.driver)
if __name__=='__main__':transition.main()
