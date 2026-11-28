import pytest
import graphics.splat as mod

CASES = [
    ("spl_depth_interval_sort", (1,)),
    ("spl_index_double_buffer", (1,)),
    ("spl_covariance_regularize", (1,)),
    ("spl_pagetable_generation", (1,)),
    ("spl_sh_dynamic_range", (1,)),
    ("spl_sort_determinism", (1,)),
    ("spl_anisotropy_projection", (1,)),
    ("load_splat", (1,)),
    ("build_splat", (1,)),
    ("present_splat", (1,)),
    ("validate_splat", (1,)),
    ("metrics_splat", (1,)),
    ("audit_splat", (1,)),
    ("fallback_splat", (1,)),
    ("determinism_splat", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
