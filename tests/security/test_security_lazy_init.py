"""Coverage + behaviour of the ``distllm.security`` PEP 562 lazy map.

The package ``__init__`` no longer eagerly imports its submodules (importing
any submodule used to drag in the watermark/torch stack).  Names resolve on
first attribute access via ``__getattr__``; this pins the in-process path
(attribute resolution caches on the module, unknown names raise
AttributeError, ``dir()`` lists ``__all__``).
"""

from __future__ import annotations

import distllm.security as security


def test_lazy_attribute_resolves_and_caches():
    name = "hf_revision"
    # Drop a cached binding if a previous test already resolved it.
    security.__dict__.pop(name, None)
    value = getattr(security, name)
    assert callable(value)
    # Cached on the module after first access.
    assert security.__dict__[name] is value


def test_unknown_attribute_raises_attribute_error():
    import pytest

    with pytest.raises(AttributeError, match="not_a_security_symbol"):
        security.not_a_security_symbol


def test_dir_lists_all_public_names():
    assert set(dir(security)) == set(security.__all__)
