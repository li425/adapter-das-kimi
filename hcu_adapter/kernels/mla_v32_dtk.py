# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache


@lru_cache(maxsize=None)
def _supports_h12(device):
    import torch

    props = torch.cuda.get_device_properties(device)
    return (
        getattr(props, "gcnArchName", "").partition(":")[0] == "gfx938"
        and props.multi_processor_count == 64
    )


def supports_h12(device, *, num_heads, dcp_size, fp8):
    import torch

    return (
        num_heads == 12
        and dcp_size == 1
        and fp8
        and torch.version.hip is not None
        and _supports_h12(device)
    )
