# Fixed internal-loopback evidence and rejection checks for J6.
# Created on 2026-12-19
# @author: https://github.com/Linmoqian
from __future__ import annotations

import pytest

from b601_studio.backend.t2can_j6_loopback import check_vector, request_vector, VECTORS


@pytest.mark.parametrize("degrees", VECTORS)
def test_j6_internal_only(degrees: int) -> None:
    request = request_vector(degrees)
    assert request[:4] == b"J6LP" and request[4] ^ request[5] == 255
    pos = (720 + degrees) * 65535 // 1440
    line = ("PROBE axis=6 internal=1 issued=1 match=1 con=02410760 "
            f"elapsed_us=400 rx=017fff06 dlc=8 data={pos:04x}7fff00000000")
    assert check_vector(line, degrees)["elapsed_us"] == 400
    for bad in (line.replace("internal=1", "internal=0"), line.replace("02410760", "02c10760"),
                line.replace("017fff06", "017fff05"), line[:-1]+"1"):
        with pytest.raises(ValueError):
            check_vector(bad, degrees)
    with pytest.raises(ValueError):
        check_vector(line, -degrees)
    with pytest.raises(ValueError):
        request_vector(2)
