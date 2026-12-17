# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

def qualifies_for_renewal(days_since_paid_invoice: int) -> bool:
    """Implement the Active Customer rule for the Renewal Policy."""
    return 0 <= days_since_paid_invoice <= 90


def annual_contract_value(monthly_fee: float, setup_fee: float) -> float:
    """Compute ACV: twelve months of recurring fees, excluding the setup fee."""
    return monthly_fee * 12
