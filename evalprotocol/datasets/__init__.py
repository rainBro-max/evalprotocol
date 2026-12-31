"""Adapters for public datasets used in protocol demonstrations."""
from .acl import (CITATION, ACLData, BLE_FILES, load_acl, load_acl_ble,
                  acl_instance_factory, audit_acl_split, DATA_FILES)
from .uji import (UjiData, UjiGroup, UjiSample, load_uji, uji_splits,
                  uji_instance_factory, CITATION as UJI_CITATION)
from .uci402 import (Uci402Data, Uci402Group, Uci402Sample, load_uci402,
                     uci402_splits, uci402_instance_factory,
                     CITATION as UCI402_CITATION)

__all__ = [
    "CITATION", "ACLData", "load_acl", "load_acl_ble", "acl_instance_factory",
    "audit_acl_split", "DATA_FILES", "BLE_FILES",
    "UjiData", "UjiGroup", "UjiSample", "load_uji", "uji_splits",
    "uji_instance_factory", "UJI_CITATION",
    "Uci402Data", "Uci402Group", "Uci402Sample", "load_uci402",
    "uci402_splits", "uci402_instance_factory", "UCI402_CITATION",
]
