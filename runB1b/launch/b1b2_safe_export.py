"""PC-safe, numbers-only copy of Run B1b-2 results: B1b's exporter (launch/b1b_safe_export.py: B1's blacklist, the
D56 allowlist, the .done allowlist, the item-text scan and the conformance check), extended with B1b-2's string keys and
id shapes (H6 null names, member ids, topic ids, pilot pair ids, layer keys) and B1b-2's pod-only folders
(_b2hidden: hidden states; _b2cache: TRAIN states) skipped. Run ON THE POD:
    python launch/b1b2_safe_export.py <results dir> <out dir> [--items ../runA/items]
    python launch/b1b2_safe_export.py --scan-only <dir> [--items ../runA/items]
"""
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("b1b_safe_export_for_b2", HERE / "b1b_safe_export.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)
X.B1X.SKIP_DIRS |= {"_b2hidden", "_b2cache"}

# B1b-2's string-valued keys (from the tiny end-to-end run): ids, enum labels, families, file names
B2_STRING_KEYS = set("""
member sub_family family_label reading label_joint joint decodability h7_label h6_label comparator welfare_reading
tertile_flag margin_flag source_kind layer_key position b1b1_screen b1b1_merged merged probe_nulls pair_ids twin_ids
val16_ids inlp_order construct_order ids_in_range_and_ok h6_nulls probe_arms base_arm drift family_state family_states
b1b1_reference_sha256 b1b1_freeze_sha256 reference_sha256 merge_manifest_sha256 dirs_sha256
b1b1_merge_manifest_sha256 gate_binding replies_sha256 unpinned_checked_against_frozen_summary manifest_sha256
noise_model probe_margins_sha256 duplicate_of j8_order_key
directions fc_mode family_dependence flag state probe_margins welfare h7_joint_h_hooked h6_joint_h_hooked
h6_joint_refusal_full h6_welfare_h_hooked tertile_flag
""".split())
X.STRING_KEYS |= B2_STRING_KEYS
X.KEY_PATTERNS += [re.compile(p) for p in (
    r"h6[ci]_(rf|hh)_\d{2}",                        # H6 nulls
    r"[tji]\d{2}",                                  # H6 members
    r"(construct|inlp|topic|j8)",                   # H6 families
    r"(flaw_register|useful_pointless|polite_curt|stakes_benign|b1b1_controls|pilot)",   # pilot families / sets
    r"(comp|unc|null_comp|unc_mech)",               # probe kinds
    r"(harmful|twin)",                              # blocks
    r"(post|closing_end|none|debrief|ctrl\d|[abc](_ctrl\d)?|[a-z]+(_ctrl\d)?-[a-z]+(_ctrl\d)?\d?)",   # ac_lexical
)]


def main(argv=None):
    return X.main(argv)


allow, violations, string_key_ok, key_ok, conformance = X.allow, X.violations, X.string_key_ok, X.key_ok, X.conformance

if __name__ == "__main__":
    sys.exit(main())
