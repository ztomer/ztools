//! `kernel`'s pure formatting, at the values this host cannot show: an unencrypted swap
//! file (macOS encrypts it by default, so the live read never takes that arm).

use super::kernel::mac::swap_text;

#[test]
fn swap_text_is_sysctls_line_for_either_encryption() {
    let gib = 1024 * 1024 * 1024;
    assert_eq!(
        swap_text(2 * gib, gib / 4, gib + gib * 3 / 4, false),
        "total = 2048.00M  used = 256.00M  free = 1792.00M  "
    );
    assert_eq!(
        swap_text(0, 0, 0, true),
        "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)"
    );
}
