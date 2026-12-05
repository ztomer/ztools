//! Values the kernel publishes, read in process instead of from a program on `PATH`.
//!
//! WHY NOT `ps` AND `sysctl`. The GPU lock's start time was `ps -o lstart= -p PID` and two
//! readers ran `sysctl -n NAME`, each by name: 298 process starts in one coverage run, each
//! after ~17 failed `posix_spawnp` probes (`/bin` is the 18th `PATH` entry on the owner's
//! box), ~5,100 of the run's 12,311 processes (EST.SPAWNMEASURE, ZT.SPAWNPSSTART). The values
//! come from the same kernel calls those programs make:
//!
//! - the start time is `sysctl` `KERN_PROC_PID`'s `kp_proc.p_starttime`, which `ps` reads too.
//!   It answers for every uid (`proc_pidinfo` on pid 1 is `EPERM`; `/bin/ps` is setuid root).
//!   `ps` prints it as `strftime("%c")` of `localtime` after `setlocale(LC_ALL, "")`, so the
//!   text follows the caller's `TZ` and locale; the house halves still run `ps`, and a text
//!   that differs from theirs reads as a recycled pid. So it is formatted by the same C
//!   library calls, `localtime_r` and `strftime_l` with the environment's locale, never a
//!   Rust formatter; and because `ps` is setuid, a `TZ` libc ignores there (a path, a '.')
//!   is ignored here too (`kernel_in_process.rs` pins it per zone and language against the
//!   house).
//! - `vm.swapusage` and `vm.loadavg` are `sysctlbyname`, printed as `sysctl -n` prints them
//!   (`sysctl.c` `S_xswusage`, `S_loadavg`), so their parsers read the same text.
//!
//! Other hosts keep the programs: Linux has no `KERN_PROC`, and nothing measured spawns there.

/// The start time of `pid` as `ps -o lstart=` prints it, whitespace-collapsed as the house
/// halves collapse it: the GPU lock owner record's second line. Empty when there is no
/// such process.
#[must_use]
pub fn start_time(pid: u32) -> String {
    #[cfg(target_os = "macos")]
    let raw = mac::start_seconds(pid).and_then(mac::lstart);
    #[cfg(not(target_os = "macos"))]
    let raw = program_output("ps", &["-o", "lstart=", "-p", &pid.to_string()]);
    raw.map_or_else(String::new, |text| {
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    })
}

/// `sysctl -n vm.swapusage`: `total = 4096.00M  used = 512.25M  free = 3583.75M  (encrypted)`.
#[must_use]
pub fn swap_usage() -> Option<String> {
    #[cfg(target_os = "macos")]
    return mac::swap_usage();
    #[cfg(not(target_os = "macos"))]
    return program_output("sysctl", &["-n", "vm.swapusage"]);
}

/// `sysctl -n vm.loadavg`: `{ 1.25 1.50 1.75 }`.
#[must_use]
pub fn load_averages() -> Option<String> {
    #[cfg(target_os = "macos")]
    return mac::load_averages();
    #[cfg(not(target_os = "macos"))]
    return program_output("sysctl", &["-n", "vm.loadavg"]);
}

#[cfg(not(target_os = "macos"))]
fn program_output(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

#[cfg(target_os = "macos")]
pub(crate) mod mac {
    use std::ffi::{CStr, c_char, c_int, c_long, c_uint, c_void};
    use std::ptr::null_mut;

    use crate::units::{signed, unsigned};

    const CTL_KERN: c_int = 1;
    const KERN_PROC: c_int = 14;
    const KERN_PROC_PID: c_int = 1;
    /// `sizeof(struct kinfo_proc)` on 64-bit macOS. `p_starttime` (a `timeval`) opens it:
    /// `kp_proc.p_un.__p_starttime`, `tv_sec` first.
    const KINFO_PROC_BYTES: usize = 648;
    /// `LC_ALL_MASK` (`xlocale/_locale.h`): every category, as `setlocale(LC_ALL, "")`.
    const LC_ALL_MASK: c_int = 0x3f;

    /// `struct tm` (`time.h`): nine `int`s (sec, min, hour, mday, mon, year, wday, yday,
    /// isdst), 4 bytes of padding, a `long` and a `char *` -- 56 bytes, 8-aligned. Held as
    /// ints because the C library fills it and `strftime` reads only the first nine.
    #[repr(C, align(8))]
    struct Tm([c_int; 14]);

    /// `struct xsw_usage` (`sys/sysctl.h`).
    #[repr(C)]
    #[derive(Default)]
    struct XswUsage {
        total: u64,
        avail: u64,
        used: u64,
        pagesize: u32,
        encrypted: u32,
    }

    /// `struct loadavg` (`sys/resource.h`): `fixpt_t ldavg[3]; long fscale;`.
    #[repr(C)]
    #[derive(Default)]
    struct LoadAvg {
        ldavg: [u32; 3],
        fscale: c_long,
    }

    unsafe extern "C" {
        fn sysctl(
            name: *mut c_int,
            namelen: c_uint,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
        fn tzset();
        fn localtime_r(clock: *const i64, result: *mut Tm) -> *mut Tm;
        fn newlocale(mask: c_int, locale: *const c_char, base: *mut c_void) -> *mut c_void;
        fn freelocale(locale: *mut c_void) -> c_int;
        fn strftime_l(
            out: *mut c_char,
            max: usize,
            format: *const c_char,
            tm: *const Tm,
            locale: *mut c_void,
        ) -> usize;
    }

    /// `kp_proc.p_starttime.tv_sec` of `pid`; `None` when there is no such process.
    pub(super) fn start_seconds(pid: u32) -> Option<i64> {
        // `ps -p 0` refuses ("Invalid process id"), though the kernel answers for
        // `kernel_task`: the house reads no start time there, so neither does this.
        if pid == 0 {
            return None;
        }
        let mut mib = [
            CTL_KERN,
            KERN_PROC,
            KERN_PROC_PID,
            c_int::try_from(pid).ok()?,
        ];
        let mut info = [0_i64; KINFO_PROC_BYTES / 8];
        let mut len = KINFO_PROC_BYTES;
        // SAFETY: `info` is KINFO_PROC_BYTES writable bytes and `len` says so; the kernel
        // writes at most `len` bytes and stores the count it wrote. `mib` is the four ints
        // `namelen` names. No new value is set (null, 0).
        let rc = unsafe {
            sysctl(
                mib.as_mut_ptr(),
                4,
                info.as_mut_ptr().cast(),
                &raw mut len,
                null_mut(),
                0,
            )
        };
        // A pid with no process answers success with nothing written.
        (rc == 0 && len == KINFO_PROC_BYTES).then_some(info[0])
    }

    /// `secs` as `ps` prints `lstart`: `strftime("%c", localtime(&secs))` in the locale
    /// the environment names (`ps` calls `setlocale(LC_ALL, "")`).
    pub(super) fn lstart(secs: i64) -> Option<String> {
        let tm = if std::env::var_os("TZ").is_some_and(|tz| setuid_ignores(&tz.to_string_lossy())) {
            wall_clock_tm(secs)?
        } else {
            libc_tm(secs)?
        };
        // SAFETY: `newlocale` takes a NUL-terminated name ("" = from the environment) and a
        // null base; it returns an owned locale, or null when the environment names one
        // this host lacks -- where `setlocale` fails too and `ps` stays in "C", the locale
        // a null `locale_t` stands for in the `_l` functions.
        let locale = unsafe { newlocale(LC_ALL_MASK, c"".as_ptr(), null_mut()) };
        let mut out = [0_u8; 256];
        // SAFETY: `out` has `out.len()` writable bytes; the format is NUL-terminated; `tm`
        // was filled above; `locale` is newlocale's or null. Freed once, after its last use.
        let written = unsafe {
            let n = strftime_l(
                out.as_mut_ptr().cast(),
                out.len(),
                c"%c".as_ptr(),
                &raw const tm,
                locale,
            );
            if !locale.is_null() {
                freelocale(locale);
            }
            n
        };
        // 0 is "did not fit", which `%c` in 256 bytes never is; `out` is then unspecified.
        let text = out.get(..written).filter(|t| !t.is_empty())?;
        Some(String::from_utf8_lossy(text).into_owned())
    }

    /// Whether a setuid program -- `/bin/ps` is one -- ignores this `TZ` and reads the
    /// wall clock zone instead: libc's `tzload` drops a name that is a path (`/`, `:/`) or
    /// holds a `.` when `issetugid()` (measured: `Asia/Tok.yo`, `:/x` and a POSIX rule with
    /// `M3.2.0` all print the wall clock time under `ps`, `JST-9` and `:Asia/Tokyo` do not).
    fn setuid_ignores(tz: &str) -> bool {
        tz.starts_with('/') || tz.starts_with(":/") || tz.contains('.')
    }

    /// `localtime_r(secs)` under the environment's `TZ`.
    fn libc_tm(secs: i64) -> Option<Tm> {
        let mut tm = Tm([0; 14]);
        // SAFETY: `tzset` reads `TZ` into libc's zone state, which `localtime` itself
        // re-reads; `localtime_r` writes only `tm`, which outlives the call.
        let filled = unsafe {
            tzset();
            localtime_r(&raw const secs, &raw mut tm)
        };
        (!filled.is_null()).then_some(tm)
    }

    /// `secs` in the wall clock zone (`/etc/localtime`, libc's `TZDEFAULT`), as a setuid
    /// `ps` reads it whatever `TZ` says. Only the fields `%c` reads are filled.
    fn wall_clock_tm(secs: i64) -> Option<Tm> {
        let tzif = std::fs::read("/etc/localtime").ok()?;
        let zone = jiff::tz::TimeZone::tzif("localtime", &tzif).ok()?;
        let at = jiff::ZonedDateTime::new(jiff::Timestamp::from_second(secs).ok()?, zone);
        let day = at.datetime();
        let mut tm = Tm([0; 14]);
        tm.0[..8].copy_from_slice(&[
            c_int::from(day.second()),
            c_int::from(day.minute()),
            c_int::from(day.hour()),
            c_int::from(day.day()),
            c_int::from(day.month()) - 1,
            c_int::from(day.year()) - 1900,
            c_int::from(day.weekday().to_sunday_zero_offset()),
            c_int::from(day.day_of_year()) - 1,
        ]);
        Some(tm)
    }

    /// `sysctlbyname(name)` into `value`, which must be exactly the size the kernel answers.
    fn by_name<T>(name: &CStr, value: &mut T) -> Option<()> {
        let want = size_of::<T>();
        let mut len = want;
        // SAFETY: `value` is `size_of::<T>()` writable bytes and `len` says so; `name` is
        // NUL-terminated; no new value is set.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                std::ptr::from_mut(value).cast(),
                &raw mut len,
                null_mut(),
                0,
            )
        };
        (rc == 0 && len == want).then_some(())
    }

    /// As `sysctl -n vm.swapusage` prints it (`sysctl.c` `S_xswusage`).
    pub(super) fn swap_usage() -> Option<String> {
        let mut xsu = XswUsage::default();
        by_name(c"vm.swapusage", &mut xsu)?;
        Some(swap_text(
            xsu.total,
            xsu.used,
            xsu.avail,
            xsu.encrypted != 0,
        ))
    }

    /// `S_xswusage`'s line: MiB to two places, `(encrypted)` or nothing after two blanks.
    pub(crate) fn swap_text(total: u64, used: u64, avail: u64, encrypted: bool) -> String {
        let mib = |bytes: u64| unsigned(bytes) / 1024.0 / 1024.0;
        format!(
            "total = {:.2}M  used = {:.2}M  free = {:.2}M  {}",
            mib(total),
            mib(used),
            mib(avail),
            if encrypted { "(encrypted)" } else { "" },
        )
    }

    /// As `sysctl -n vm.loadavg` prints it (`sysctl.c` `S_loadavg`).
    pub(super) fn load_averages() -> Option<String> {
        let mut avg = LoadAvg::default();
        by_name(c"vm.loadavg", &mut avg)?;
        let scale = signed(avg.fscale);
        let [one, five, fifteen] = avg.ldavg.map(|l| f64::from(l) / scale);
        Some(format!("{{ {one:.2} {five:.2} {fifteen:.2} }}"))
    }
}
