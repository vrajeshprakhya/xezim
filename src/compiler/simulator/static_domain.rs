//! Static domains, slice 1 (`XEZIM_STATIC_DOMAIN=1`, off by default).
//!
//! A *member* is an edge block whose whole body runs on the two-state
//! executor and whose only stores are whole-signal non-blocking assignments
//! (`q <= e`, at most 64 bits): a plain flop process. A member still runs at
//! its own place in the edge pass, so the Active region keeps today's order
//! exactly; what changes is where its NBAs go and how they commit:
//!
//! - **Shadow NBAs.** While the window's `nba_fast` and `nba_queue` are empty,
//!   a member writes each NBA into a per-target shadow slot. The first write
//!   of a slot lists it, so the pending list is in first-scheduling order.
//! - **One commit.** In the NBA region the pending shadows commit before the
//!   window's queues, which is their scheduling order (§4.6 b), §10.4.2): every
//!   shadow was written before anything entered a queue. When something must
//!   join a queue while shadows are pending and the order matters, the
//!   shadows are *materialized*, prepended to `nba_fast` as the entries
//!   today's path would have queued (`sd_materialize`).
//! - **Owned comb.** A committed signal whose every combinational reader is a
//!   plain two-state entry is not put on the settle's dirty list; the domain
//!   evaluates those readers once, at the start of the next settle, in entry
//!   (topological) order (`sd_run_comb`).
//!
//! Members are never gateable (`build_event_measure_state`): an ungated
//! block that runs on unchanged inputs re-queues the values its targets
//! already hold, which commit as no-ops, and the armed state of a member can
//! never be stale when it falls back to the ordinary path.
//!
//! `XEZIM_STATIC_DOMAIN_STATS=1` prints the eligibility census (which edge
//! blocks would be members and the reasons the others are not) and the run's
//! domain counters; `=2` lists every clocked block with its reasons.

use super::*;
#[allow(unused_imports)]
use crate::{log_eprintln as eprintln, log_println as println};

/// Exclusion reasons of the census, one bit each.
const R_UNCOMPILED: u32 = 1 << 0;
const R_NO_EDGE: u32 = 1 << 1;
const R_IFF: u32 = 1 << 2;
const R_LEVEL: u32 = 1 << 3;
const R_MULTI_EDGE: u32 = 1 << 4;
const R_BITSEL: u32 = 1 << 5;
const R_NOT_TWO_STATE: u32 = 1 << 6;
const R_WIDE: u32 = 1 << 7;
const R_FALLBACK: u32 = 1 << 8;
const R_TIMING: u32 = 1 << 9;
const R_ARRAY: u32 = 1 << 10;
const R_BLOCKING: u32 = 1 << 11;
const R_PARTIAL_NBA: u32 = 1 << 12;
const R_COVERAGE: u32 = 1 << 13;
const R_SHARED: u32 = 1 << 14;
const R_SCOPED: u32 = 1 << 15;
const R_OTHER_OP: u32 = 1 << 16;
const R_GLOBAL: u32 = 1 << 17;

const REASON_NAMES: &[(u32, &str)] = &[
    (R_UNCOMPILED, "uncompiled"),
    (R_NO_EDGE, "no-edge-term"),
    (R_IFF, "iff-guard"),
    (R_LEVEL, "level-or-any-edge-term"),
    (R_MULTI_EDGE, "multi-edge-list"),
    (R_BITSEL, "bit-select-edge"),
    (R_NOT_TWO_STATE, "not-two-state"),
    (R_WIDE, "wide-over-64"),
    (R_FALLBACK, "system-task-or-ast-fallback"),
    (R_TIMING, "timing-control"),
    (R_ARRAY, "array-access"),
    (R_BLOCKING, "blocking-store"),
    (R_PARTIAL_NBA, "partial-nba"),
    (R_COVERAGE, "coverage-hit"),
    (R_SHARED, "shared-target"),
    (R_SCOPED, "scope-dependent"),
    (R_OTHER_OP, "other-op"),
    (R_GLOBAL, "design-level-refusal"),
];

/// Reasons the study's later stages remove (stage 3: multi-edge lists,
/// partial NBAs, arrays, values over 64 bits, `$display`-style effect
/// calls and blocking temporaries; stage 4: four-state bodies). A block
/// with only these is "admissible after the planned stages".
const STAGED: u32 = R_MULTI_EDGE
    | R_PARTIAL_NBA
    | R_ARRAY
    | R_WIDE
    | R_FALLBACK
    | R_BLOCKING
    | R_COVERAGE
    | R_SCOPED
    | R_NOT_TWO_STATE
    | R_OTHER_OP;

/// Per-run state of the static domains.
#[derive(Default)]
pub(super) struct StaticDomain {
    /// Shadow NBAs are in use (the switch is on and nothing refused it).
    pub(super) on: bool,
    /// `XEZIM_STATIC_DOMAIN_STATS` level.
    pub(super) stats: u8,
    /// Set while a member runs: `ts_store_nba` writes the shadow slot.
    pub(super) shadow: bool,
    /// Per edge block: a member.
    pub(super) member: Vec<bool>,
    /// Per signal: its shadow slot, `u32::MAX` for none.
    slot_of: Vec<u32>,
    slot_sig: Vec<u32>,
    slot_val: Vec<u64>,
    slot_w: Vec<u32>,
    slot_pending: Vec<bool>,
    /// Pending slots in first-write order.
    pub(super) pend: Vec<u32>,
    /// Per comb entry: 0 = not yet classified, 1 = the domain may evaluate
    /// it, 2 = never.
    comb_ok: Vec<u8>,
    /// Owned comb entries to evaluate at the start of the next settle, as
    /// a bitset over entries (they run in entry order), with the number
    /// set and the range of words that may hold set bits.
    comb_bits: Vec<u64>,
    pub(super) comb_count: usize,
    comb_lo: usize,
    comb_hi: usize,
    /// Committed signals whose dirty mark was left to the comb queue; marked
    /// after all if an owned entry cannot run on the two-state path.
    comb_trig: Vec<u32>,
    n_member_runs: u64,
    n_member_fallbacks: u64,
    n_materialize: u64,
    n_conflicts: u64,
    n_commits: u64,
    n_commit_changed: u64,
    n_commit_slow: u64,
    n_dirty_skipped: u64,
    n_comb_evals: u64,
    n_comb_fallbacks: u64,
}

impl Simulator {
    /// No NBA queued in `nba_fast` and no pending shadow NBA: what the
    /// region loops test to decide whether an NBA region has work.
    #[inline(always)]
    pub(super) fn nba_fast_empty(&self) -> bool {
        self.nba_fast.is_empty() && self.sd.pend.is_empty()
    }

    /// Classify every edge block, decide the members and print the census.
    /// Run once at the start of the event loop, before the flop-gating state
    /// is built (members are not gateable).
    pub(super) fn sd_build(&mut self) {
        let on = std::env::var("XEZIM_STATIC_DOMAIN").ok().as_deref() == Some("1");
        let stats: u8 = std::env::var("XEZIM_STATIC_DOMAIN_STATS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        self.sd.stats = stats;
        if !on && stats == 0 {
            return;
        }
        // Design- and run-level refusals: modes whose per-block or per-write
        // hooks the domain path does not reproduce.
        let jit = std::env::var("XEZIM_JIT")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);
        let mut global: Vec<&str> = Vec::new();
        if jit {
            global.push("native code (XEZIM_JIT)");
        }
        if self.warn_x {
            global.push("--warn-x");
        }
        if self.value_trace_ids.is_some() {
            global.push("value trace");
        }
        if self.trace_always.is_some() {
            global.push("always-block trace");
        }
        if self.edge_block_stats_enabled {
            global.push("per-block statistics");
        }
        if self.bsp_settle || self.bsp_shadow {
            global.push("BSP settle");
        }
        if !self.signal_inline_bits.is_empty() {
            global.push("inline-bits mirror");
        }
        let nb = self.edge_blocks.len().min(self.compiled_edge_blocks.len());
        let nsig = self.signal_widths.len();
        // Writer census: how many edge blocks and comb entries write each
        // signal (saturating at two).
        let top_prefix = format!("{}.", self.module.name);
        let mut writer_counts = vec![0u8; nsig];
        let bump = |c: &mut Vec<u8>, id: usize| {
            if let Some(c) = c.get_mut(id) {
                *c = c.saturating_add(1);
            }
        };
        for bi in 0..nb {
            if self.edge_block_retired.get(bi).copied().unwrap_or(false) {
                continue;
            }
            let (w, _, a) = self.edge_block_write_claims(bi, &top_prefix);
            for id in w {
                bump(&mut writer_counts, id);
            }
            for (first, len) in a {
                let end = first.saturating_add(len).min(nsig);
                for c in &mut writer_counts[first.min(end)..end] {
                    *c = c.saturating_add(1);
                }
            }
        }
        for e in &self.comb_entries {
            for &id in &e.cold.write_signal_ids {
                bump(&mut writer_counts, id as usize);
            }
        }
        let iff: HashSet<usize> = self.edge_blocks_with_iff.iter().copied().collect();
        let bitsel: HashSet<usize> = self.bitsel_edge_sens.keys().map(|&(_, b)| b).collect();
        let mut reasons = vec![0u32; nb];
        let mut clocked = vec![false; nb];
        let mut targets: Vec<Vec<u32>> = vec![Vec::new(); nb];
        let mut ts_gates: HashMap<String, usize> = HashMap::default();
        for bi in 0..nb {
            if self.edge_block_retired.get(bi).copied().unwrap_or(false) {
                continue;
            }
            let mut r = 0u32;
            let sens = &self.edge_blocks[bi].resolved_sensitivities;
            let edge_terms = sens
                .iter()
                .filter(|s| matches!(s.edge, EdgeKind::Posedge | EdgeKind::Negedge))
                .count();
            clocked[bi] = edge_terms > 0;
            if edge_terms == 0 {
                r |= R_NO_EDGE;
            }
            if edge_terms != sens.len() {
                r |= R_LEVEL;
            }
            if sens.len() > 1 {
                r |= R_MULTI_EDGE;
            }
            if iff.contains(&bi) || sens.iter().any(|s| s.iff.is_some()) {
                r |= R_IFF;
            }
            if bitsel.contains(&bi) {
                r |= R_BITSEL;
            }
            match self.compiled_edge_blocks[bi].take() {
                None => r |= R_UNCOMPILED,
                Some(cb) => {
                    self.ts_lower_slot(bi, &cb, true);
                    self.compiled_edge_blocks[bi] = Some(cb);
                    match self.ts_edge.get(bi) {
                        Some(TsSlot::Yes(ts)) => {
                            if ts.has_wide {
                                r |= R_WIDE;
                            }
                            for insn in &ts.insns {
                                r |= Self::sd_insn_reason(
                                    insn,
                                    &self.signal_widths,
                                    &mut targets[bi],
                                );
                            }
                        }
                        _ => {
                            r |= R_NOT_TWO_STATE;
                            if stats > 0 {
                                *ts_gates
                                    .entry(super::bytecode::ts_last_gate().to_string())
                                    .or_default() += 1;
                            }
                        }
                    }
                }
            }
            if !self.edge_block_light.get(bi).copied().unwrap_or(false) {
                r |= R_SCOPED;
            }
            targets[bi].sort_unstable();
            targets[bi].dedup();
            for &t in &targets[bi] {
                if writer_counts.get(t as usize).copied().unwrap_or(2) > 1 {
                    r |= R_SHARED;
                }
            }
            if r == 0
                && self
                    .ts_edge_hdr
                    .get(bi)
                    .is_none_or(|h| !matches!(h.kind(), 1 | 2))
            {
                r |= R_OTHER_OP;
            }
            if !global.is_empty() {
                r |= R_GLOBAL;
            }
            reasons[bi] = r;
        }
        if stats > 0 {
            self.sd_print_census(&reasons, &clocked, &global, &ts_gates);
        }
        if !on || !global.is_empty() {
            return;
        }
        // Members and their shadow slots.
        let mut member = vec![false; nb];
        let mut slot_of = vec![u32::MAX; nsig];
        let mut slot_sig: Vec<u32> = Vec::new();
        for bi in 0..nb {
            if reasons[bi] != 0 || !clocked[bi] {
                continue;
            }
            member[bi] = true;
            for &t in &targets[bi] {
                let t = t as usize;
                if is_packed_id(t) || t >= nsig {
                    continue;
                }
                if slot_of[t] == u32::MAX {
                    slot_of[t] = slot_sig.len() as u32;
                    slot_sig.push(t as u32);
                }
            }
        }
        if !member.iter().any(|&m| m) {
            return;
        }
        let ns = slot_sig.len();
        let sd = &mut self.sd;
        sd.on = true;
        sd.member = member;
        sd.slot_of = slot_of;
        sd.slot_sig = slot_sig;
        sd.slot_val = vec![0; ns];
        sd.slot_w = vec![0; ns];
        sd.slot_pending = vec![false; ns];
    }

    /// The census reason of one two-state instruction of a candidate member;
    /// a whole-signal NBA target goes to `targets`.
    fn sd_insn_reason(
        insn: &super::bytecode::TsInsn,
        widths: &[u32],
        targets: &mut Vec<u32>,
    ) -> u32 {
        use super::bytecode::TsInsn::*;
        match insn {
            StoreNba { sig, .. } | ConstStoreNba { sig, .. } => {
                targets.push(*sig);
                0
            }
            // `q[W-1:0] <= e`: a range covering the whole signal is a whole
            // write.
            RangeStoreNba { sig, hi, lo, .. }
                if *lo == 0
                    && widths
                        .get(*sig as usize)
                        .is_some_and(|&w| w >= 1 && w <= 64 && *hi + 1 == w)
                    && !is_packed_id(*sig as usize) =>
            {
                targets.push(*sig);
                0
            }
            LoadSig { .. }
            | Const { .. }
            | SigBit { .. }
            | SigRange { .. }
            | SigBitW { .. }
            | SigRangeW { .. }
            | Bit { .. }
            | Range { .. }
            | Xor { .. }
            | And { .. }
            | Or { .. }
            | Sel { .. }
            | Not { .. }
            | XorC { .. }
            | EqC { .. }
            | Add { .. }
            | Sub { .. }
            | Eq { .. }
            | MaskEq { .. }
            | Neq { .. }
            | LoadSigNot { .. }
            | SigRangeEqC { .. }
            | LoadSigLogAnd { .. }
            | LogNotAnd { .. }
            | LogNotLogAnd { .. }
            | SigBitNot { .. }
            | LoadSig2 { .. }
            | SigBit2 { .. }
            | LoadSigBrNz { .. }
            | BrFalseLoadSig { .. }
            | EqBrFalse { .. }
            | EqCBrFalse { .. }
            | LoadSigLogOr { .. }
            | LoadSigAnd { .. }
            | LoadSigRepl { .. }
            | LoadSigSigRange { .. }
            | SigRangeAnd { .. }
            | SigRangeEq { .. }
            | ConstEq { .. }
            | AndOr { .. }
            | Lt { .. }
            | CmpS { .. }
            | BitDyn { .. }
            | RangeSelW { .. }
            | Leq { .. }
            | Gt { .. }
            | Geq { .. }
            | LogNot { .. }
            | LogAnd { .. }
            | LogOr { .. }
            | Concat { .. }
            | Concat2 { .. }
            | Concat3 { .. }
            | Mask { .. }
            | BrSigFalse { .. }
            | BrFalse { .. }
            | BrNz { .. }
            | Jmp { .. }
            | JmpPoll { .. }
            | LoopPoll
            | CaseJmp { .. }
            | CaseMaskJmp { .. }
            | RedOr { .. }
            | RedAnd { .. }
            | SigRangeDyn { .. }
            | RedXor { .. }
            | Mod { .. }
            | Mul { .. }
            | Div { .. }
            | Negate { .. }
            | AShr { .. }
            | AddC { .. }
            | Shl { .. }
            | Shr { .. }
            | Repl { .. }
            | DropXz { .. } => 0,
            Fallback(_) => R_FALLBACK,
            WaitEdge { .. } | WaitDelayRaw { .. } | WaitDelayInt { .. } | DelayNba(_) => R_TIMING,
            ElemLoad(_)
            | WElemLoad(_)
            | ElemStoreNba(_)
            | ElemStoreNbaFromSig(_)
            | ElemStore(_)
            | NbaFromElem(_)
            | WNbaFromElem(_)
            | WElemStore(_)
            | WElemStoreNba(_) => R_ARRAY,
            Store { .. }
            | RangeStore { .. }
            | RangeStoreW { .. }
            | RangeStoreX(_)
            | RangeStoreXW(_)
            | ConstStoreX { .. }
            | LogAndStore { .. }
            | AndRangeStore { .. }
            | LogOrStore { .. }
            | OrRangeStore { .. }
            | BitStoreDyn { .. }
            | RangeStoreDyn { .. }
            | WStore { .. }
            | WRangeStore { .. }
            | RangeFillW { .. }
            | RangeFillXW { .. }
            | SaveSig { .. }
            | SaveSigW { .. } => R_BLOCKING,
            RangeStoreNba { .. }
            | RangeStoreNbaW { .. }
            | RangeStoreNbaDyn { .. }
            | BitStoreNbaDyn { .. }
            | ConstStoreNbaX(_)
            | RangeFillNbaW { .. }
            | RangeFillNbaXW { .. }
            | WStoreNba { .. }
            | WRangeStoreNba { .. } => R_PARTIAL_NBA,
            CovHit(_) => R_COVERAGE,
            WSel { .. }
            | WRedOr { .. }
            | WRedAnd { .. }
            | WLoadSig { .. }
            | WConst { .. }
            | WXor { .. }
            | WAnd { .. }
            | WOr { .. }
            | WNot { .. }
            | WRange { .. }
            | WAShr { .. }
            | RangeFromW { .. }
            | BitFromW { .. }
            | WConcat { .. }
            | WMask { .. }
            | WFromN { .. }
            | NFromW { .. }
            | WSigRange { .. }
            | WRepl { .. } => R_WIDE,
        }
    }

    fn sd_print_census(
        &self,
        reasons: &[u32],
        clocked: &[bool],
        global: &[&str],
        ts_gates: &HashMap<String, usize>,
    ) {
        let live: Vec<usize> = (0..reasons.len())
            .filter(|&bi| !self.edge_block_retired.get(bi).copied().unwrap_or(false))
            .collect();
        let clk: Vec<usize> = live.iter().copied().filter(|&bi| clocked[bi]).collect();
        let local = |r: u32| r & !R_GLOBAL;
        let tier1 = clk.iter().filter(|&&bi| local(reasons[bi]) == 0).count();
        let single = clk
            .iter()
            .filter(|&&bi| local(reasons[bi]) & !(R_MULTI_EDGE) == 0)
            .count();
        let partial = clk
            .iter()
            .filter(|&&bi| local(reasons[bi]) & !(R_MULTI_EDGE | R_PARTIAL_NBA) == 0)
            .count();
        let wide = clk
            .iter()
            .filter(|&&bi| local(reasons[bi]) & !(R_MULTI_EDGE | R_PARTIAL_NBA | R_WIDE) == 0)
            .count();
        let arrays = clk
            .iter()
            .filter(|&&bi| {
                local(reasons[bi]) & !(R_MULTI_EDGE | R_PARTIAL_NBA | R_WIDE | R_ARRAY) == 0
            })
            .count();
        let staged = clk
            .iter()
            .filter(|&&bi| local(reasons[bi]) & !STAGED == 0)
            .count();
        let pct = |n: usize| {
            if clk.is_empty() {
                0.0
            } else {
                100.0 * n as f64 / clk.len() as f64
            }
        };
        eprintln!(
            "[STATIC-DOMAIN] census: {} edge blocks, {} clocked; slice-1 admissible {} ({:.1}%); \
             cumulative with multi-edge lists {} ({:.1}%), + partial NBAs {} ({:.1}%), \
             + values over 64 bits {} ({:.1}%), + array access {} ({:.1}%); \
             after all planned stages {} ({:.1}%)",
            live.len(),
            clk.len(),
            tier1,
            pct(tier1),
            single,
            pct(single),
            partial,
            pct(partial),
            wide,
            pct(wide),
            arrays,
            pct(arrays),
            staged,
            pct(staged)
        );
        if !global.is_empty() {
            eprintln!(
                "[STATIC-DOMAIN] refused for this run: {}",
                global.join(", ")
            );
        }
        // First-reason and any-reason histograms over the clocked blocks.
        let mut first: Vec<(usize, &str)> = Vec::new();
        let mut any: Vec<(usize, &str)> = Vec::new();
        let mut only: Vec<(usize, &str)> = Vec::new();
        for &(bit, name) in REASON_NAMES {
            if bit == R_GLOBAL {
                continue;
            }
            let f = clk
                .iter()
                .filter(|&&bi| {
                    let r = local(reasons[bi]);
                    r != 0 && r.trailing_zeros() == bit.trailing_zeros()
                })
                .count();
            let a = clk.iter().filter(|&&bi| reasons[bi] & bit != 0).count();
            let o = clk.iter().filter(|&&bi| local(reasons[bi]) == bit).count();
            if f > 0 {
                first.push((f, name));
            }
            if a > 0 {
                any.push((a, name));
            }
            if o > 0 {
                only.push((o, name));
            }
        }
        let fmt = |v: &mut Vec<(usize, &str)>| {
            v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
            v.iter()
                .map(|(n, s)| format!("{s}={n}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        eprintln!("[STATIC-DOMAIN] first reason: {}", fmt(&mut first));
        eprintln!("[STATIC-DOMAIN] any reason: {}", fmt(&mut any));
        eprintln!("[STATIC-DOMAIN] sole reason: {}", fmt(&mut only));
        if !ts_gates.is_empty() {
            let mut g: Vec<(usize, &str)> =
                ts_gates.iter().map(|(k, &v)| (v, k.as_str())).collect();
            eprintln!(
                "[STATIC-DOMAIN] two-state lowering refusals (all edge blocks): {}",
                fmt(&mut g)
            );
        }
        // Comb entries reading a slice-1 member target.
        let mut tgt = vec![false; self.signal_widths.len()];
        let mut members = 0usize;
        for &bi in &clk {
            if local(reasons[bi]) != 0 {
                continue;
            }
            members += 1;
            if let Some(TsSlot::Yes(ts)) = self.ts_edge.get(bi) {
                for &w in ts.writes.iter() {
                    if let Some(t) = tgt.get_mut(w as usize) {
                        *t = true;
                    }
                }
            }
        }
        let readers = self
            .comb_entries
            .iter()
            .filter(|e| {
                e.cold
                    .read_signal_ids
                    .iter()
                    .any(|&r| tgt.get(r as usize).copied().unwrap_or(false))
            })
            .count();
        eprintln!(
            "[STATIC-DOMAIN] comb entries: {} total, {} read a target of the {} admissible blocks",
            self.comb_entries.len(),
            readers,
            members
        );
        if self.sd.stats >= 2 {
            for &bi in &clk {
                let r = reasons[bi];
                let names: Vec<&str> = REASON_NAMES
                    .iter()
                    .filter(|(b, _)| r & b != 0)
                    .map(|(_, n)| *n)
                    .collect();
                let scope = &self.edge_blocks[bi].scope;
                eprintln!(
                    "[STATIC-DOMAIN] block {} scope={} {}",
                    bi,
                    if scope.is_empty() {
                        "(top)"
                    } else {
                        scope.as_str()
                    },
                    if names.is_empty() {
                        "admissible".to_string()
                    } else {
                        names.join(",")
                    }
                );
            }
        }
    }

    /// Run member `bi` with its NBAs going to shadow slots. False, with no
    /// effect but on the shadows it wrote (which its re-run on the ordinary
    /// path writes again with the same values), when the member cannot
    /// run here: the window already has queued NBAs, time zero, an x read, a
    /// forced target or any other two-state bail.
    #[inline]
    pub(super) fn sd_try_member(&mut self, bi: usize) -> bool {
        if !self.nba_fast.is_empty() || !self.nba_queue.is_empty() || self.time == 0 {
            return false;
        }
        let Some(h) = self.ts_edge_hdr.get(bi).copied() else {
            return false;
        };
        let kind = h.kind();
        if kind != 1 && kind != 2 {
            return false;
        }
        if self.warn_x {
            return false;
        }
        if !self.forced_signals.is_empty()
            && let Some(TsSlot::Yes(ts)) = self.ts_edge.get(bi)
            && self.ts_writes_forced(ts)
        {
            return false;
        }
        // SAFETY: `ts_edge_arena` only grows at lowering time, never inside
        // an executor, and the executors never touch it.
        let insns: &[super::bytecode::TsInsn] = unsafe {
            std::slice::from_raw_parts(self.ts_edge_arena.as_ptr().add(h.off as usize), h.len())
        };
        let save_base = self.ts_save_list.len();
        self.ts_exec_aborted = false;
        self.ts_last_xbail = false;
        self.ts_cur_eidx = u32::MAX;
        self.sd.shadow = true;
        let ok = self.exec_two_state_parts(insns, h.num_regs as u32, kind);
        self.sd.shadow = false;
        if ok {
            self.ts_save_list.truncate(save_base);
            self.prof_ts_evals += 1;
            self.sd.n_member_runs += 1;
            return true;
        }
        self.ts_restore_saved(save_base);
        self.ts_xread_bail = false;
        self.ts_exec_aborted = false;
        self.sd.n_member_fallbacks += 1;
        false
    }

    /// `ts_store_nba` of a running member: the value goes to `id`'s shadow
    /// slot.
    #[inline(always)]
    pub(super) fn sd_shadow_store(&mut self, id: usize, v: u64, w: u32) {
        let sd = &mut self.sd;
        let s = sd.slot_of[id] as usize;
        debug_assert!(s < sd.slot_sig.len());
        if !sd.slot_pending[s] {
            sd.slot_pending[s] = true;
            sd.pend.push(s as u32);
        }
        sd.slot_val[s] = v;
        sd.slot_w[s] = w;
    }

    /// The `nba_fast` entry today's path would have queued for slot `s`.
    fn sd_slot_entry(&self, s: usize) -> NbaFast {
        let id = self.sd.slot_sig[s] as usize;
        let mut value = Value::from_u64(self.sd.slot_val[s], self.sd.slot_w[s]);
        value.is_signed = self.signal_signed[id];
        NbaFast {
            block_index: 0,
            signal_id: id,
            value,
            mask: None,
        }
    }

    /// §4.6 b), §10.4.2: turn the pending shadows into the `nba_fast` entries
    /// today's path would have queued. Every shadow was first written before
    /// anything entered `nba_fast` or `nba_queue` in this window, so they go
    /// in front, in first-write order, and every queue position moves up by
    /// their number. An NBA another process queued to a shadowed signal after
    /// the shadow merged into the shadow's entry on today's path when no slow
    /// update had raised the index floor before it (`NbaFastIndex::get`): its
    /// value is folded into the front entry and its own entry left as a no-op.
    pub(super) fn sd_materialize(&mut self) {
        let pend = std::mem::take(&mut self.sd.pend);
        if pend.is_empty() {
            self.sd.pend = pend;
            return;
        }
        self.sd.n_materialize += 1;
        let k = pend.len();
        let mut front: Vec<NbaFast> = Vec::with_capacity(k + self.nba_fast.len());
        for &s in &pend {
            front.push(self.sd_slot_entry(s as usize));
        }
        // Conflicts: a later entry of a shadowed signal in `nba_fast`.
        let first_slow = self.nba_queue_after.iter().copied().min();
        for (fi, &s) in pend.iter().enumerate() {
            let id = self.sd.slot_sig[s as usize] as usize;
            let Some(j) = self.nba_fast.iter().position(|e| e.signal_id == id) else {
                continue;
            };
            self.sd.n_conflicts += 1;
            let merged = first_slow.is_none_or(|a| a as usize > j);
            if !merged {
                continue;
            }
            let width = self.signal_widths[id];
            let later = &mut self.nba_fast[j];
            let (sv, sx) = front[fi].value.raw_bits_fast();
            let (ev, ex) = later.value.raw_bits_fast();
            let (nv, nx) = match &later.mask {
                None => (ev, ex),
                Some(m) => {
                    let (mv, _) = m.raw_bits_fast();
                    ((sv & !mv) | (ev & mv), (sx & !mv) | (ex & mv))
                }
            };
            let mut value = if later.mask.is_none() {
                later.value.clone()
            } else {
                Value::from_inline(nv, nx, width.max(1))
            };
            value.is_signed = self.signal_signed[id];
            front[fi].value = value;
            later.mask = Some(Value::from_u64(0, width.max(1)));
        }
        let old = std::mem::take(&mut self.nba_fast);
        front.extend(old);
        self.nba_fast = front;
        let slow = !self.nba_queue.is_empty();
        self.nba_fast_index.shift(k, slow);
        for (fi, &s) in pend.iter().enumerate() {
            let sd = &mut self.sd;
            let s = s as usize;
            sd.slot_pending[s] = false;
            let id = sd.slot_sig[s] as usize;
            // The front entry is the one later NBAs merge into unless a
            // separate later entry of the signal took that role.
            match self.nba_fast_index.latest(id) {
                Some(j)
                    if self.nba_fast[j]
                        .mask
                        .as_ref()
                        .is_none_or(|m| m.raw_bits_fast() != (0, 0)) => {}
                _ => self.nba_fast_index.insert(id, fi),
            }
        }
        for a in &mut self.nba_queue_after {
            *a += k as u32;
        }
        for r in &mut self.nba_own_ranges {
            r.0 += k as u32;
            r.1 += k as u32;
        }
        for t in &mut self.nba_own_taint {
            *t += k as u32;
        }
        if self.nba_own_cur_start != u32::MAX {
            self.nba_own_cur_start += k as u32;
        }
        let mut pend = pend;
        pend.clear();
        self.sd.pend = pend;
    }

    /// Commit the pending shadows (nothing else is queued in this window):
    /// each exactly as `apply_nba_entry` commits a whole-signal entry, but
    /// a signal whose combinational readers the domain evaluates itself is
    /// not put on the settle's dirty list.
    pub(super) fn sd_commit_pending(&mut self) {
        let pend = std::mem::take(&mut self.sd.pend);
        let fast_ok =
            self.forced_signals.is_empty() && !self.warn_x && self.value_trace_ids.is_none();
        let comb_ok = fast_ok && self.sd_comb_global_ok();
        for &s in &pend {
            let s = s as usize;
            self.sd.slot_pending[s] = false;
            self.sd.n_commits += 1;
            let id = self.sd.slot_sig[s] as usize;
            let (v, w) = (self.sd.slot_val[s], self.sd.slot_w[s]);
            let width = self.signal_widths[id];
            let plain = fast_ok
                && width == w
                && width != 0
                && !self.signal_real[id]
                && !self.signal_is_string.get(id).copied().unwrap_or(false);
            if !plain {
                self.sd.n_commit_slow += 1;
                let entry = self.sd_slot_entry(s);
                self.apply_nba_entry(entry);
                continue;
            }
            let signed = self.signal_signed[id];
            let cur = &self.signal_table[id];
            let in_place =
                cur.width == w && !cur.is_real && !cur.is_fill && cur.is_signed == signed;
            let (dv, dx) = match cur.inline_planes() {
                Some(p) if in_place => p,
                _ => {
                    // Not an inline value of the signal's shape: the general
                    // whole-value commit.
                    self.sd.n_commit_slow += 1;
                    let entry = self.sd_slot_entry(s);
                    self.apply_nba_entry(entry);
                    continue;
                }
            };
            // An inline value of the signal's own width and signedness is
            // equal to the committed one exactly when its planes are.
            if dx == 0 && dv == v {
                continue;
            }
            self.sd.n_commit_changed += 1;
            let chg = (v ^ dv) | dx;
            if !(comb_ok && self.sd_absorb_dirty(id, chg)) && !self.dirty_signals[id] {
                self.dirty_signals[id] = true;
                self.dirty_list.push(id);
            }
            self.dirty_any = true;
            // `write_sig_changed_inline` with the value stored in place.
            if id < self.signal_has_xz.len() {
                self.signal_has_xz[id] = 0;
            }
            if id < self.signal_inline_bits.len() {
                self.signal_inline_bits[id] = [v, 0];
            }
            arm_edge_readers!(self, id, chg);
            self.signal_table[id].set_inline_bits(v, 0);
            write_sig_done!(self, id, true);
            self.table_modified = true;
            if self
                .is_edge_signal_non_clock
                .get(id)
                .copied()
                .unwrap_or(false)
            {
                self.nba_touched_edge_non_clock = true;
            }
        }
        let mut pend = pend;
        pend.clear();
        self.sd.pend = pend;
    }

    /// The run-wide conditions under which the domain may evaluate comb
    /// entries itself instead of the settle: no mode the settle handles with
    /// per-entry or per-write state the domain path does not reproduce.
    fn sd_comb_global_ok(&self) -> bool {
        self.time > 0
            && self.comb_time0_fired
            && !self.dump_dirty_active
            && self.vpi_cb_mask == 0
            && self.dpi_value_change_cbs.is_empty()
            && self.ts_sleep.is_empty()
            && self.self_latch.is_empty()
            && !self.settling
            && self.proc_depth == 0
            && !self.proc_settle_defer
            && !self.in_pre_process_settle
            && self.deferred_proc_entries.is_empty()
            && self.comb_dep_edges.len() == self.comb_dep_entries.len()
            && self.bit_sens_pending.is_empty()
            && self.ctl_rearm_pending.is_empty()
            && self.ts_ctl_rearm_pending.is_empty()
            && self.case_ctl_rearm_pending.is_empty()
            && self.active_force_exprs.is_empty()
            && self.proc_assign_exprs.is_empty()
            && !self.bsp_settle
            && !self.bsp_shadow
            && !self.activity_mon
            && !self.trace_comb_paths
    }

    /// A committed signal whose changed bits `chg` reach only comb entries
    /// the domain can evaluate: queue those entries and report true (the
    /// signal then stays off the dirty list). False, with nothing queued,
    /// when any reader must go through the settle.
    fn sd_absorb_dirty(&mut self, id: usize, chg: u64) -> bool {
        if Self::sig_range_deps_in(&self.sig_range_deps, id).is_some() {
            return false;
        }
        if id + 1 >= self.comb_dep_offsets.len() {
            // No comb reader at all.
            self.sd.n_dirty_skipped += 1;
            return true;
        }
        let lo = self.comb_dep_offsets[id] as usize;
        let hi = self.comb_dep_offsets[id + 1] as usize;
        for k in lo..hi {
            let e = self.comb_dep_edges[k];
            if e.mask & chg == 0 {
                continue;
            }
            if e.gate_slot != 0 {
                return false;
            }
            // An entry this commit already queued passed the check.
            let eidx = e.entry as usize;
            if !self.sd_comb_queued_entry(eidx) && !self.sd_comb_entry_ok(eidx) {
                return false;
            }
        }
        for k in lo..hi {
            let e = self.comb_dep_edges[k];
            if e.mask & chg == 0 {
                continue;
            }
            let eidx = e.entry as usize;
            let sd = &mut self.sd;
            let (w, b) = (eidx >> 6, 1u64 << (eidx & 63));
            if sd.comb_bits[w] & b == 0 {
                if sd.comb_count == 0 {
                    sd.comb_lo = w;
                    sd.comb_hi = w;
                } else {
                    sd.comb_lo = sd.comb_lo.min(w);
                    sd.comb_hi = sd.comb_hi.max(w);
                }
                sd.comb_bits[w] |= b;
                sd.comb_count += 1;
            }
        }
        self.sd.comb_trig.push(id as u32);
        self.sd.n_dirty_skipped += 1;
        true
    }

    /// Whether the domain may evaluate comb entry `eidx` now: a pure plain
    /// two-state entry with no settle role beyond "evaluate once when an
    /// input changed", whose outputs no edge, waiter or callback observes.
    fn sd_comb_entry_ok(&mut self, eidx: usize) -> bool {
        if self.sd.comb_ok.len() != self.comb_entries.len() {
            if self.sd.comb_count != 0 {
                return false;
            }
            self.sd.comb_ok = vec![0; self.comb_entries.len()];
            self.sd.comb_bits = vec![0; self.comb_entries.len().div_ceil(64)];
        }
        if eidx >= self.sd.comb_ok.len() {
            return false;
        }
        if self.sd.comb_ok[eidx] == 0 {
            self.sd.comb_ok[eidx] = if self.sd_comb_entry_static_ok(eidx) {
                1
            } else {
                2
            };
        }
        if self.sd.comb_ok[eidx] != 1 {
            return false;
        }
        // Dynamic: the entry's arena stream is resolved and of a kind that
        // needs no dependency-edge state, and no control mask or guard was
        // attached since.
        let kind = self.ts_hdr.get(eidx).map_or(0, |h| h.kind());
        if !matches!(
            kind,
            1 | 2 | Self::TS_SLICE_TRANSFER | Self::TS_EQ_STORE | Self::TS_AND_REDOR
        ) {
            return false;
        }
        if self
            .ts_ctl_by_entry
            .get(eidx)
            .is_some_and(|&s| s != u32::MAX)
            || self
                .case_ctl_by_entry
                .get(eidx)
                .is_some_and(|&s| s != u32::MAX)
            || self
                .mux_guard_by_entry
                .get(eidx)
                .is_some_and(Option::is_some)
            || self.comb_observer.get(eidx).copied().unwrap_or(true)
            || self.is_clock_tree_entry.get(eidx).copied().unwrap_or(false)
            || self.ts_asleep_comb.get(eidx).is_some_and(|&c| c != 0)
        {
            return false;
        }
        if self.event_waiters.len() == 0 {
            return true;
        }
        let watch = &self.event_waiters.watch;
        self.comb_entries[eidx]
            .cold
            .write_signal_ids
            .iter()
            .all(|&o| {
                watch
                    .get(o as usize)
                    .is_none_or(|&w| w & event_waiters::WATCH_ANY == 0)
            })
    }

    /// The static half of `sd_comb_entry_ok`.
    fn sd_comb_entry_static_ok(&self, eidx: usize) -> bool {
        let e = &self.comb_entries[eidx];
        if e.defer_at_time0 || e.has_unresolved_reads {
            return false;
        }
        let outs = &e.cold.write_signal_ids;
        if outs.is_empty() {
            return false;
        }
        for &o in outs {
            let o = o as usize;
            if is_packed_id(o)
                || self.sig_to_edge_pos.get(o).is_some_and(|&p| p >= 0)
                || self.is_clock_tree_signal.get(o).copied().unwrap_or(false)
            {
                return false;
            }
            // No self-read: an entry reading its own output is re-armed by
            // the settle's seeding, which the domain would not reproduce.
            if o + 1 < self.comb_dep_offsets.len() {
                let lo = self.comb_dep_offsets[o] as usize;
                let hi = self.comb_dep_offsets[o + 1] as usize;
                if self.comb_dep_entries[lo..hi].contains(&(eidx as u32)) {
                    return false;
                }
            }
            if Self::sig_range_deps_in(&self.sig_range_deps, o)
                .is_some_and(|d| d.contains(&(eidx as u32)))
            {
                return false;
            }
        }
        true
    }

    /// Start of a settle with owned comb entries queued by a commit: the
    /// domain evaluates them (`sd_run_comb`), or hands them to this settle.
    pub(super) fn sd_settle_start(&mut self) {
        if self.sd_comb_global_ok() {
            self.sd_run_comb();
            return;
        }
        // A settle the domain cannot pre-empt (a deferring process settle,
        // a nested one): it evaluates everything the commits reached, as
        // it would have without the domain.
        self.sd_comb_clear();
        self.sd_mark_trig_dirty();
    }

    fn sd_mark_trig_dirty(&mut self) {
        self.sd.n_comb_fallbacks += 1;
        for i in 0..self.sd.comb_trig.len() {
            let id = self.sd.comb_trig[i] as usize;
            if !self.dirty_signals[id] {
                self.dirty_signals[id] = true;
                self.dirty_list.push(id);
            }
        }
        self.sd.comb_trig.clear();
        self.dirty_any = true;
    }

    /// Evaluate the owned comb entries the last commit queued, in entry
    /// order, writing their outputs through the ordinary two-state store
    /// (dirty mark and write hooks). If one cannot run on the two-state
    /// path, the signals that queued them are marked dirty after all and
    /// the settle evaluates everything they reach.
    fn sd_run_comb(&mut self) {
        let mut failed = false;
        // The write-hook latch the settle sets for its own evaluations
        // (`settle_combinatorial_inner`), so these stores take the same
        // hooks they would take there.
        self.fast_quiet_obs = self.signal_commit_plan.is_empty()
            && self.quiet_valid
            && self.value_trace_ids.is_none()
            && !self.dump_dirty_active
            && self.active_force_exprs.is_empty()
            && self.signal_inline_bits.is_empty()
            && !(self.event_measure && !self.armed_edge)
            && !self.in_edge_block
            && !self.in_edge_cont
            && !self.dirty_edge
            && !self.dirty_edge_shadow
            && self.arm_census.is_none()
            && !self.profile_report;
        let (lo, hi) = (self.sd.comb_lo, self.sd.comb_hi);
        for w in lo..=hi {
            let mut word = std::mem::take(&mut self.sd.comb_bits[w]);
            while word != 0 && !failed {
                let eidx = (w << 6) | word.trailing_zeros() as usize;
                word &= word - 1;
                if !self.sd_comb_entry_ok(eidx) {
                    failed = true;
                    break;
                }
                let h = self.ts_hdr[eidx];
                // Direct mode, as in the settle: each store is recorded with
                // its changed bits instead of going on the dirty list.
                self.ts_rec_n = 0;
                self.ts_direct_writes = true;
                let ok = self.ts_guard_and_exec_arena(eidx, h, &mut []);
                self.ts_direct_writes = false;
                self.sd_flush_comb_writes();
                if ok {
                    self.sd.n_comb_evals += 1;
                } else {
                    if self.ts_last_xbail {
                        self.ts_xbail_note(0, eidx);
                    }
                    failed = true;
                }
            }
        }
        self.fast_quiet_obs = false;
        self.sd_comb_clear();
        if failed {
            self.sd_mark_trig_dirty();
        }
        self.sd.comb_trig.clear();
    }

    /// The stores an owned comb entry recorded in direct mode: a signal some
    /// comb entry reads goes on the dirty list, for the settle that follows
    /// to evaluate its readers (in the settle proper they would be triggered
    /// in the same pass). A signal no comb entry reads needs no mark.
    fn sd_flush_comb_writes(&mut self) {
        let n = self.ts_rec_n;
        if n == 0 {
            return;
        }
        let (id, chg) = self.ts_rec0;
        self.sd_note_comb_write(id, chg);
        if n > 1 {
            for ri in 0..self.ts_recs.len() {
                let (id, chg) = self.ts_recs[ri];
                self.sd_note_comb_write(id, chg);
            }
            self.ts_recs.clear();
        }
        self.ts_rec_n = 0;
    }

    #[inline]
    fn sd_note_comb_write(&mut self, id: usize, chg: u64) {
        if chg == 0 {
            return;
        }
        let offsets = &self.comb_dep_offsets;
        let read = (id + 1 < offsets.len() && offsets[id] != offsets[id + 1])
            || Self::sig_range_deps_in(&self.sig_range_deps, id).is_some();
        if read && id < self.dirty_signals.len() && !self.dirty_signals[id] {
            self.dirty_signals[id] = true;
            self.dirty_list.push(id);
            self.dirty_any = true;
        }
    }

    /// Owned comb entries are queued for the next settle.
    #[inline(always)]
    pub(super) fn sd_comb_queued(&self) -> bool {
        self.sd.comb_count != 0
    }

    fn sd_comb_queued_entry(&self, eidx: usize) -> bool {
        self.sd
            .comb_bits
            .get(eidx >> 6)
            .is_some_and(|w| w & (1u64 << (eidx & 63)) != 0)
    }

    fn sd_comb_clear(&mut self) {
        let sd = &mut self.sd;
        if sd.comb_count != 0 {
            for w in &mut sd.comb_bits[sd.comb_lo..=sd.comb_hi] {
                *w = 0;
            }
        }
        sd.comb_count = 0;
    }

    /// End of run: the domain counters (`XEZIM_STATIC_DOMAIN_STATS`).
    pub(super) fn sd_report_runtime(&self) {
        if self.sd.stats == 0 {
            return;
        }
        let sd = &self.sd;
        eprintln!(
            "[STATIC-DOMAIN] run: on={} members={} shadow_slots={} member_runs={} member_fallbacks={} \
             commits={} changed={} slow_commits={} materialize={} conflicts={} dirty_absorbed={} \
             comb_evals={} comb_fallbacks={} (settle: calls={} entry_evals={})",
            sd.on,
            sd.member.iter().filter(|&&m| m).count(),
            sd.slot_sig.len(),
            sd.n_member_runs,
            sd.n_member_fallbacks,
            sd.n_commits,
            sd.n_commit_changed,
            sd.n_commit_slow,
            sd.n_materialize,
            sd.n_conflicts,
            sd.n_dirty_skipped,
            sd.n_comb_evals,
            sd.n_comb_fallbacks,
            self.settle_calls,
            self.entry_evals
        );
    }
}
